"""nb04_lib.py: calibration, conformal prediction and selective prediction for Notebook 04.

Everything here works on SAVED predictions of Notebook 03 (no model is retrained). The calibration
part of each Notebook 01 split was never seen by any model (contexts, tree training rows and inner
validation rows all come from the training part), so its predictions are held-out predictions that
can be used to fit recalibration maps and conformal thresholds without touching the test part.

Contents
--------
1. Weights and probability helpers
2. Calibration metrics (top-label, classwise and equal-mass ECE, NLL, Brier) and reliability bins
3. Recalibration maps fitted on the calibration sample only: temperature scaling, isotonic regression
4. Conformal prediction: weighted conformal quantile, split (LAC), Mondrian (class-conditional),
   APS (adaptive), weighted conformal under covariate shift (Tibshirani et al. 2019), and the
   attack-miss-rate threshold of conformal risk control (Angelopoulos et al. 2022)
5. Set metrics: coverage (marginal, per class, per family), set size, empty/singleton/full rates
6. Selective prediction: risk-coverage curve, AURC, missed attacks at a fixed analyst workload
7. Domain classifier for density-ratio weights, Kish effective sample size
8. Reading selected rows of a large parquet file row group by row group (low memory)
9. Synthetic self-tests of every method (run by the notebook before the real data)

Weights. Notebook 03's evaluation and calibration samples are class-stratified with Horvitz-Thompson
weights (rows of the class in the part / sampled rows of the class). All metrics here are weighted, so
they estimate the metric on the full part. For conformal quantiles the weights of the calibration
sample are normalised to mean 1, so the finite-sample correction is at the level of the sample size
(one test point has mass 1). Within one stratum (family) the sample is uniform, so class- and
family-conditional guarantees are the usual exact ones; the marginal guarantee holds approximately
(weighted empirical distribution of a stratified sample).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

LIB_VERSION = "nb04-v1.2-2026-11-29"

# ============================================================================
# 1. Weights and probability helpers
# ============================================================================

def norm_w(w):
    """Weights rescaled to mean 1 (sum = number of rows)."""
    w = np.asarray(w, dtype="float64")
    s = w.sum()
    return w * (len(w) / s) if s > 0 else np.ones(len(w))


def clip_renorm(P, eps=1e-12):
    P = np.clip(np.asarray(P, dtype="float64"), eps, 1.0)
    return P / P.sum(1, keepdims=True)


def wavg(x, w):
    w = np.asarray(w, float)
    return float(np.sum(np.asarray(x, float) * w) / w.sum()) if w.sum() > 0 else float("nan")


# ============================================================================
# 2. Calibration metrics
# ============================================================================

def _ece_1d(conf, hit, w, edges):
    """Weighted |accuracy - confidence| averaged over bins with the given edges."""
    b = np.clip(np.searchsorted(edges[1:-1], conf, side="right"), 0, len(edges) - 2)
    tot = w.sum()
    e = 0.0
    for k in np.unique(b):
        m = b == k
        wk = w[m].sum()
        if wk > 0:
            e += wk / tot * abs(np.sum(hit[m] * w[m]) / wk - np.sum(conf[m] * w[m]) / wk)
    return float(e)


def weighted_quantiles(x, w, qs):
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    idx = np.clip(np.searchsorted(cw, qs, side="left"), 0, len(x) - 1)
    return x[o][idx]


def ece_top(y, P, w, bins=15):
    """Top-label ECE, equal-width bins (same definition as nb03_lib.ece_top_label)."""
    w = np.asarray(w, float)
    return _ece_1d(P.max(1), (P.argmax(1) == y).astype(float), w, np.linspace(0, 1, bins + 1))


def ece_top_adaptive(y, P, w, bins=15):
    """Top-label ECE with equal-mass bins (weighted quantiles of the confidence)."""
    w = np.asarray(w, float)
    conf = P.max(1)
    inner = np.unique(weighted_quantiles(conf, w, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[0.0, inner, 1.0]
    return _ece_1d(conf, (P.argmax(1) == y).astype(float), w, edges)


def ece_classwise(y, P, w, bins=15, classes=None):
    """Mean over classes of the ECE of p_k against 1{y = k} (equal-width bins). Classes = those present
    in y unless given. For a binary problem this equals the ECE of the attack probability."""
    w = np.asarray(w, float)
    ks = np.unique(y) if classes is None else classes
    edges = np.linspace(0, 1, bins + 1)
    return float(np.mean([_ece_1d(P[:, k], (y == k).astype(float), w, edges) for k in ks]))


def calib_metrics(y, P, w):
    y = np.asarray(y).astype(int)
    w = np.asarray(w, float)
    Pc = clip_renorm(P, 1e-15)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1
    return {"ece": ece_top(y, P, w), "ece_adaptive": ece_top_adaptive(y, P, w), "ece_classwise": ece_classwise(y, P, w),
            "nll": wavg(-np.log(Pc[np.arange(len(y)), y]), w), "brier": wavg(((P - onehot) ** 2).sum(1), w),
            "accuracy": wavg(P.argmax(1) == y, w), "mean_confidence": wavg(P.max(1), w)}


# Fixed bin edges for reliability diagrams of the attack probability: dense near 0 and 1, where almost
# all flows lie, so bins pool correctly across seeds and models.
REL_EDGES = np.array([0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 0.99,
                      0.997, 0.999, 0.9999, 1.0 + 1e-12])


def reliability_bins(y, p1, w, edges=REL_EDGES):
    """Per bin: weight share, weighted sum of predicted attack probability, weighted sum of attack
    labels, and the number of sampled rows. Weights are normalised to sum 1, so bins of several seeds
    can be pooled by summing."""
    w = np.asarray(w, float) / np.sum(w)
    b = np.clip(np.searchsorted(edges, p1, side="right") - 1, 0, len(edges) - 2)
    out = []
    for k in range(len(edges) - 1):
        m = b == k
        out.append([float(w[m].sum()), float(np.sum(w[m] * p1[m])), float(np.sum(w[m] * y[m])), int(m.sum())])
    return out   # [[w, sum w*p, sum w*y, n], ...]


# ============================================================================
# 3. Recalibration maps (fitted on the calibration sample only)
# ============================================================================

class Identity:
    name = "none"
    def fit(self, P, y, w):
        return self
    def transform(self, P):
        return np.asarray(P, float)
    def params(self):
        return {}


class Temperature:
    """Temperature scaling (Guo et al. 2017) on log-probabilities: softmax(log p / T). One parameter,
    chosen by weighted negative log-likelihood on the calibration sample. Leaves the argmax unchanged."""
    name = "temperature"
    def __init__(self, eps=1e-12, bounds=(-3.0, 3.0)):
        self.eps, self.bounds, self.T = eps, bounds, 1.0
    def _p(self, Z, T):
        Z = Z / T
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)
    def fit(self, P, y, w):
        from scipy.optimize import minimize_scalar
        Z = np.log(np.clip(P, self.eps, 1.0))
        w = np.asarray(w, float)
        y = np.asarray(y).astype(int)
        def nll(t):
            Q = self._p(Z, math.exp(t))
            return float(np.sum(w * -np.log(np.clip(Q[np.arange(len(y)), y], 1e-300, 1))) / w.sum())
        r = minimize_scalar(nll, bounds=self.bounds, method="bounded", options={"xatol": 1e-4})
        self.T = float(math.exp(r.x))
        self.at_bound = bool(abs(r.x - self.bounds[0]) < 1e-3 or abs(r.x - self.bounds[1]) < 1e-3)
        return self
    def transform(self, P):
        return self._p(np.log(np.clip(P, self.eps, 1.0)), self.T)
    def params(self):
        return {"T": self.T, "T_at_bound": self.at_bound}


class Isotonic:
    """Isotonic regression (Zadrozny & Elkan 2002). Binary: on the attack probability. Multiclass:
    one-vs-rest per class, then renormalised; a class without both outcomes in the calibration sample
    keeps its raw column. Outputs are floored at `floor` before renormalising so NLL stays finite."""
    name = "isotonic"
    def __init__(self, floor=1e-6):
        self.floor, self.maps = floor, {}
    def fit(self, P, y, w):
        from sklearn.isotonic import IsotonicRegression
        y = np.asarray(y).astype(int)
        K = P.shape[1]
        ks = [1] if K == 2 else range(K)
        for k in ks:
            t = (y == k).astype(float)
            if t.min() == t.max():
                continue
            self.maps[k] = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(P[:, k], t, sample_weight=w)
        self.K = K
        return self
    def transform(self, P):
        P = np.asarray(P, float)
        if self.K == 2:
            if 1 not in self.maps:
                return P
            p1 = np.clip(self.maps[1].predict(P[:, 1]), self.floor, 1 - self.floor)
            return np.c_[1 - p1, p1]
        Q = P.copy()
        for k, m in self.maps.items():
            Q[:, k] = m.predict(P[:, k])
        return clip_renorm(Q, self.floor)
    def params(self):
        return {"n_maps": len(self.maps)}


RECALIBRATORS = {"none": Identity, "temperature": Temperature, "isotonic": Isotonic}


# ============================================================================
# 4. Conformal prediction
# ============================================================================

def conformal_quantile(scores, w, level, test_mass=1.0):
    """Weighted split-conformal quantile: the smallest calibration score s with
    sum_{s_i <= s} w_i >= level * (sum_i w_i + test_mass); +inf if no score reaches it.
    `test_mass` may be an array (one value per test point, weighted conformal). With w = 1 and
    test_mass = 1 this is the usual ceil((n+1)(1-alpha))-th smallest score."""
    s = np.asarray(scores, float)
    w = np.asarray(w, float)
    if len(s) == 0:
        return np.full(np.shape(test_mass), np.inf) if np.ndim(test_mass) else np.inf
    o = np.argsort(s, kind="stable")
    s, cw = s[o], np.cumsum(w[o])
    need = level * (cw[-1] + np.asarray(test_mass, float))
    k = np.searchsorted(cw, need * (1 - 1e-12), side="left")
    q = np.where(k < len(s), s[np.minimum(k, len(s) - 1)], np.inf)
    return q if np.ndim(test_mass) else float(q)


def lac_scores(P, y):
    return 1.0 - P[np.arange(len(y)), y]


def sets_split_lac(Pc, yc, wc, Pt, alpha):
    """Split conformal, LAC score (Sadinle et al. 2019): set = {k : 1 - p_k <= q}."""
    q = conformal_quantile(lac_scores(Pc, yc), norm_w(wc), 1 - alpha)
    return (1.0 - Pt) <= q + 1e-12, {"q": q}


def sets_mondrian_lac(Pc, yc, wc, Pt, alpha, pool_rare=True):
    """Class-conditional (Mondrian) split conformal, LAC score: one threshold per class, from the
    calibration rows of that class.

    A class with too few calibration rows to reach level 1 - alpha (fewer than about 1/alpha - 1) has an
    infinite threshold and would enter every set. With `pool_rare=True` (default) such classes share one
    threshold computed from their pooled calibration scores (one 'rare' cluster, as in clustered conformal
    prediction, Ding et al. 2023); the guarantee for them then holds on average over the pooled classes,
    not for each one. If the pool itself is too small, the marginal (split) threshold is used.
    `pool_rare=False` gives the strict version (rare classes always included).
    Info: q per class, list of pooled classes, and whether the marginal fallback was used."""
    K = Pt.shape[1]
    yc = np.asarray(yc).astype(int)
    S = np.zeros(Pt.shape, bool)
    qs, rare = {}, []
    sc = 1.0 - Pc[np.arange(len(yc)), yc]
    for k in range(K):
        m = yc == k
        q = conformal_quantile(sc[m], norm_w(wc[m]), 1 - alpha) if m.any() else np.inf
        qs[int(k)] = q
        if not np.isfinite(q):
            rare.append(int(k))
    fallback = False
    if pool_rare and rare:
        m = np.isin(yc, rare)
        q_pool = conformal_quantile(sc[m], norm_w(wc[m]), 1 - alpha) if m.any() else np.inf
        if not np.isfinite(q_pool):
            q_pool = conformal_quantile(sc, norm_w(wc), 1 - alpha)
            fallback = True
        for k in rare:
            qs[k] = q_pool
    for k in range(K):
        S[:, k] = (1.0 - Pt[:, k]) <= qs[k] + 1e-12
    return S, {"q": qs, "pooled": rare if pool_rare else [], "n_pooled": len(rare) if pool_rare else 0,
               "n_infinite": 0 if pool_rare else len(rare), "fallback_marginal": fallback}


def _aps_parts(P, u):
    o = np.argsort(-P, axis=1, kind="stable")
    Ps = np.take_along_axis(P, o, 1)
    before = np.cumsum(Ps, 1) - Ps
    E_sorted = before + u[:, None] * Ps       # randomised APS score of each class position
    E = np.empty_like(E_sorted)
    np.put_along_axis(E, o, E_sorted, 1)
    return E


def sets_aps(Pc, yc, wc, Pt, alpha, rng):
    """Adaptive prediction sets (Romano et al. 2020), randomised version: score of class k =
    total probability of classes ranked above k + U * p_k; set = {k : score_k <= q}."""
    Ec = _aps_parts(Pc, rng.random(len(Pc)))
    q = conformal_quantile(Ec[np.arange(len(yc)), yc], norm_w(wc), 1 - alpha)
    Et = _aps_parts(Pt, rng.random(len(Pt)))
    return Et <= q + 1e-12, {"q": q}


def sets_weighted_lac(Pc, yc, wc, rc, Pt, rt, alpha):
    """Weighted split conformal under covariate shift (Tibshirani et al. 2019), LAC score. Calibration
    mass = HT weight (mean 1) x density ratio r(x_i); test-point mass = r(x). One threshold per test point."""
    v = norm_w(wc) * np.asarray(rc, float)
    q = conformal_quantile(lac_scores(Pc, yc), v, 1 - alpha, test_mass=np.asarray(rt, float))
    return (1.0 - Pt) <= q[:, None] + 1e-12, {"q_median": float(np.median(q)), "q_inf_share": float(np.mean(~np.isfinite(q)))}


def crc_attack_threshold(p1_cal, y_cal, w_cal, alpha):
    """Conformal risk control (Angelopoulos et al. 2022) of the attack-miss rate (false-negative rate)
    for the rule 'alert if p_attack >= lambda'. Loss L_i(lambda) = 1{attack and p_i < lambda}, bounded by
    B = 1, non-decreasing in lambda. Chooses the largest lambda with
        (sum_attacks w_i L_i(lambda) + B) / (sum_attacks w_i + 1) <= alpha,
    attack weights normalised to mean 1. For this loss it coincides with class-conditional split
    conformal for the attack class. Returns (lambda, info)."""
    m = np.asarray(y_cal) == 1
    p = np.asarray(p1_cal, float)[m]
    w = norm_w(np.asarray(w_cal, float)[m]) if m.any() else np.array([])
    if not len(p):
        return 0.0, {"n_attack_cal": 0}
    budget = alpha * (w.sum() + 1.0) - 1.0
    uv, inv = np.unique(p, return_inverse=True)
    wsum = np.bincount(inv, weights=w)
    before = np.cumsum(wsum) - wsum          # weight of attack rows with p strictly below each candidate
    ok = before <= budget + 1e-12
    lam = float(uv[ok].max()) if ok.any() else 0.0
    return lam, {"n_attack_cal": int(m.sum()), "budget": float(budget)}


# ============================================================================
# 5. Set metrics
# ============================================================================

def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper confidence bound for a binomial proportion k / n."""
    from scipy.stats import beta
    k, n = np.asarray(k, float), np.asarray(n, float)
    return np.where(k >= n, 1.0, beta.ppf(conf, k + 1, np.maximum(n - k, 1e-12)))


def set_metrics(S, y, w, groups=None, n_by_group=None, min_rows=30, rare_name="rare (pooled)", alpha=None):
    """Coverage and size of prediction sets S (n x K bool), weighted. Per class: coverage of each true
    class present. Per group (family): coverage, with groups below `min_rows` rows in the full part pooled.
    With `alpha`, also counts the classes (>= min_rows) whose coverage is significantly below 1 - alpha:
    one-sided 95 % Clopper-Pearson upper bound below 1 - alpha, from the unweighted sampled rows of the class
    (within a class the evaluation sample is uniform, so the binomial model is exact for the sample)."""
    y = np.asarray(y).astype(int)
    w = np.asarray(w, float)
    cov = S[np.arange(len(y)), y].astype(float)
    size = S.sum(1)
    K = S.shape[1]
    out = {"coverage": wavg(cov, w), "set_size": wavg(size, w), "empty_rate": wavg(size == 0, w),
           "singleton_rate": wavg(size == 1, w), "multi_rate": wavg(size >= 2, w), "full_rate": wavg(size == K, w)}
    cls, big, below = {}, {}, 0
    for k in np.unique(y):
        m = y == k
        cls[int(k)] = wavg(cov[m], w[m])
        if round(w[m].sum()) >= min_rows:        # HT weights sum to the class's rows in the full part
            big[int(k)] = cls[int(k)]
            if alpha is not None and cp_upper(cov[m].sum(), m.sum()) < 1 - alpha:
                below += 1
    if alpha is not None:
        out["n_classes_eligible"] = len(big)
        out["n_classes_below"] = below
    out["class_coverage"] = cls
    # worst class among classes with at least `min_rows` rows in the full part (as for per-family scores)
    out["worst_class_coverage"] = float(min((big or cls).values())) if cls else float("nan")
    out["worst_class_coverage_all"] = float(min(cls.values())) if cls else float("nan")
    if K == 2:
        out["attack_coverage"] = cls.get(1, float("nan"))
        out["benign_coverage"] = cls.get(0, float("nan"))
        # triage view: {attack} = alert, {benign} = pass, {} or {both} = analyst
        alert = S[:, 1] & ~S[:, 0]
        passed = S[:, 0] & ~S[:, 1]
        out["analyst_rate"] = wavg(~alert & ~passed, w)       # = empty_rate + both-labels rate
        out["both_rate"] = wavg(S[:, 0] & S[:, 1], w)
        att = y == 1
        out["missed_attack_rate"] = wavg(passed[att], w[att]) if att.any() else float("nan")
        ben = y == 0
        out["benign_alert_rate"] = wavg(alert[ben], w[ben]) if ben.any() else float("nan")
    fam = None
    if groups is not None:
        fam = group_rates(groups, cov, w, n_by_group, min_rows, rare_name)
    return out, fam


def group_rates(groups, x, w, n_by_group=None, min_rows=30, rare_name="rare (pooled)"):
    groups = np.asarray(groups).astype(str)
    n_by_group = n_by_group or {}
    out, rare = {}, np.zeros(len(groups), bool)
    for g in pd.unique(groups):
        m = groups == g
        n_full = int(n_by_group.get(g, round(w[m].sum())))
        if n_full < min_rows:
            rare |= m
            continue
        out[g] = (wavg(x[m], w[m]), n_full)
    if rare.any():
        out[rare_name] = (wavg(x[rare], w[rare]), int(sum(int(n_by_group.get(g, 0)) for g in pd.unique(groups[rare]))))
    return out


# ============================================================================
# 6. Selective prediction
# ============================================================================

COV_GRID = np.linspace(0.01, 1.0, 100)


def _order_by_conf(conf, rng):
    tie = rng.random(len(conf))                     # random tie-break among equal confidences (trees give many 1.0)
    return np.lexsort((tie, -np.asarray(conf, float)))


def risk_coverage(conf, err, w, rng, grid=COV_GRID):
    """Weighted selective risk (error rate among accepted flows) when the most confident flows are
    accepted first, at each coverage of `grid`. AURC = mean over the grid (1 % steps)."""
    w = np.asarray(w, float)
    o = _order_by_conf(conf, rng)
    cw = np.cumsum(w[o]) / w.sum()
    ce = np.cumsum((w * np.asarray(err, float))[o])
    k = np.clip(np.searchsorted(cw, grid - 1e-12, side="left"), 0, len(cw) - 1)
    risk = ce[k] / (cw[k] * w.sum())
    return risk, float(np.mean(risk))


def missed_at_workload(conf, pred, y, w, workloads, rng):
    """The analyst reviews the least confident `k` share of flows (weighted). Missed attacks = attacks
    not reviewed and predicted benign, as a share of all attacks. Also the residual false alerts."""
    w = np.asarray(w, float)
    y = np.asarray(y).astype(int)
    o = _order_by_conf(conf, rng)[::-1]          # least confident first
    cw = np.cumsum(w[o]) / w.sum()
    att, ben = y == 1, y == 0
    out = {}
    for k in workloads:
        rev = np.zeros(len(y), bool)
        n_rev = int(np.searchsorted(cw, k - 1e-12, side="left")) if k > 0 else 0
        rev[o[:n_rev]] = True
        miss = att & ~rev & (pred == 0)
        fa = ben & ~rev & (pred == 1)
        out[f"{k:g}"] = {"missed_attack_share": float(w[miss].sum() / w[att].sum()) if att.any() else float("nan"),
                         "false_alert_share": float(w[fa].sum() / w[ben].sum()) if ben.any() else float("nan"),
                         "reviewed_attack_share": float(w[att & rev].sum() / w[att].sum()) if att.any() else float("nan")}
    return out


# ============================================================================
# 7. Domain classifier (density ratio) and effective sample size
# ============================================================================

def kish_ess(v):
    v = np.asarray(v, float)
    return float(v.sum() ** 2 / np.sum(v ** 2)) if np.sum(v ** 2) > 0 else 0.0


def clean_X(X):
    X = np.asarray(X, dtype="float32")
    X[~np.isfinite(X)] = np.nan
    return X


def fit_domain_classifier(Xs, Xt, seed, holdout=0.2, n_estimators=200, n_jobs=-1):
    """LightGBM classifier source (0) vs target (1) on unlabelled rows. AUC on a held-out 20 %.
    Returns (model, info). The ratio uses the class sizes of the fitting rows."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    X = np.vstack([clean_X(Xs), clean_X(Xt)])
    d = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    ho = rng.random(len(d)) < holdout
    m = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs,
                           verbose=-1)
    m.fit(X[~ho], d[~ho])
    auc = float(roc_auc_score(d[ho], m.predict_proba(X[ho])[:, 1])) if len(np.unique(d[ho])) == 2 else float("nan")
    info = {"domain_auc": auc, "n_source": int(len(Xs)), "n_target": int(len(Xt)),
            "n_fit_source": int(((d == 0) & ~ho).sum()), "n_fit_target": int(((d == 1) & ~ho).sum())}
    return m, info


def density_ratio(model, X, info, clip=1e-4):
    """r(x) = p_target(x) / p_source(x) = odds(x) * n_source / n_target; probability clipped to
    [clip, 1 - clip] so that the ratio stays finite (bounded by about 1e4)."""
    p = np.clip(model.predict_proba(clean_X(X))[:, 1], clip, 1 - clip)
    return p / (1 - p) * (info["n_fit_source"] / max(1, info["n_fit_target"]))


# ============================================================================
# 8. Reading selected rows of a large parquet file
# ============================================================================

def read_rows(path, cols, rows):
    """Rows (positions) of a parquet file, read one row group at a time (memory ~ one row group).
    Returns a DataFrame indexed by position, sorted."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = np.unique(np.asarray(rows, dtype="int64"))
    pf = pq.ParquetFile(path)
    parts, start = [], 0
    for i in range(pf.num_row_groups):
        n = pf.metadata.row_group(i).num_rows
        lo, hi = np.searchsorted(rows, [start, start + n])
        if hi > lo:
            t = pf.read_row_group(i, columns=cols)
            parts.append(t.take(pa.array(rows[lo:hi] - start)).to_pandas())
        start += n
    if rows.size and rows[-1] >= start:
        raise IndexError(f"row {rows[-1]} beyond the {start} rows of {path}")
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    df.index = rows
    return df


# ============================================================================
# 9. Synthetic self-tests
# ============================================================================

def self_tests(log=print, reps=300, seed=0):
    """Checks every method on synthetic data where the right answer is known. Returns a list of
    {test, value, expected, pass}. Thresholds are loose enough for Monte-Carlo noise at `reps`."""
    rng = np.random.default_rng(seed)
    res = []
    def add(name, val, exp, ok):
        res.append({"test": name, "value": float(val), "expected": exp, "pass": bool(ok)})

    def draw(n, K=4, temp=1.0, shift=0.0):
        X = rng.normal(shift, 1, (n, 2))
        Z = np.c_[[X @ rng_w[k] for k in range(K)]].T * 1.5
        Ptrue = np.exp(Z - Z.max(1, keepdims=True)); Ptrue /= Ptrue.sum(1, keepdims=True)
        y = (Ptrue.cumsum(1) > rng.random((n, 1))).argmax(1)
        Zm = Z * temp
        Pm = np.exp(Zm - Zm.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        return X, y, Pm
    rng_w = rng.normal(0, 1, (4, 2))
    alpha = 0.1
    cv = {"split": [], "mondrian_min": [], "aps": [], "crc_miss": [], "ht_split": [], "weighted": [], "unweighted_shift": []}
    for r in range(reps):
        _, yc, Pc = draw(500, temp=2.0)
        _, yt, Pt = draw(2000, temp=2.0)
        w1c, w1t = np.ones(len(yc)), np.ones(len(yt))
        S, _ = sets_split_lac(Pc, yc, w1c, Pt, alpha); cv["split"].append(S[np.arange(len(yt)), yt].mean())
        S, _ = sets_mondrian_lac(Pc, yc, w1c, Pt, alpha)
        cv["mondrian_min"].append([S[yt == k, k].mean() for k in range(4)])
        S, _ = sets_aps(Pc, yc, w1c, Pt, alpha, rng); cv["aps"].append(S[np.arange(len(yt)), yt].mean())
        yb_c, yb_t = (yc >= 2).astype(int), (yt >= 2).astype(int)
        p1c, p1t = Pc[:, 2:].sum(1), Pt[:, 2:].sum(1)
        lam, _ = crc_attack_threshold(p1c, yb_c, w1c, 0.05)
        cv["crc_miss"].append(np.mean(p1t[yb_t == 1] < lam))
        # stratified calibration sample with HT weights: oversample class 0, weights restore the population
        keep = (yc == 0) | (rng.random(len(yc)) < 0.5)
        wc = np.where(yc == 0, 1.0, 2.0)[keep]
        S, _ = sets_split_lac(Pc[keep], yc[keep], wc, Pt, alpha); cv["ht_split"].append(S[np.arange(len(yt)), yt].mean())
        # covariate shift with a known density ratio: test inputs shifted by +0.7 in both coordinates
        Xc2, yc2, Pc2 = draw(1000, temp=2.0)
        Xt2, yt2, Pt2 = draw(1000, temp=2.0, shift=0.7)
        ratio = lambda X: np.exp(0.7 * X.sum(1) - 0.49)    # N(0.7,1)^2 / N(0,1)^2
        S, _ = sets_weighted_lac(Pc2, yc2, np.ones(len(yc2)), ratio(Xc2), Pt2, ratio(Xt2), alpha)
        cv["weighted"].append(S[np.arange(len(yt2)), yt2].mean())
        S, _ = sets_split_lac(Pc2, yc2, np.ones(len(yc2)), Pt2, alpha)
        cv["unweighted_shift"].append(S[np.arange(len(yt2)), yt2].mean())
    tol = 0.01
    add("split LAC: mean coverage, exchangeable data", np.mean(cv["split"]), f">= {1-alpha} - {tol}", np.mean(cv["split"]) >= 1 - alpha - tol)
    add("split LAC: not over-conservative", np.mean(cv["split"]), f"<= {1-alpha} + 0.03", np.mean(cv["split"]) <= 1 - alpha + 0.03)
    mc = np.nanmin(np.nanmean(np.array(cv["mondrian_min"]), 0))
    add("Mondrian LAC: lowest per-class mean coverage", mc, f">= {1-alpha} - {tol}", mc >= 1 - alpha - tol)
    add("APS (randomised): mean coverage", np.mean(cv["aps"]), f"{1-alpha} ± {tol}", abs(np.mean(cv["aps"]) - (1 - alpha)) <= tol + 0.005)
    add("CRC attack-miss rate at alpha 0.05: mean test miss rate", np.mean(cv["crc_miss"]), "<= 0.05 + 0.01", np.mean(cv["crc_miss"]) <= 0.06)
    add("split LAC with HT weights on a stratified sample: mean coverage", np.mean(cv["ht_split"]), f"{1-alpha} ± 0.02",
        abs(np.mean(cv["ht_split"]) - (1 - alpha)) <= 0.02)
    add("weighted conformal, known covariate shift: mean coverage", np.mean(cv["weighted"]), f">= {1-alpha} - 0.02",
        np.mean(cv["weighted"]) >= 1 - alpha - 0.02)
    add("(reference) unweighted split conformal under the same shift", np.mean(cv["unweighted_shift"]), "reported only", True)
    # temperature scaling recovers a known temperature (model probabilities = true logits x 2)
    _, yc, Pc = draw(20000, temp=2.0)
    T = Temperature().fit(Pc, yc, np.ones(len(yc))).T
    add("temperature scaling recovers T = 2 (logits x 2)", T, "2 ± 0.15", abs(T - 2.0) <= 0.15)
    # isotonic reduces ECE of a miscalibrated binary model on fresh data
    _, yc, Pc = draw(20000, temp=3.0); _, yt, Pt = draw(20000, temp=3.0)
    ybc, ybt = (yc >= 2).astype(int), (yt >= 2).astype(int)
    Bc, Bt = np.c_[Pc[:, :2].sum(1), Pc[:, 2:].sum(1)], np.c_[Pt[:, :2].sum(1), Pt[:, 2:].sum(1)]
    e0 = ece_top(ybt, Bt, np.ones(len(ybt)))
    e1 = ece_top(ybt, Isotonic().fit(Bc, ybc, np.ones(len(ybc))).transform(Bt), np.ones(len(ybt)))
    add("isotonic: ECE after / before on fresh data", e1 / max(e0, 1e-12), "< 0.5", e1 < 0.5 * e0)
    # ECE of a perfectly calibrated model is small; weighted metrics equal unweighted metrics on duplicated rows
    _, y, P = draw(50000, temp=1.0)
    add("ECE of a calibrated model (n = 50k)", ece_top(y, P, np.ones(len(y))), "< 0.01", ece_top(y, P, np.ones(len(y))) < 0.01)
    idx = rng.integers(0, 2000, 2000)
    wdup = np.bincount(idx, minlength=2000).astype(float)
    m_w = calib_metrics(y[:2000], P[:2000], wdup)
    m_d = calib_metrics(y[idx], P[idx], np.ones(len(idx)))
    add("weighted NLL equals NLL of the duplicated rows", abs(m_w["nll"] - m_d["nll"]), "< 1e-9", abs(m_w["nll"] - m_d["nll"]) < 1e-9)
    # risk-coverage: a perfect confidence ranking has AURC close to its oracle value; random ranking ~ base error
    err = (rng.random(20000) < 0.1).astype(float)
    _, aurc_rand = risk_coverage(rng.random(20000), err, np.ones(20000), rng)
    _, aurc_orac = risk_coverage(1 - err + 1e-3 * rng.random(20000), err, np.ones(20000), rng)
    add("AURC random ranking ≈ base error 0.10", aurc_rand, "0.10 ± 0.01", abs(aurc_rand - 0.1) <= 0.01)
    add("AURC oracle ranking < random ranking", aurc_orac, "< 0.05", aurc_orac < 0.05)
    # Mondrian with a rare class: strict version includes it everywhere; pooled version gives finite thresholds,
    # keeps per-class coverage of the frequent classes and covers the pooled rare classes on average
    covp, sizes_s, sizes_p = [], [], []
    for r in range(reps):
        _, yc, Pc = draw(600, temp=2.0); _, yt, Pt = draw(3000, temp=2.0)
        keep = (yc <= 1) | (rng.random(len(yc)) < 0.012)     # classes 2 and 3 get about 1-4 calibration rows
        Ss, inf_s = sets_mondrian_lac(Pc[keep], yc[keep], np.ones(keep.sum()), Pt, alpha, pool_rare=False)
        Sp, inf_p = sets_mondrian_lac(Pc[keep], yc[keep], np.ones(keep.sum()), Pt, alpha, pool_rare=True)
        sizes_s.append(Ss.sum(1).mean()); sizes_p.append(Sp.sum(1).mean())
        cov_ = Sp[np.arange(len(yt)), yt]
        covp.append([cov_[yt == 0].mean(), cov_[yt == 1].mean(), cov_[yt >= 2].mean()])
    covp = np.nanmean(np.array(covp), 0)
    add("Mondrian pooled: frequent-class coverage (min of 2)", covp[:2].min(), f">= {1-alpha} - {tol}", covp[:2].min() >= 1 - alpha - tol)
    add("Mondrian pooled: rare classes, coverage on average", covp[2], f">= {1-alpha} - 0.03", covp[2] >= 1 - alpha - 0.03)
    add("Mondrian pooled: smaller sets than strict", np.mean(sizes_p) / np.mean(sizes_s), "< 0.9", np.mean(sizes_p) < 0.9 * np.mean(sizes_s))
    # Clopper-Pearson bound: 85/100 covered is significantly below 0.95, 94/100 is not
    add("Clopper-Pearson flag: 85/100 below 0.95, 94/100 not", float(cp_upper(85, 100) < 0.95 and not cp_upper(94, 100) < 0.95), "1",
        cp_upper(85, 100) < 0.95 and not cp_upper(94, 100) < 0.95)
    # conformal quantile reproduces the textbook rank ceil((n+1)(1-alpha))
    s = rng.random(99)
    q = conformal_quantile(s, np.ones(99), 0.9)
    add("conformal quantile = ceil((n+1)(1-alpha))-th smallest score", float(q == np.sort(s)[89]), "1", q == np.sort(s)[89])
    for r_ in res:
        log(f"  {'PASS' if r_['pass'] else 'FAIL'}  {r_['test']}: {r_['value']:.4f} (expected {r_['expected']})")
    return res
