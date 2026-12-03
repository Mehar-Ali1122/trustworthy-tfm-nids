"""nb06_lib: paired bootstrap tests with Holm correction for the trust audit (Notebooks 06 and 07).

Everything here works on SAVED predictions or attributions; nothing is retrained.

Design
- Evaluation samples of Notebook 03 are class-stratified with Horvitz-Thompson (HT) weights that are constant
  within a stratum. A bootstrap replicate redraws, within every stratum, as many rows as it has (multinomial
  counts), and multiplies the HT weights by those counts. All models of one seed share the same evaluation rows,
  so every replicate is applied to all of them at once: the comparison is paired.
- Metrics are computed for a whole block of replicates at once from weighted confusion counts (Macro-F1, MCC),
  from weighted cumulative sums over the sorted scores (average precision = PR-AUC), or as linear forms
  (top-label ECE with fixed bins, NLL). Every vectorised metric is checked against the reference implementation
  (scikit-learn / nb03_lib / nb04_lib) on the point estimate and in the self-tests.
- Seeds: the two-level bootstrap first redraws seeds with replacement, then rows within each drawn seed, so the
  interval reflects both model randomness and test-sample noise (two-stage bootstrap, Davison & Hinkley 1997,
  sec. 3.8). The row-level-only version (seeds fixed) is reported alongside as a sensitivity analysis.
- p-values: two-sided bootstrap p = min(1, 2 * min(#{d* <= 0} + 1, #{d* >= 0} + 1) / (B + 1)), the smallest
  two-sided level at which the percentile interval excludes 0. Holm (1979) step-down adjustment over a stated family.
"""
import numpy as np

LIB_VERSION = "nb06-v1.0-2026-12-02"


# ============================================================================
# 1. Resampling
# ============================================================================

def strata_index(strata):
    """List of position arrays, one per stratum (order of first appearance)."""
    strata = np.asarray(strata).astype(str)
    _, inv = np.unique(strata, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(inv.max() + 1)] if len(strata) else []


def stratified_counts(groups, n, size, rng):
    """(size x n) int32 matrix of multinomial resampling counts: within each stratum (positions in `groups`),
    len(stratum) draws with replacement. Row sums per stratum equal the stratum size."""
    C = np.zeros((size, n), dtype=np.int32)
    for idx in groups:
        m = len(idx)
        if m == 0:
            continue
        C[:, idx] = rng.multinomial(m, np.full(m, 1.0 / m), size=size)
    return C


def iter_replicate_weights(w, strata, B, rng, chunk=500):
    """Yields (start, W) blocks: W = counts * w, shape (<=chunk, n), float64."""
    w = np.asarray(w, dtype="float64")
    groups = strata_index(strata)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        yield s, stratified_counts(groups, len(w), c, rng) * w[None, :]


# ============================================================================
# 2. Vectorised weighted metrics (rows of W = replicate weights)
# ============================================================================

def _safe_div(a, b, fill=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.full(np.broadcast(a, b).shape, fill, dtype=float)
    np.divide(a, b, out=out, where=b != 0)
    return out


def confusion(W, y, pred):
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    TP = W @ (y & pred).astype(float); FP = W @ (~y & pred).astype(float)
    FN = W @ (y & ~pred).astype(float); TN = W @ (~y & ~pred).astype(float)
    return TP, FP, FN, TN


def macro_f1_binary(W, y, p1, labels=None, threshold=0.5):
    """Macro-F1 over `labels` (default: classes present in y), as sklearn f1_score(average='macro',
    labels=np.unique(y), zero_division=0) with sample weights; threshold as nb03_lib.binary_metrics."""
    y = np.asarray(y).astype(int)
    labels = np.unique(y) if labels is None else np.asarray(labels)
    TP, FP, FN, TN = confusion(W, y, np.asarray(p1) >= threshold)
    f = []
    if 1 in labels:
        f.append(_safe_div(2 * TP, 2 * TP + FP + FN))
    if 0 in labels:
        f.append(_safe_div(2 * TN, 2 * TN + FN + FP))
    return np.mean(f, axis=0)


def mcc_binary(W, y, p1, threshold=0.5):
    """Matthews correlation from weighted counts (0 when undefined, as sklearn)."""
    TP, FP, FN, TN = confusion(W, y, np.asarray(p1) >= threshold)
    num = TP * TN - FP * FN
    den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return _safe_div(num, den)


def average_precision(W, y, score):
    """Weighted average precision (= sklearn average_precision_score with sample_weight), ties handled by
    taking one operating point per distinct score."""
    y = np.asarray(y).astype(float)
    score = np.asarray(score, dtype="float64")
    o = np.argsort(-score, kind="mergesort")
    s_sorted = score[o]
    ends = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]
    Wo = W[:, o]
    tps = np.cumsum(Wo * y[o][None, :], axis=1)[:, ends]
    fps = np.cumsum(Wo * (1 - y[o])[None, :], axis=1)[:, ends]
    prec = _safe_div(tps, tps + fps, fill=1.0)
    tot = tps[:, -1:]
    rec = _safe_div(tps, tot)
    d_rec = np.diff(np.c_[np.zeros(len(rec)), rec], axis=1)
    ap = (d_rec * prec).sum(1)
    ap[tot[:, 0] <= 0] = np.nan
    return ap


def ece_bins(conf, n_bins=15):
    """Bin index of each confidence, identical to nb03_lib.ece_top_label / nb04_lib.ece_top (equal width)."""
    edges = np.linspace(0, 1, n_bins + 1)
    return np.clip(np.searchsorted(edges[1:-1], conf, side="right"), 0, n_bins - 1)


def ece_top_linear(W, y, P, n_bins=15):
    """Top-label ECE for every row of W: sum_k |sum_{i in k} w_i (hit_i - conf_i)| / sum_i w_i."""
    P = np.asarray(P, dtype="float64")
    conf = P.max(1)
    hit = (P.argmax(1) == np.asarray(y).astype(int)).astype(float)
    b = ece_bins(conf, n_bins)
    M = np.zeros((len(conf), n_bins))
    M[np.arange(len(conf)), b] = hit - conf
    return np.abs(W @ M).sum(1) / W.sum(1)


def nll_linear(W, y, P, eps=1e-15):
    P = np.clip(np.asarray(P, dtype="float64"), eps, 1.0)
    P = P / P.sum(1, keepdims=True)
    l = -np.log(P[np.arange(len(P)), np.asarray(y).astype(int)])
    return (W @ l) / W.sum(1)


BINARY_METRICS = {
    "macro_f1": lambda W, y, p1: macro_f1_binary(W, y, p1),
    "mcc": lambda W, y, p1: mcc_binary(W, y, p1),
    "pr_auc": lambda W, y, p1: average_precision(W, y, p1),
}
LOWER_IS_BETTER = {"ece", "nll", "brier", "fpr", "id_share"}


# ============================================================================
# 3. Combining seeds, p-values, Holm
# ============================================================================

def two_level(per_seed, rng, stride=7919):
    """per_seed: list of (B,) arrays of replicate statistics, one per seed (same B). Returns (B,) replicates of
    the mean over seeds, with seeds redrawn with replacement and, for the j-th drawn seed, row replicate
    (b + j * stride) mod B, so that a seed drawn twice uses two different row replicates."""
    D = np.vstack(per_seed)
    k, B = D.shape
    pick = rng.integers(0, k, size=(B, k))
    cols = (np.arange(B)[:, None] + np.arange(k)[None, :] * stride) % B
    return np.nanmean(D[pick, cols], axis=1)


def rows_only(per_seed):
    """Seeds fixed: replicate b = mean over seeds of row replicate b."""
    return np.nanmean(np.vstack(per_seed), axis=0)


def boot_p(rep, null=0.0):
    rep = np.asarray(rep, float)
    rep = rep[np.isfinite(rep)]
    B = len(rep)
    if B == 0:
        return float("nan")
    lo = (rep <= null).sum() + 1
    hi = (rep >= null).sum() + 1
    return float(min(1.0, 2 * min(lo, hi) / (B + 1)))


def boot_ci(rep, level=0.95):
    rep = np.asarray(rep, float)
    rep = rep[np.isfinite(rep)]
    if not len(rep):
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(rep, a)), float(np.quantile(rep, 1 - a))


def holm(p):
    """Holm step-down adjusted p-values (NaN entries are left out of the family and stay NaN)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    adj = np.maximum.accumulate([(m - i) * p[j] for i, j in enumerate(order)])
    out[order] = np.minimum(1.0, adj)
    return out


def min_attainable_holm(B, m):
    """Smallest Holm-adjusted p a family of m bootstrap tests with B replicates can reach."""
    return min(1.0, m * 2.0 / (B + 1))


# ============================================================================
# 4. Attribution shares (Notebook 05 part D)
# ============================================================================

def share_replicates(phi, members, B, rng, chunk=500):
    """Share of mean |phi| carried by `members` for B flow-bootstrap replicates (flows resampled with
    replacement). Returns (B,) array; the point value is share(|phi|.mean(0))."""
    A = np.abs(np.asarray(phi, dtype="float64"))
    mem = np.asarray(members, bool)
    tot, part = A.sum(1), A[:, mem].sum(1)
    n = len(A)
    out = np.empty(B)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        C = rng.multinomial(n, np.full(n, 1.0 / n), size=c).astype(float)
        out[s:s + c] = _safe_div(C @ part, C @ tot, fill=np.nan)
    return out


def share_point(phi, members):
    g = np.abs(np.asarray(phi, dtype="float64")).mean(0)
    return float(g[np.asarray(members, bool)].sum() / g.sum()) if g.sum() > 0 else float("nan")


# ============================================================================
# 5. Self-tests (synthetic data with known answers)
# ============================================================================

def self_tests(log=print, seed=0, reps=200):
    from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef
    rng = np.random.default_rng(seed)
    res = []

    def check(name, value, ok, expected):
        res.append(dict(test=name, value=float(value), expected=expected, passed=bool(ok)))
        log(f"  {'PASS' if ok else 'FAIL'}  {name}: {value:.6g} (expected {expected})")

    n = 3000
    y = (rng.random(n) < 0.3).astype(int)
    p1 = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    p1[rng.random(n) < 0.2] = 0.5          # ties, and rows exactly at the threshold
    strata = np.where(y == 1, "A", np.where(rng.random(n) < 0.5, "B", "C"))
    w = np.where(strata == "A", 2.0, np.where(strata == "B", 7.5, 1.3))
    W = np.vstack([w, w * rng.poisson(1.0, n)])
    errs = []
    for Wi in W:
        errs.append(abs(macro_f1_binary(Wi[None], y, p1)[0] -
                        f1_score(y, (p1 >= 0.5).astype(int), average="macro", labels=np.unique(y), sample_weight=Wi, zero_division=0)))
        errs.append(abs(mcc_binary(Wi[None], y, p1)[0] - matthews_corrcoef(y, (p1 >= 0.5).astype(int), sample_weight=Wi)))
        keep = Wi > 0
        errs.append(abs(average_precision(Wi[None], y, p1)[0] - average_precision_score(y[keep], p1[keep], sample_weight=Wi[keep])))
    check("vectorised Macro-F1, MCC and PR-AUC equal scikit-learn (weighted, ties)", max(errs), max(errs) < 1e-10, "< 1e-10")

    P = np.c_[1 - p1, p1]
    conf = P.max(1); hit = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, 16); b = ece_bins(conf)
    ref = sum(abs(np.sum((hit - conf)[b == k] * w[b == k])) for k in range(15)) / w.sum()
    ref2 = 0.0
    for k in range(15):   # textbook definition with np.digitize, as nb03_lib.ece_top_label
        m = np.clip(np.digitize(conf, edges[1:-1]), 0, 14) == k
        if m.any():
            ref2 += w[m].sum() / w.sum() * abs(np.average(hit[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    e = ece_top_linear(w[None], y, P)[0]
    check("linear-form ECE equals the binned definition", max(abs(e - ref), abs(e - ref2)), max(abs(e - ref), abs(e - ref2)) < 1e-12, "< 1e-12")

    C = stratified_counts(strata_index(strata), n, 50, rng)
    sizes_ok = all((C[:, strata == s].sum(1) == (strata == s).sum()).all() for s in np.unique(strata))
    check("stratified counts keep every stratum size", float(sizes_ok), sizes_ok, "1")

    pv = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    exp = np.array([0.03, 0.06, 0.06, 0.02, np.nan])
    err = np.nanmax(np.abs(holm(pv) - exp))
    check("Holm adjustment on a textbook example", err, err < 1e-12 and np.isnan(holm(pv)[-1]), "< 1e-12")

    # calibration of the two-level bootstrap test under the null: two models with identical expected Macro-F1
    rej, B = 0, 400
    for r in range(reps):
        rr = np.random.default_rng(1000 + r)
        per_seed = []
        for s in range(5):
            yy = (rr.random(400) < 0.3).astype(int)
            pa = np.where(rr.random(400) < 0.85, yy, 1 - yy).astype(float)
            pb = np.where(rr.random(400) < 0.85, yy, 1 - yy).astype(float)
            ww = np.ones(400); st = yy.astype(str)
            d = np.concatenate([macro_f1_binary(Wb, yy, pa) - macro_f1_binary(Wb, yy, pb)
                                for _, Wb in iter_replicate_weights(ww, st, B, rr)])
            per_seed.append(d)
        rej += boot_p(two_level(per_seed, rr)) < 0.05
    rate = rej / reps
    check(f"two-level bootstrap: false-positive rate at 5 % under the null ({reps} data sets)", rate, rate <= 0.09, "<= 0.09")

    # power: a 5-point accuracy difference with 5 seeds x 2000 rows is detected
    rr = np.random.default_rng(7)
    per_seed = []
    for s in range(5):
        yy = (rr.random(2000) < 0.3).astype(int)
        pa = np.where(rr.random(2000) < 0.90, yy, 1 - yy).astype(float)
        pb = np.where(rr.random(2000) < 0.85, yy, 1 - yy).astype(float)
        per_seed.append(np.concatenate([macro_f1_binary(Wb, yy, pa) - macro_f1_binary(Wb, yy, pb)
                                        for _, Wb in iter_replicate_weights(np.ones(2000), yy.astype(str), 1000, rr)]))
    pp = boot_p(two_level(per_seed, rr))
    check("two-level bootstrap detects a real 5-point difference", pp, pp < 0.01, "< 0.01")

    phi = rng.normal(size=(64, 10)); mem = np.zeros(10, bool); mem[:3] = True
    rep = share_replicates(phi, mem, 2000, rng)
    sp = share_point(phi, mem)
    ok = abs(np.mean(rep) - sp) < 0.01 and abs(share_point(np.c_[np.ones((5, 3)), np.zeros((5, 7))], mem) - 1) < 1e-12
    check("attribution share: point value and bootstrap mean agree", abs(np.mean(rep) - sp), ok, "< 0.01")
    return res
