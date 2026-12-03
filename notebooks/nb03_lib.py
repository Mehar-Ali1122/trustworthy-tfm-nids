"""nb03_lib.py: shared code for Notebook 03 (model comparison) and later notebooks.

Contents
--------
1. Sampling: weighted evaluation samples, stratified contexts, tree training caps, group-aware inner validation
2. Models: XGBoost / LightGBM tuning and fitting, TabPFN / TabICL fitting, probability alignment
3. Metrics: weighted binary and multiclass metrics, per-class recall, ECE
4. Aggregation: mean +/- SD over seeds, paired differences with t-intervals
5. Publication style: colour-blind-safe palette, Word-readable sizes, 600 dpi export, automatic figure QC
6. Tables: CSV, LaTeX (booktabs) and Word (.docx) export, plus Word documents that preview every
   figure and table at journal column width

Every number reported by the notebook is computed from files written by these functions; nothing is
hard-coded. Weighted metrics: the evaluation set is a class-stratified sample of the test part with
Horvitz-Thompson weights (weight = test rows of the class / sampled rows of the class), so weighted
metrics estimate the metrics on the full test part while rare classes are fully represented.
"""
from __future__ import annotations

import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LIB_VERSION = "nb03-v2.0-2026-11-28"

# ============================================================================
# 1. Sampling
# ============================================================================

def stratified_eval_sample(rows, strata, per_class, rng, big_class_cap=None, big_class_label=None):
    """Class-stratified sample of `rows` (positions) with Horvitz-Thompson weights.

    Every stratum keeps min(n, per_class) rows (a larger cap for `big_class_label`, typically
    Benign, whose false-positive rate needs a tighter estimate). Returns (rows, weights), rows sorted.
    """
    rows = np.asarray(rows)
    strata = np.asarray(strata)
    out_r, out_w = [], []
    for s in pd.unique(strata):
        idx = rows[strata == s]
        cap = big_class_cap if (big_class_label is not None and s == big_class_label and big_class_cap) else per_class
        if cap is None or len(idx) <= cap:
            take = idx
        else:
            take = rng.choice(idx, cap, replace=False)
        out_r.append(take)
        out_w.append(np.full(len(take), len(idx) / max(1, len(take)), dtype="float64"))
    r = np.concatenate(out_r) if out_r else np.array([], dtype=rows.dtype)
    w = np.concatenate(out_w) if out_w else np.array([], dtype="float64")
    order = np.argsort(r, kind="stable")
    return r[order], w[order]


def stratified_context(rows, labels, n, rng, min_per_class=10):
    """n training rows with at least min(min_per_class, available) rows of every class; the rest
    uniformly at random (so class shares follow the training data apart from the floor)."""
    rows = np.asarray(rows)
    labels = np.asarray(labels)
    if n >= len(rows):
        return np.sort(rows)
    perm = rng.permutation(len(rows))
    floor = []
    for c in pd.unique(labels):
        pc = perm[labels[perm] == c]
        floor.append(pc[:min_per_class])
    floor = np.concatenate(floor) if floor else np.array([], int)
    if len(floor) > n:   # more classes x floor than n: keep the floor of the rarest classes first
        floor = floor[:n]
    rest = perm[~np.isin(perm, floor)]
    take = np.concatenate([floor, rest[: max(0, n - len(floor))]])
    return np.sort(rows[take])


def capped_train_rows(rows, labels, cap, rng, keep_small=1000):
    """Uniform sample of at most `cap` training rows; every row of a class with fewer than
    `keep_small` training rows is kept, so rare classes are not thinned further."""
    rows = np.asarray(rows)
    if cap is None or len(rows) <= cap:
        return np.sort(rows), False
    labels = np.asarray(labels)
    vc = pd.Series(labels).value_counts()
    small = np.isin(labels, vc.index[vc < keep_small].to_numpy())
    big_idx = np.flatnonzero(~small)
    n_big = max(0, cap - int(small.sum()))
    take = np.concatenate([np.flatnonzero(small), rng.choice(big_idx, min(n_big, len(big_idx)), replace=False)])
    return np.sort(rows[take]), True


def group_inner_split(n, groups, labels, val_frac, rng):
    """Inner train/validation split of n rows for early stopping and tuning. Rows with the same
    near-duplicate group id stay on one side (groups=None: plain random split). A class that would
    be missing from the inner training side is moved back to it entirely."""
    if groups is None:
        is_val = rng.random(n) < val_frac
    else:
        g = pd.factorize(np.asarray(groups))[0]
        gv = rng.random(g.max() + 1) < val_frac
        is_val = gv[g]
    labels = np.asarray(labels)
    for c in np.unique(labels):
        m = labels == c
        if not (m & ~is_val).any():
            is_val[m] = False
    if not is_val.any() or is_val.all():   # degenerate (tiny data): fall back to a random split
        is_val = rng.random(n) < val_frac
        is_val[np.flatnonzero(~is_val)[:0]] = False
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


# ============================================================================
# 2. Models
# ============================================================================

def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


TREE_DEFAULTS = {
    "xgboost": dict(max_depth=8, learning_rate=0.1, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=1.0),
    "lightgbm": dict(num_leaves=63, learning_rate=0.05, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                     reg_lambda=0.0),
}


def sample_tree_params(kind, rng):
    """One random configuration from the tuning space (log-uniform learning rate and L2)."""
    lr = float(np.exp(rng.uniform(np.log(0.02), np.log(0.3))))
    lam = float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0))))
    if kind == "xgboost":
        return dict(max_depth=int(rng.choice([4, 6, 8, 10, 12])), learning_rate=lr,
                    min_child_weight=float(rng.choice([1, 3, 10])), subsample=float(rng.uniform(0.6, 1.0)),
                    colsample_bytree=float(rng.uniform(0.5, 1.0)), reg_lambda=lam)
    return dict(num_leaves=int(rng.choice([15, 31, 63, 127, 255])), learning_rate=lr,
                min_child_samples=int(rng.choice([5, 10, 20, 50, 100])), subsample=float(rng.uniform(0.6, 1.0)),
                colsample_bytree=float(rng.uniform(0.5, 1.0)), reg_lambda=lam)


def _make_tree(kind, params, n_classes, seed, n_rounds, es_rounds, n_jobs, device):
    if kind == "xgboost":
        from xgboost import XGBClassifier
        obj = dict(objective="binary:logistic", eval_metric="logloss") if n_classes == 2 else \
            dict(objective="multi:softprob", eval_metric="mlogloss")
        return XGBClassifier(n_estimators=n_rounds, tree_method="hist", device=device, random_state=seed,
                             n_jobs=n_jobs, early_stopping_rounds=es_rounds, max_bin=256, **obj, **params)
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=n_rounds, random_state=seed, n_jobs=n_jobs, verbose=-1,
                          subsample_freq=1, **params)


class ConstantModel:
    """Fallback when the training rows hold a single class."""
    def __init__(self, n):
        self.n = n

    def predict_proba(self, X):
        return np.ones((len(X), 1))


def fit_tree(kind, params, Xtr, ytr, n_classes, seed, n_rounds, es_rounds=None, Xva=None, yva=None,
             n_jobs=-1, device="cpu"):
    """Fit one tree ensemble. With a validation set: early stopping, returns best iteration.
    Labels must be 0..n_classes-1 and every class must appear in ytr."""
    if n_classes < 2:
        return ConstantModel(len(ytr)), 0
    use_es = Xva is not None and es_rounds is not None and len(yva) > 0
    if use_es:   # validation rows of classes unknown to training would break the objective
        ok = yva < n_classes
        Xva, yva = Xva[ok], yva[ok]
        use_es = len(yva) > 0
    m = _make_tree(kind, params, n_classes, seed, n_rounds, es_rounds if use_es else None, n_jobs, device)
    if kind == "xgboost":
        if use_es:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            best = int(getattr(m, "best_iteration", n_rounds - 1)) + 1
        else:
            m.fit(Xtr, ytr, verbose=False)
            best = n_rounds
    else:
        import lightgbm as lgb
        if use_es:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
            best = int(m.best_iteration_ or n_rounds)
        else:
            m.fit(Xtr, ytr)
            best = n_rounds
    return m, best


def val_logloss(model, X, y, n_classes):
    p = predict_proba_safe(model, X, n_classes)
    ok = y < n_classes
    p = np.clip(p[ok], 1e-15, 1)
    return float(-np.mean(np.log(p[np.arange(ok.sum()), y[ok]])))


def tune_tree(kind, Xtr, ytr, Xva, yva, n_classes, trials, seed, n_rounds, es_rounds, n_jobs=-1, device="cpu",
              log=None):
    """Random search: trial 0 is the default configuration, trials 1.. are random draws.
    Selection criterion: validation log loss at the early-stopped iteration."""
    rng = np.random.default_rng(10_000 + seed)
    best = None
    hist = []
    for t in range(max(1, trials)):
        params = dict(TREE_DEFAULTS[kind]) if t == 0 else sample_tree_params(kind, rng)
        t0 = time.perf_counter()
        m, it = fit_tree(kind, params, Xtr, ytr, n_classes, seed, n_rounds, es_rounds, Xva, yva, n_jobs, device)
        ll = val_logloss(m, Xva, yva, n_classes) if len(yva) else float("nan")
        hist.append({"trial": t, "val_logloss": ll, "best_iteration": it, "seconds": time.perf_counter() - t0, **params})
        if best is None or (np.isfinite(ll) and ll < best[0]):
            best = (ll, params, it)
        del m
    if log:
        log(f"      tuned {kind}: {len(hist)} trials, best val log loss {best[0]:.4f}, iterations {best[2]}")
    return {"params": best[1], "best_iteration": int(best[2]), "val_logloss": best[0], "history": hist}


def predict_proba_safe(model, X, n_classes, chunk=None, min_chunk=1_000):
    """Probabilities with exactly n_classes columns (local label space), computed in row chunks.
    On a GPU out-of-memory error the chunk size is halved (down to min_chunk) and the prediction retried;
    predictions do not depend on the chunk size (rows are predicted independently given the context)."""
    if isinstance(model, ConstantModel):
        return np.ones((len(X), 1))
    chunk = len(X) if chunk is None else max(1, int(chunk))
    while True:
        try:
            if len(X) <= chunk:
                p = np.asarray(model.predict_proba(X), dtype="float64")
            else:
                p = np.vstack([np.asarray(model.predict_proba(X[i:i + chunk]), dtype="float64")
                               for i in range(0, len(X), chunk)])
            break
        except Exception as e:
            if not is_oom(e) or chunk <= min_chunk:
                raise
            free_gpu()
            chunk = max(min_chunk, chunk // 2)
            print(f"      out of GPU memory while predicting; retrying with {chunk:,} rows per call")
    if p.ndim == 1:
        p = np.c_[1 - p, p]
    if p.shape[1] != n_classes:
        # the model saw fewer classes than the local label space (should not happen; guarded anyway)
        cls = np.asarray(getattr(model, "classes_", np.arange(p.shape[1]))).astype(int)
        q = np.zeros((len(X), n_classes))
        q[:, cls] = p
        p = q
    return p


TABPFN_VERSIONS = {"v2": "V2", "v2.5": "V2_5", "v2.6": "V2_6", "v3": "V3", "v3.5": "V3_5"}


def make_tabpfn(version, n_estimators, seed, device, fit_mode="fit_preprocessors"):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    ver = getattr(ModelVersion, TABPFN_VERSIONS[version])
    kw = {"kv_cache_precision": "auto"} if fit_mode == "fit_with_cache" else {}   # keep computed dtype (no int8 quantisation)
    return TabPFNClassifier.create_default_for_version(
        ver, n_estimators=n_estimators, device=device, random_state=seed, fit_mode=fit_mode,
        ignore_pretraining_limits=True, **kw)


def make_tabicl(n_estimators, seed, device, checkpoint="tabicl-classifier-v2-20260212.ckpt", kv_cache=False):
    from tabicl import TabICLClassifier
    return TabICLClassifier(n_estimators=n_estimators, random_state=seed, device=device,
                            checkpoint_version=checkpoint, verbose=False, kv_cache=kv_cache)


def _fit_tabpfn(X, y, seed, dev, cfg, fit_mode, log):
    info = {}
    m = make_tabpfn(cfg["TABPFN_VERSION"], cfg["TFM_N_ESTIMATORS"], seed, dev, fit_mode)
    try:
        m.fit(X, y)
        info["many_class_wrapper"] = False
    except Exception as e:
        if "classes" not in str(e).lower() or "exceed" not in str(e).lower():
            raise
        from tabpfn_extensions.many_class import ManyClassClassifier
        if log:
            log(f"      TabPFN: {len(np.unique(y))} classes exceed the native limit; using ManyClassClassifier (ECOC)")
        m = ManyClassClassifier(estimator=make_tabpfn(cfg["TABPFN_VERSION"], cfg["TFM_N_ESTIMATORS"], seed, dev,
                                                      "fit_preprocessors"),   # no KV cache inside the ECOC wrapper (memory)
                                random_state=seed)
        m.fit(X, y)
        info["many_class_wrapper"] = True
    return m, info


def fit_tfm(name, X, y, seed, cfg, log=None):
    """Fit TabPFN or TabICL on a context. TabPFN above its class limit is wrapped in the ECOC
    ManyClassClassifier (tabpfn-extensions); TabICL switches to its own hierarchical mode.
    With cfg TFM_KV_CACHE the context key-value cache is built once at fit (identical predictions, faster);
    if that fails (out of memory, or a mode that refuses the cache) the model is refitted without it.
    Returns (model, info dict)."""
    dev = "cuda" if has_cuda() else "cpu"
    seed = int(seed)
    info = {"device": dev}
    want_cache = bool(cfg.get("TFM_KV_CACHE", False))
    if name == "tabpfn":
        mode = cfg.get("TABPFN_FIT_MODE", "fit_preprocessors")
        try:
            m, extra = _fit_tabpfn(X, y, seed, dev, cfg, mode, log)
        except Exception as e:
            if mode != "fit_with_cache":
                raise
            if log:
                log(f"      TabPFN: KV cache not usable ({type(e).__name__}: {str(e)[:120]}); refitting without it")
            free_gpu()
            mode = "fit_preprocessors"
            m, extra = _fit_tabpfn(X, y, seed, dev, cfg, mode, log)
        info.update(extra, version=cfg["TABPFN_VERSION"],
                    fit_mode="fit_preprocessors" if extra.get("many_class_wrapper") else mode)
        return m, info
    if name == "tabicl":
        ck = cfg.get("TABICL_CHECKPOINT", "tabicl-classifier-v2-20260212.ckpt")
        used_cache = want_cache
        try:
            m = make_tabicl(cfg["TFM_N_ESTIMATORS"], seed, dev, ck, kv_cache=want_cache)
            m.fit(X, y)
        except Exception as e:
            if not want_cache:
                raise
            if log and "number of classes" not in str(e):   # the class-limit case is expected (hierarchical mode)
                log(f"      TabICL: KV cache not usable ({type(e).__name__}: {str(e)[:120]}); refitting without it")
            free_gpu()
            used_cache = False
            m = make_tabicl(cfg["TFM_N_ESTIMATORS"], seed, dev, ck, kv_cache=False)
            m.fit(X, y)
        mc = getattr(getattr(m, "model_", None), "max_classes", None)
        info["native_max_classes"] = int(mc) if mc is not None else None
        info["hierarchical"] = bool(mc is not None and len(np.unique(y)) > mc)
        info["checkpoint"] = ck
        info["kv_cache"] = used_cache
        return m, info
    raise ValueError(name)


def is_oom(e):
    s = f"{type(e).__name__} {e}".lower()
    return "out of memory" in s or "outofmemory" in s or "cuda error: out of memory" in s


# ============================================================================
# 3. Metrics (weighted)
# ============================================================================

def ece_top_label(y, p, w=None, bins=15):
    """Expected calibration error of the top-label confidence, equal-width bins, weighted."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    tot = w.sum()
    e = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            wk = w[m].sum()
            e += wk / tot * abs(np.average(acc[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    return float(e)


def binary_metrics(y, p1, w, threshold=0.5):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                                 roc_auc_score)
    y = np.asarray(y).astype(int)
    pred = (p1 >= threshold).astype(int)
    out = {}
    both = len(np.unique(y)) == 2
    out["macro_f1"] = float(f1_score(y, pred, average="macro", labels=np.unique(y), sample_weight=w, zero_division=0))
    out["mcc"] = float(matthews_corrcoef(y, pred, sample_weight=w)) if both else float("nan")
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred, sample_weight=w)) if both else float("nan")
    out["roc_auc"] = float(roc_auc_score(y, p1, sample_weight=w)) if both else float("nan")
    out["pr_auc"] = float(average_precision_score(y, p1, sample_weight=w)) if both else float("nan")
    pos, neg = y == 1, y == 0
    out["detection_rate"] = float(np.average(pred[pos], weights=w[pos])) if pos.any() else float("nan")
    out["fpr"] = float(np.average(pred[neg], weights=w[neg])) if neg.any() else float("nan")
    out["attack_f1"] = float(f1_score(y, pred, pos_label=1, sample_weight=w, zero_division=0)) if pos.any() else float("nan")
    pc = np.clip(p1, 1e-15, 1 - 1e-15)
    out["brier"] = float(np.average((p1 - y) ** 2, weights=w))
    out["nll"] = float(np.average(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)), weights=w))
    out["ece"] = ece_top_label(y, np.c_[1 - p1, p1], w)
    return out


def multiclass_metrics(y, P, w):
    """y: global class index, P: probabilities over the global label space."""
    from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
    pred = P.argmax(1)
    labs = np.unique(y)
    out = {"macro_f1": float(f1_score(y, pred, labels=labs, average="macro", sample_weight=w, zero_division=0)),
           "weighted_f1": float(f1_score(y, pred, labels=labs, average="weighted", sample_weight=w, zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred, sample_weight=w)),
           "mcc": float(matthews_corrcoef(y, pred, sample_weight=w)),
           "accuracy": float(np.average(pred == y, weights=w))}
    Pc = np.clip(P, 1e-15, 1)
    Pc = Pc / Pc.sum(1, keepdims=True)
    out["nll"] = float(np.average(-np.log(Pc[np.arange(len(y)), y]), weights=w))
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1
    out["brier"] = float(np.average(((P - onehot) ** 2).sum(1), weights=w))
    out["ece"] = ece_top_label(y, P, w)
    return out


def per_group_recall(groups, correct, w, n_test_by_group, min_rows=30, rare_name="rare (pooled)"):
    """Recall (share of rows predicted correctly) per group; groups with fewer than `min_rows` rows
    in the full test part are pooled into one 'rare' group. Returns {group: (recall, n_test)}."""
    groups = np.asarray(groups).astype(str)
    out = {}
    rare_mask = np.zeros(len(groups), bool)
    for g in pd.unique(groups):
        m = groups == g
        n_full = int(n_test_by_group.get(g, m.sum()))
        if n_full < min_rows:
            rare_mask |= m
            continue
        out[g] = (float(np.average(correct[m], weights=w[m])), n_full)
    if rare_mask.any():
        n_full = int(sum(int(n_test_by_group.get(g, 0)) for g in pd.unique(groups[rare_mask])))
        out[rare_name] = (float(np.average(correct[rare_mask], weights=w[rare_mask])), n_full)
    return out


# ============================================================================
# 4. Aggregation
# ============================================================================

def clipped_err(center, half, lo, hi):
    """Asymmetric error-bar array (2, n) for center +/- half, clipped to the feasible range [lo, hi].
    Error bars are display only; tables keep the unclipped mean +/- SD / CI."""
    c = np.asarray(center, dtype=float); h = np.nan_to_num(np.asarray(half, dtype=float))
    low = np.clip(c - h, lo, hi); high = np.clip(c + h, lo, hi)
    return np.vstack([np.nan_to_num(c - low), np.nan_to_num(high - c)])


def t_interval(x, level=0.95):
    """Mean and two-sided t-interval half-width of a sample (NaN half-width for n < 2)."""
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(x[0]), float("nan"), 1
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(h), n


def fmt_pm(mean, sd, scale=100.0, digits=2):
    if mean is None or not np.isfinite(mean):
        return "–"
    if sd is None or not np.isfinite(sd):
        return f"{mean*scale:.{digits}f}"
    return f"{mean*scale:.{digits}f} ± {sd*scale:.{digits}f}"


# ============================================================================
# 5. Publication style and figure QC
# ============================================================================

# Okabe-Ito based categorical palette; validated (light surface) with the dataviz skill's validator:
# all pairs pass the CVD separation check (worst deutan dE 10.3), all colours >= 3:1 contrast on white.
MODEL_COLORS = {"xgboost": "#0072B2", "lightgbm": "#009E73", "tabpfn": "#D55E00", "tabicl": "#AA3377"}
MODEL_MARKERS = {"xgboost": "o", "lightgbm": "s", "tabpfn": "D", "tabicl": "^"}
MODEL_NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "tabpfn": "TabPFN", "tabicl": "TabICL"}
SETTING_NAMES = {"random": "Random", "dedup": "Deduplicated", "temporal_forward": "Temporal"}
SETTING_SHORT = {"random": "Random", "dedup": "Dedup.", "temporal_forward": "Temporal"}
DATASET_NAMES = {"cic2017_original": "CIC-IDS2017 (original)", "cic2017_corrected": "CIC-IDS2017 (corrected)",
                 "nf_unsw": "NF-UNSW-NB15-v3", "nf_ton": "NF-ToN-IoT-v3", "nf_cse2018": "NF-CSE-CIC-IDS2018-v3"}
DATASET_SHORT = {"cic2017_original": "CIC-17 orig.", "cic2017_corrected": "CIC-17 corr.", "nf_unsw": "UNSW-NB15",
                 "nf_ton": "ToN-IoT", "nf_cse2018": "CSE-CIC-18"}
METRIC_NAMES = {"macro_f1": "Macro-F1", "mcc": "MCC", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
                "balanced_accuracy": "Bal. acc.", "detection_rate": "DR", "fpr": "FPR", "attack_f1": "Attack F1",
                "brier": "Brier", "nll": "NLL", "ece": "ECE", "weighted_f1": "Weighted-F1", "accuracy": "Accuracy"}
LOWER_IS_BETTER = {"fpr", "brier", "nll", "ece"}

# Elsevier artwork widths: single column 90 mm, 1.5 column 140 mm, double column 190 mm.
WIDTH_1COL, WIDTH_15COL, WIDTH_2COL = 90 / 25.4, 140 / 25.4, 190 / 25.4
MIN_FONT_PT = 7.0          # smallest text allowed at final printed size
MIN_LINE_PT = 0.75         # thinnest data/axis line allowed
TEXT_BLACK = "#000000"


def model_label(model, regime, main_n=None):
    base = MODEL_NAMES.get(model, model)
    if regime == "full":
        return f"{base} (full data)"
    n = int(regime[1:]) if regime.startswith("N") else None
    return f"{base} ({_fmt_n(n)} rows)" if n else base


def _fmt_n(n):
    if n is None:
        return ""
    return f"{n//1000}k" if n >= 1000 and n % 1000 == 0 else f"{n:,}"


def series_style(model, regime):
    """Trees on the full training data: filled markers, solid line. Any model on a matched
    context: TFMs filled, trees hollow with a dashed line (so colour is never the only cue)."""
    c = MODEL_COLORS[model]
    tree = model in ("xgboost", "lightgbm")
    matched_tree = tree and regime != "full"
    return dict(color=c, marker=MODEL_MARKERS[model], markersize=6.5,
                markerfacecolor="white" if matched_tree else c, markeredgecolor=c, markeredgewidth=1.5,
                linestyle=(0, (4, 2)) if matched_tree else "-", linewidth=1.6)


def set_pub_style():
    import matplotlib as mpl
    from matplotlib import font_manager
    avail = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"] if f in avail), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.title_fontsize": 9,
        "text.color": TEXT_BLACK, "axes.labelcolor": TEXT_BLACK, "axes.edgecolor": TEXT_BLACK,
        "xtick.color": TEXT_BLACK, "ytick.color": TEXT_BLACK, "axes.titlecolor": TEXT_BLACK,
        "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
        "lines.linewidth": 1.6, "lines.markersize": 6.5, "errorbar.capsize": 2.5,
        "axes.grid": True, "grid.color": "#BDBDBD", "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": True, "legend.edgecolor": TEXT_BLACK, "legend.framealpha": 1.0, "legend.fancybox": False,
        "figure.dpi": 110, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "mathtext.default": "regular",
    })
    return family


def _luminance(c):
    import matplotlib.colors as mc
    r, g, b, a = mc.to_rgba(c)
    def lin(u):
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b), a


def qc_figure(fig, name):
    """Automatic checks on a finished figure: text size, text colour/opacity, line widths,
    marker sizes, overlapping tick labels. Returns a list of problem strings (empty = pass)."""
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    issues = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        fs = t.get_fontsize()
        if fs < MIN_FONT_PT - 1e-6:
            issues.append(f"text '{t.get_text()[:30]}' is {fs:.1f} pt (< {MIN_FONT_PT} pt)")
        lum, a = _luminance(t.get_color())
        alpha = t.get_alpha()
        if (alpha is not None and alpha < 1) or a < 1:
            issues.append(f"text '{t.get_text()[:30]}' is semi-transparent")
        if 0.08 < lum < 0.75:   # neither near-black nor white-on-dark-cell
            issues.append(f"text '{t.get_text()[:30]}' colour is grey-ish (luminance {lum:.2f})")
    skip = set()
    for ax in fig.axes:
        skip.update(map(id, ax.get_xgridlines() + ax.get_ygridlines()))
        for axis in (ax.xaxis, ax.yaxis):
            skip.update(map(id, axis.get_ticklines(minor=False)))
            skip.update(map(id, axis.get_ticklines(minor=True)))
    for ln in fig.findobj(Line2D):
        if not ln.get_visible() or id(ln) in skip:
            continue
        if ln.get_gid() == "guide":      # deliberate light separators (like grid lines)
            continue
        ls = ln.get_linestyle()
        if ls not in ("None", "none", "", " ") and len(ln.get_xdata()) > 1 and ln.get_linewidth() < MIN_LINE_PT:
            issues.append(f"line '{ln.get_label()[:30]}' is {ln.get_linewidth():.2f} pt wide")
        if ln.get_marker() not in (None, "None", "none", "", " ") and ln.get_markersize() < 3:
            issues.append(f"markers of '{ln.get_label()[:30]}' are {ln.get_markersize():.1f} pt")
    for ax in fig.axes:
        for which, axis_labels in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            labs = [l for l in axis_labels if l.get_visible() and l.get_text().strip()]
            for l1, l2 in zip(labs[:-1], labs[1:]):
                rot = abs(l1.get_rotation()) % 180
                if rot in (0, 90) or which == "y":
                    b1, b2 = l1.get_window_extent(rend), l2.get_window_extent(rend)
                    inter = b1.intersection(b1, b2)
                    clash = inter is not None and inter.width > 1 and inter.height > 1
                else:
                    # rotated labels are parallel strips; they clash when the perpendicular gap between their
                    # anchors is smaller than one text line
                    gap = abs(l2.get_window_extent(rend).x1 - l1.get_window_extent(rend).x1) * math.sin(math.radians(rot))
                    clash = gap < 0.95 * l1.get_fontsize() * fig.dpi / 72
                if clash:
                    issues.append(f"tick labels overlap in an axis of '{ax.get_title()[:30]}'")
                    break
    w, h = fig.get_size_inches()
    if w > WIDTH_2COL + 0.05:
        issues.append(f"figure is {w:.2f} in wide (> double column {WIDTH_2COL:.2f} in)")
    return sorted(set(issues))


def save_fig(fig, path_stem, formats=("png", "pdf", "svg"), qc_log=None, show=True):
    """Save at 600 dpi (PNG) plus vector PDF and SVG, run QC, verify the PNG resolution, and (show=True)
    display the saved PNG inline in the notebook cell."""
    import matplotlib.pyplot as plt
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    issues = qc_figure(fig, path_stem.name)
    for ext in formats:
        kw = {"dpi": 600} if ext in ("png", "tiff") else {}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path_stem.with_suffix("." + ext), **kw)
    png = path_stem.with_suffix(".png")
    if png.exists():
        from PIL import Image
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))
            wpx, hpx = im.size
        if abs(dpi[0] - 600) > 1:
            issues.append(f"PNG dpi is {dpi[0]}")
        rec = {"figure": path_stem.name, "png_px": f"{wpx}x{hpx}", "width_in_at_600dpi": round(wpx / 600, 2),
               "height_in_at_600dpi": round(hpx / 600, 2), "dpi": round(float(dpi[0]), 1),
               "qc_pass": not issues, "issues": "; ".join(issues)}
    else:
        rec = {"figure": path_stem.name, "qc_pass": not issues, "issues": "; ".join(issues)}
    if qc_log is not None:
        qc_log.append(rec)
    plt.close(fig)
    if show and png.exists():
        show_png(png)
    return rec


def _in_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and hasattr(ip, "kernel")
    except Exception:
        return False


def show_png(png, max_px=1500):
    """Display a saved PNG inline: exactly the file that was written, downscaled for the screen only
    (the file on Drive keeps 600 dpi)."""
    if not _in_notebook():
        return
    import io
    from PIL import Image
    from IPython.display import Image as IPImage, display
    with Image.open(png) as im:
        im = im.convert("RGB")
        if im.width > max_px:
            im = im.resize((max_px, round(im.height * max_px / im.width)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    display(IPImage(data=buf.getvalue(), width=min(max_px, 1000)))


def show_table(df, caption=None, bold=None, note=None):
    """Display a whole table inline (all rows), caption above, best values in bold, note below."""
    if not _in_notebook():
        return
    from IPython.display import display, HTML
    try:
        sty = df.style.hide(axis="index")
        if bold is not None:
            mask = bold.reindex(index=df.index, columns=df.columns).fillna(False).astype(bool)
            sty = sty.apply(lambda _: np.where(mask, "font-weight: bold", ""), axis=None)
        sty = sty.set_table_styles([
            {"selector": "caption", "props": "caption-side: top; text-align: left; font-weight: bold; color: black; font-size: 13px; padding-bottom: 6px;"},
            {"selector": "th", "props": "text-align: center; color: black; border-bottom: 1px solid black; padding: 2px 8px;"},
            {"selector": "td", "props": "color: black; padding: 2px 8px; white-space: nowrap;"},
            {"selector": "", "props": "border-top: 2px solid black; border-bottom: 2px solid black; border-collapse: collapse;"}])
        if caption:
            sty = sty.set_caption(caption)
        display(sty)
    except Exception:  # pandas Styler needs jinja2; fall back to the plain frame
        if caption:
            print(caption)
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250):
            display(df)
    if note:
        display(HTML(f"<p style='color:black; font-size:12px; max-width:1100px'>{note}</p>"))


def legend_handles(series):
    """Legend handles for [(model, regime, label)]."""
    from matplotlib.lines import Line2D
    hs = []
    for model, regime, label in series:
        st = series_style(model, regime)
        hs.append(Line2D([0], [0], label=label, **st))
    return hs


def text_color_on(cmap, norm, v):
    """Black or white annotation text, whichever contrasts better with the cell colour."""
    lum, _ = _luminance(cmap(norm(v)))
    return "white" if lum < 0.30 else TEXT_BLACK


# ============================================================================
# 6. Tables
# ============================================================================

def latex_escape(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("–", "--"), ("Δ", r"$\Delta$"), ("≥", r"$\geq$"), ("†", r"$^\dagger$")]:
        s = s.replace(a, b)
    return s


def to_latex_booktabs(df, caption, label, bold=None, group_col=None, note=None):
    """booktabs table; `bold` is a same-shape boolean frame marking cells to set in bold."""
    cols = list(df.columns)
    align = "".join("l" if (df[c].dtype == object and not str(df[c].iloc[0] if len(df) else "")[:1].isdigit()) else "r"
                    for c in cols) if len(df) else "l" * len(cols)
    L = [r"\begin{table*}[!t]", r"\centering", r"\small", rf"\caption{{{latex_escape(caption)}}}", rf"\label{{{label}}}",
         rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(rf"\textbf{{{latex_escape(c)}}}" for c in cols) + r" \\",
         r"\midrule"]
    prev = None
    for i in range(len(df)):
        row = []
        for j, c in enumerate(cols):
            v = latex_escape(df.iloc[i, j])
            if bold is not None and bool(bold.iloc[i, j]):
                v = rf"\textbf{{{v}}}"
            row.append(v)
        if group_col is not None and prev is not None and df[group_col].iloc[i] != prev:
            L.append(r"\midrule")
        prev = df[group_col].iloc[i] if group_col is not None else None
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if note:
        L.append(rf"\par\smallskip\footnotesize {latex_escape(note)}")
    L.append(r"\end{table*}")
    return "\n".join(L)


def _docx_set_cell_border(cell, **kw):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, val in kw.items():
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        for k, v in val.items():
            el.set(qn(f"w:{k}"), str(v))


def _docx_text(txt):
    """Word-only typography: keep 'mean ± SD' and hyphenated names on one line."""
    return (txt.replace(" ± ", "\u00a0±\u00a0").replace("-", "\u2011"))


def _docx_set_orientation(doc, landscape):
    """Start a new A4 section in the requested orientation, only if it differs from the current one."""
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.shared import Cm
    cur = doc.sections[-1]
    is_land = cur.page_width > cur.page_height
    if is_land == bool(landscape):
        return cur
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    w, h = (Cm(29.7), Cm(21.0)) if landscape else (Cm(21.0), Cm(29.7))
    sec.page_width, sec.page_height = w, h
    return sec


def docx_add_table(doc, df, caption, bold=None, font_pt=8.0, note=None, group_col=None, landscape=False):
    """Journal-style table in Word: caption above, three rules (top, below header, bottom), black
    text, no shading, bold header, column widths sized to content so no value wraps mid-number.
    Returns the table."""
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor, Emu
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    sec = _docx_set_orientation(doc, landscape)
    avail = sec.page_width - sec.left_margin - sec.right_margin
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    r.font.size = Pt(9.5); r.bold = True; r.font.color.rgb = RGBColor(0, 0, 0)
    t = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # --- column widths from content ---
    # min = longest unbreakable token (hyphenated names and 'mean ± SD' never break; header words
    # may wrap only between words); pref = whole cell on one line (text columns capped at 24 chars).
    # If the preferred widths do not fit, every column keeps its minimum and only the slack shrinks.
    def _widths(fp):
        char_w = fp * 0.60 / 72.0  # inches per character, Arial, with margin for bold
        pad = 0.12
        mins, prefs = [], []
        for c in df.columns:
            cells = [str(v) for v in df[c]]
            head_tok = max((len(w) for w in str(c).split()), default=1) * 1.1
            numeric = all(s[:1].isdigit() or s[:1] in "-–+[" for s in cells if s)
            if numeric:
                body = max([len(s) for s in cells] + [1])
                mn = pf_ = max(body, head_tok)
            else:
                tok = max([max((len(w) for w in s.split()), default=1) for s in cells] + [1])
                mn = max(tok, head_tok)
                pf_ = max(mn, min(max([len(s) for s in cells] + [1]), 24))
            mins.append(mn * char_w + pad); prefs.append(pf_ * char_w + pad)
        return mins, prefs
    mins, prefs = _widths(font_pt)
    avail_in0 = avail / 914400.0
    while sum(mins) > avail_in0 and font_pt > MIN_FONT_PT:   # wide table: smaller font (>= 7 pt) before squeezing
        font_pt = max(MIN_FONT_PT, round(font_pt - 0.5, 1))
        mins, prefs = _widths(font_pt)
    avail_in = avail / 914400.0
    if sum(prefs) <= avail_in:
        need = prefs
    elif sum(mins) >= avail_in:
        print(f"  note: table '{caption[:60]}' is wider than the page even at {font_pt} pt; some cells will wrap")
        need = [m * avail_in / sum(mins) for m in mins]
    else:
        slack = avail_in - sum(mins); extra = [p - m for p, m in zip(prefs, mins)]
        need = [m + slack * e / sum(extra) for m, e in zip(mins, extra)]
    widths = [Emu(int(w * 914400)) for w in need]
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for j, w in enumerate(widths):
        t.columns[j].width = w
    rule = {"val": "single", "sz": 8, "color": "000000", "space": 0}
    thin = {"val": "single", "sz": 4, "color": "000000", "space": 0}
    none = {"val": "nil"}
    for i in range(len(df) + 1):
        row = t.rows[i]
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if i == 0:
            th = OxmlElement("w:tblHeader"); trPr.append(th)  # header repeats on every page
        for j, c in enumerate(df.columns):
            cell = t.cell(i, j)
            cell.width = widths[j]
            txt = str(c) if i == 0 else str(df.iloc[i - 1, j])
            cell.text = ""
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or (i > 0 and df[c].dtype == object and not txt[:1].isdigit()
                                                                   and txt[:1] not in "-–+") else WD_ALIGN_PARAGRAPH.CENTER
            run = par.add_run(txt if i == 0 else _docx_text(txt))
            run.font.size = Pt(font_pt); run.font.color.rgb = RGBColor(0, 0, 0)
            run.bold = i == 0 or (bold is not None and i > 0 and bool(bold.iloc[i - 1, j]))
            pf = par.paragraph_format
            pf.space_before = Pt(1); pf.space_after = Pt(1)
            b = {"left": none, "right": none, "top": none, "bottom": none}
            if i == 0:
                b["top"] = rule; b["bottom"] = thin
            if i == len(df):
                b["bottom"] = rule
            if group_col is not None and i > 1 and df[group_col].iloc[i - 1] != df[group_col].iloc[i - 2]:
                b["top"] = {"val": "single", "sz": 2, "color": "000000", "space": 0}
            _docx_set_cell_border(cell, **b)
    if note:
        p = doc.add_paragraph()
        r = p.add_run(note)
        r.font.size = Pt(8); r.font.color.rgb = RGBColor(0, 0, 0)
    doc.add_paragraph()
    return t


def new_docx(title, landscape=False):
    """A4 document, Arial 10 pt black, 2 cm margins (1.5 cm in landscape)."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt, RGBColor, Cm
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"; st.font.size = Pt(10); st.font.color.rgb = RGBColor(0, 0, 0)
    for s in doc.sections:
        if landscape:
            s.orientation = WD_ORIENT.LANDSCAPE
            s.page_width, s.page_height = Cm(29.7), Cm(21.0)
        else:
            s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        m = Cm(1.5) if landscape else Cm(2.0)
        s.left_margin = s.right_margin = m
        s.top_margin = s.bottom_margin = m
    h = doc.add_paragraph()
    r = h.add_run(title); r.bold = True; r.font.size = Pt(12); r.font.color.rgb = RGBColor(0, 0, 0)
    return doc


def export_table(df, stem, caption, bold=None, note=None, group_col=None, docs=(), landscape=False, label=None):
    """Write <stem>.csv (formatted), <stem>.tex (booktabs) and <stem>.docx, and append the table to
    every Word document in `docs`."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False, encoding="utf-8-sig")   # BOM: Excel shows ± correctly
    stem.with_suffix(".tex").write_text(to_latex_booktabs(df, caption, label or f"tab:{stem.name}", bold, group_col, note),
                                        encoding="utf-8")
    d = new_docx(stem.name, landscape=landscape)
    docx_add_table(d, df, caption, bold, note=note, group_col=group_col, landscape=landscape)
    d.save(stem.with_suffix(".docx"))
    for doc in docs:
        docx_add_table(doc, df, caption, bold, note=note, group_col=group_col, landscape=landscape)


def docx_add_figure(doc, png, caption, width_in):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
    doc.add_picture(str(png), width=Inches(width_in))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    r = p.add_run(caption)
    r.font.size = Pt(9); r.font.color.rgb = RGBColor(0, 0, 0)
    doc.add_paragraph()


# ============================================================================
# Small I/O helpers
# ============================================================================

def atomic_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def atomic_parquet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
