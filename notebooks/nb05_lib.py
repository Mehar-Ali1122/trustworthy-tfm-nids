"""nb05_lib: explanation faithfulness methods for Notebook 05 (TabPFN / TabICL vs XGBoost / LightGBM).

Everything here is model-agnostic: a model is a function f(X) -> attack probability (1-D array),
evaluated on preprocessed feature matrices. The same estimator, with the same random draws
(common random numbers), is used for every model, so differences between models are not
differences between explainers or between Monte-Carlo draws.

Sections
 1. Interventional SHAP by antithetic permutation sampling (Strumbelj & Kononenko 2014 estimator,
    one background row per permutation pair)
 2. Deletion / insertion faithfulness curves (feature removal = replacement by background values)
 3. Similarity of attributions (rank correlation, top-k overlap, magnitude ratio)
 4. Label randomisation (graded permutation fraction) for the data/context randomisation test
 5. Paired statistics (t-interval, Holm)
 6. Parquet row reader
 7. Synthetic self-tests with known answers
"""
import math
import time

import numpy as np
import pandas as pd

LIB_VERSION = "nb05-v1.2-2026-11-30"


# ============================================================================
# 1. Interventional SHAP, antithetic permutation sampling
# ============================================================================

def shap_draws(n_features, n_background, n_pairs, rng):
    """Random draws for one instance: n_pairs permutations of the features and, for each, one
    background row index. The reversed permutation of each pair is the antithetic partner."""
    perms = np.stack([rng.permutation(n_features) for _ in range(n_pairs)]) if n_pairs else np.zeros((0, n_features), int)
    bidx = rng.integers(0, n_background, n_pairs)
    return perms, bidx


def _eval(f, X, chunk):
    if len(X) == 0:
        return np.zeros(0)
    if chunk is None or len(X) <= chunk:
        return np.asarray(f(X), dtype="float64").ravel()
    return np.concatenate([np.asarray(f(X[i:i + chunk]), dtype="float64").ravel() for i in range(0, len(X), chunk)])


def shap_permutation(f, X, Z, draws, chunk=50_000, batch_rows=400_000):
    """Interventional Shapley values of f at each row of X with background Z.

    draws: list (one per row of X) of (perms (P, F), bidx (P,)) from shap_draws. For each pair the
    forward pass adds features to the background row z in permutation order, and the backward pass
    adds them in reverse order; the marginal contributions of both passes are averaged.
    The estimate is unbiased for the Shapley values of v(S) = E_z f(x_S, z_~S) (z uniform over Z),
    and satisfies efficiency exactly: sum(phi) = f(x) - mean_pairs f(z_b).

    Returns dict(phi (n, F), se (n, F) standard error over pairs, fx (n,), fbase (n,), n_evals)."""
    X = np.asarray(X)
    Z = np.asarray(Z)
    n, F = X.shape
    phi = np.zeros((n, F))
    se = np.zeros((n, F))
    fx = np.zeros(n)
    fbase = np.zeros(n)
    n_evals = 0
    # rows per instance: f(x) once, f(z_b) per pair, and F-1 intermediate rows per pass (2 passes per pair)
    per_inst = [1 + len(d[0]) * (1 + 2 * (F - 1)) for d in draws]
    i0 = 0
    while i0 < n:
        i1, tot = i0, 0
        while i1 < n and (tot + per_inst[i1] <= batch_rows or i1 == i0):
            tot += per_inst[i1]; i1 += 1
        blocks, index = [], []
        for i in range(i0, i1):
            perms, bidx = draws[i]
            x = X[i]
            rows = [x[None, :]]
            for p in range(len(perms)):
                sig, z = perms[p], Z[bidx[p]]
                rows.append(z[None, :])
                for order in (sig, sig[::-1]):
                    # row k (k = 1..F-1) = background z with the first k features of `order` taken from x
                    M = np.zeros((F - 1, F), dtype=bool)
                    if F > 1:
                        tri = np.tril(np.ones((F - 1, F - 1), dtype=bool))
                        M[:, order[:F - 1]] = tri
                    rows.append(np.where(M, x[None, :], z[None, :]))
            blocks.append(np.concatenate(rows, 0))
        V = _eval(f, np.concatenate(blocks, 0).astype(X.dtype, copy=False), chunk)
        n_evals += len(V)
        off = 0
        for i in range(i0, i1):
            perms, bidx = draws[i]
            P = len(perms)
            v = V[off: off + per_inst[i]]
            off += per_inst[i]
            fxi = v[0]
            pos = 1
            contrib = np.zeros((P, F))
            fb = np.zeros(P)
            for p in range(P):
                fz = v[pos]; pos += 1
                fb[p] = fz
                c = np.zeros(F)
                for order in (perms[p], perms[p][::-1]):
                    mid = v[pos: pos + F - 1]; pos += F - 1
                    path = np.concatenate([[fz], mid, [fxi]])
                    c[order] += np.diff(path)
                contrib[p] = c / 2.0
            fx[i] = fxi
            fbase[i] = fb.mean() if P else fxi
            phi[i] = contrib.mean(0) if P else 0.0
            se[i] = contrib.std(0, ddof=1) / math.sqrt(P) if P > 1 else np.nan
        i0 = i1
    return dict(phi=phi, se=se, fx=fx, fbase=fbase, n_evals=int(n_evals))


def exact_interventional_shapley(f, x, Z):
    """Exact interventional Shapley values by enumerating all subsets (small F only; self-tests)."""
    from itertools import combinations
    F = len(x)
    def v(S):
        R = Z.copy()
        if S:
            R[:, list(S)] = x[list(S)]
        return float(np.mean(f(R)))
    phi = np.zeros(F)
    for i in range(F):
        others = [j for j in range(F) if j != i]
        for k in range(F):
            w = math.factorial(k) * math.factorial(F - k - 1) / math.factorial(F)
            for S in combinations(others, k):
                phi[i] += w * (v(S + (i,)) - v(S))
    return phi


# ============================================================================
# 2. Deletion / insertion faithfulness
# ============================================================================

def removal_grid(F, dense=10, n_log=8):
    """Numbers of removed features at which the curves are evaluated: every k up to `dense`,
    then log-spaced up to F (always includes 0 and F)."""
    ks = set(range(0, min(F, dense) + 1))
    if F > dense:
        ks |= set(np.unique(np.round(np.geomspace(dense, F, n_log)).astype(int)).tolist())
    ks.add(F)
    return np.array(sorted(ks), dtype=int)


def faithfulness_curves(f, X, Zrep, orders, grid, chunk=50_000, batch_rows=400_000):
    """Deletion and insertion curves for every instance and every feature order.

    X: (n, F) instances; Zrep: list of (R, F) arrays, the background rows that replace removed features
    for instance i; orders: list of dicts {name: (F,) order or (m, F) array of orders}; grid: removal counts.
    The explained output is the probability of the class the model predicts for x (attack if f(x) >= 0.5).
    deletion[k]  = mean_r f_pred(x with its first k ordered features replaced by z_r)
    insertion[k] = mean_r f_pred(z_r with its first k ordered features taken from x)
    Returns dict(name -> dict(del=(n, m, G), ins=(n, m, G))), fx (n,), pred (n,), n_evals."""
    X = np.asarray(X)
    n, F = X.shape
    G = len(grid)
    out = {}
    names = list(orders[0].keys()) if n else []
    for nm in names:
        m = np.atleast_2d(orders[0][nm]).shape[0]
        out[nm] = {"del": np.zeros((n, m, G)), "ins": np.zeros((n, m, G))}
    fx = np.zeros(n)
    n_evals = 0
    per_inst = []
    for i in range(n):
        R = len(Zrep[i])
        per_inst.append(1 + sum(np.atleast_2d(orders[i][nm]).shape[0] for nm in names) * R * G * 2)
    i0 = 0
    while i0 < n:
        i1, tot = i0, 0
        while i1 < n and (tot + per_inst[i1] <= batch_rows or i1 == i0):
            tot += per_inst[i1]; i1 += 1
        blocks = []
        for i in range(i0, i1):
            x, Zr = X[i], np.asarray(Zrep[i])
            rows = [x[None, :]]
            for nm in names:
                for o in np.atleast_2d(orders[i][nm]):
                    rank = np.empty(F, dtype=int); rank[o] = np.arange(F)
                    M = rank[None, :] < grid[:, None]          # (G, F): feature removed / inserted at step g
                    for z in Zr:
                        rows.append(np.where(M, z[None, :], x[None, :]))   # deletion
                        rows.append(np.where(M, x[None, :], z[None, :]))   # insertion
            blocks.append(np.concatenate(rows, 0))
        V = _eval(f, np.concatenate(blocks, 0).astype(X.dtype, copy=False), chunk)
        n_evals += len(V)
        off = 0
        for i in range(i0, i1):
            v = V[off: off + per_inst[i]]; off += per_inst[i]
            fx[i] = v[0]
            pred_att = v[0] >= 0.5
            def orient(a):
                return a if pred_att else 1.0 - a
            pos = 1
            R = len(Zrep[i])
            for nm in names:
                for j, o in enumerate(np.atleast_2d(orders[i][nm])):
                    d = np.zeros(G); s = np.zeros(G)
                    for _ in range(R):
                        d += orient(v[pos: pos + G]); pos += G
                        s += orient(v[pos: pos + G]); pos += G
                    out[nm]["del"][i, j] = d / R
                    out[nm]["ins"][i, j] = s / R
        i0 = i1
    return dict(curves=out, fx=fx, pred=(fx >= 0.5).astype(int), n_evals=int(n_evals))


def curve_auc(curve, grid, F):
    """Area under a curve over the removed fraction k/F in [0, 1] (trapezoid rule)."""
    x = np.asarray(grid, float) / max(1, F)
    return np.trapezoid(curve, x, axis=-1) if hasattr(np, "trapezoid") else np.trapz(curve, x, axis=-1)


def shap_order(phi_row, pred_attack, rng=None):
    """Features ordered by their contribution to the predicted class, largest first. Ties (e.g. the
    exactly-zero attributions of unused features) are broken at random so they carry no order."""
    s = phi_row if pred_attack else -phi_row
    tieb = rng.random(len(s)) if rng is not None else np.zeros(len(s))
    return np.lexsort((tieb, -s))


# ============================================================================
# 3. Similarity of attributions
# ============================================================================

def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def global_importance(phi):
    """Mean absolute attribution per feature over the explained instances."""
    return np.abs(np.asarray(phi)).mean(0)


def local_rank_similarity(phiA, phiB, absolute=True):
    """Mean over instances of the Spearman correlation between the two attribution vectors of the
    same instance (absolute values by default, as in Adebayo et al. 2018)."""
    A, B = np.asarray(phiA), np.asarray(phiB)
    if absolute:
        A, B = np.abs(A), np.abs(B)
    v = [spearman(A[i], B[i]) for i in range(len(A))]
    v = np.array(v, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def topk_jaccard(a, b, k):
    a, b = np.asarray(a), np.asarray(b)
    k = min(k, len(a))
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / len(ta | tb) if (ta | tb) else float("nan")


def magnitude_ratio(phiA, phiB):
    """Total absolute attribution of B relative to A (1 = same size)."""
    a = np.abs(np.asarray(phiA)).sum()
    return float(np.abs(np.asarray(phiB)).sum() / a) if a > 0 else float("nan")


def compare_attributions(phi_ref, phi_new, k=5):
    gr, gn = global_importance(phi_ref), global_importance(phi_new)
    return {"global_spearman": spearman(gr, gn), "local_abs_spearman": local_rank_similarity(phi_ref, phi_new, True),
            "local_signed_spearman": local_rank_similarity(phi_ref, phi_new, False), "topk_jaccard": topk_jaccard(gr, gn, k),
            "magnitude_ratio": magnitude_ratio(phi_ref, phi_new)}


def group_share(gimp, members):
    """Share of the total global importance carried by the features flagged in `members` (bool array)."""
    g = np.asarray(gimp, float)
    t = g.sum()
    return float(g[np.asarray(members, bool)].sum() / t) if t > 0 else float("nan")


# ============================================================================
# 4. Label randomisation
# ============================================================================

def permute_fraction(y, p, rng):
    """A uniformly chosen fraction p of the labels is permuted among those rows; the class counts are
    unchanged. Returns (y_new, share of labels that actually changed)."""
    y = np.asarray(y).copy()
    n = len(y)
    k = int(round(p * n))
    if k < 2:
        return y, 0.0
    idx = rng.choice(n, k, replace=False)
    y_new = y.copy()
    y_new[idx] = y[idx][rng.permutation(k)]
    return y_new, float(np.mean(y_new != y))


# ============================================================================
# 5. Paired statistics
# ============================================================================

def t_interval(x, level=0.95):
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


def paired_t_p(d):
    from scipy import stats
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.std(d) == 0:
        return float("nan")
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def holm(pvals):
    """Holm step-down adjusted p-values (NaN entries are left NaN and not counted)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def stratified_mean(groups):
    """Mean of per-stratum means (each seed weighted equally). groups: list of 1-D arrays."""
    g = [np.asarray(x, float)[np.isfinite(x)] for x in groups]
    g = [x for x in g if len(x)]
    return float(np.mean([x.mean() for x in g])) if g else float("nan")


def stratified_bootstrap_ci(groups, n_boot=2000, level=0.95, rng=None):
    """Percentile CI of the mean of per-stratum means; flows are resampled within each stratum (seed).
    Inference over flows, conditional on the fitted models of each stratum."""
    rng = np.random.default_rng(0) if rng is None else rng
    g = [np.asarray(x, float)[np.isfinite(x)] for x in groups]
    g = [x for x in g if len(x)]
    if not g or sum(len(x) for x in g) < 2:
        return float("nan"), float("nan")
    bm = np.zeros(n_boot)
    for x in g:
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        bm += x[idx].mean(1)
    bm /= len(g)
    a = (1 - level) / 2
    return float(np.quantile(bm, a)), float(np.quantile(bm, 1 - a))


def signflip_p(groups, n_perm=10000, rng=None):
    """Two-sided paired randomisation test of a zero mean difference: the sign of every flow's difference is flipped
    at random within its stratum; statistic = mean of per-stratum means. Returns (p + 1) / (n_perm + 1) style p."""
    rng = np.random.default_rng(0) if rng is None else rng
    g = [np.asarray(x, float)[np.isfinite(x)] for x in groups]
    g = [x for x in g if len(x)]
    if not g or sum(len(x) for x in g) < 2 or all(np.all(x == 0) for x in g):
        return float("nan")
    obs = abs(np.mean([x.mean() for x in g]))
    st = np.zeros(n_perm)
    for x in g:
        sg = rng.choice([-1.0, 1.0], (n_perm, len(x)))
        st += (sg * x).mean(1)
    st = np.abs(st / len(g))
    return float((1 + np.sum(st >= obs - 1e-12)) / (n_perm + 1))


def labelfree_knn_score(C, A, k=10):
    """Label-free comparison score for the randomisation diagnostic: mean Euclidean distance of each row of A to its
    k nearest context rows, after a signed log1p transform and standardisation with the context's statistics
    (missing values -> 0 = the context mean). Larger = the flow lies further from the context."""
    from sklearn.neighbors import NearestNeighbors
    def tf(M):
        M = np.asarray(M, float)
        M = np.where(np.isfinite(M), M, np.nan)     # +-inf (e.g. CIC 'Flow Bytes/s') treated as missing, like NaN
        return np.sign(M) * np.log1p(np.abs(M))
    Ct, At = tf(C), tf(A)
    mu = np.nanmean(Ct, 0); sd = np.nanstd(Ct, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    Ct = np.nan_to_num((Ct - mu) / sd); At = np.nan_to_num((At - mu) / sd)
    nn = NearestNeighbors(n_neighbors=min(k, len(Ct))).fit(Ct)
    d, _ = nn.kneighbors(At)
    return d.mean(1)


# ============================================================================
# 6. Parquet rows
# ============================================================================

def read_rows(path, cols, rows):
    """Rows (positions) of a parquet file, read one row group at a time (memory ~ one row group).
    Returns a DataFrame indexed by position, sorted (same as nb04_lib.read_rows)."""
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
# 7. Self-tests
# ============================================================================

def self_tests(log=print, seed=0):
    """Checks every method on synthetic problems with known answers. Returns a list of
    {test, value, expected, pass}."""
    rng = np.random.default_rng(seed)
    res = []
    def add(name, value, expected, ok):
        res.append({"test": name, "value": value, "expected": expected, "pass": bool(ok)})
        if log:
            log(f"  {'PASS' if ok else 'FAIL'}  {name}: {value} (expected {expected})")

    F, B = 7, 40
    Z = rng.normal(size=(B, F))
    X = rng.normal(size=(5, F)) * 2
    w = rng.normal(size=F); w[3] = 0.0
    lin = lambda A: A @ w + 0.3
    draws = [shap_draws(F, B, 6, np.random.default_rng(i)) for i in range(len(X))]
    r = shap_permutation(lin, X, Z, draws, chunk=37)
    zbar = np.stack([Z[d[1]].mean(0) for d in draws])
    err = float(np.abs(r["phi"] - w * (X - zbar)).max())
    add("SHAP of a linear model = w * (x - mean of drawn background rows)", f"max error {err:.2e}", "< 1e-9", err < 1e-9)

    def g(A):   # non-linear with interactions, values in (0, 1)
        return 1 / (1 + np.exp(-(1.5 * A[:, 0] * A[:, 1] - A[:, 2] + 0.8 * np.maximum(A[:, 3], 0) + 0.5 * A[:, 4] ** 2 - 0.5)))
    F5, Zs = 5, rng.normal(size=(12, 5))
    x5 = rng.normal(size=5)
    ex = exact_interventional_shapley(g, x5, Zs)
    dr = [shap_draws(F5, len(Zs), 3000, np.random.default_rng(99))]
    est = shap_permutation(g, x5[None, :], Zs, dr)
    e2 = float(np.abs(est["phi"][0] - ex).max())
    add("permutation SHAP converges to exact interventional Shapley values (F=5, 3000 pairs)", f"max error {e2:.4f}",
        "< 0.01", e2 < 0.01)
    eff = float(abs(est["phi"][0].sum() - (est["fx"][0] - est["fbase"][0])))
    add("efficiency: sum of attributions = f(x) - mean f(background)", f"{eff:.2e}", "< 1e-9", eff < 1e-9)
    r_null = shap_permutation(lambda A: g(A) + 0 * A[:, 6], X, Z, draws)
    add("an unused feature gets exactly zero attribution", f"max |phi| = {np.abs(r_null['phi'][:, 5:]).max():.1e}",
        "0", np.abs(r_null["phi"][:, 5:]).max() == 0)
    r1 = shap_permutation(g, X, Z, draws, chunk=None, batch_rows=10)
    r2 = shap_permutation(g, X, Z, draws, chunk=13, batch_rows=10_000)
    add("batching and chunking do not change the estimate", f"{np.abs(r1['phi'] - r2['phi']).max():.1e}", "0",
        np.abs(r1["phi"] - r2["phi"]).max() < 1e-12)
    dsame = [shap_draws(F, B, 6, np.random.default_rng(i)) for i in range(len(X))]
    r3 = shap_permutation(g, X, Z, dsame)
    r4 = shap_permutation(g, X, Z, draws)
    add("common random numbers: same draws give identical attributions", f"{np.abs(r3['phi'] - r4['phi']).max():.1e}", "0",
        np.abs(r3["phi"] - r4["phi"]).max() == 0)

    # deletion / insertion: a model that uses only 3 of 10 features
    F10 = 10
    w10 = np.zeros(F10); w10[[2, 5, 7]] = [3.0, 2.0, 1.5]
    f10 = lambda A: 1 / (1 + np.exp(-(A @ w10)))
    Zb = rng.normal(size=(30, F10)) - 1.0
    Xa = rng.normal(size=(20, F10)) + 1.5
    dd = [shap_draws(F10, len(Zb), 8, np.random.default_rng(100 + i)) for i in range(len(Xa))]
    sh = shap_permutation(f10, Xa, Zb, dd)
    grid = removal_grid(F10, dense=10)
    orders, Zrep = [], []
    for i in range(len(Xa)):
        rr = np.random.default_rng(200 + i)
        o = shap_order(sh["phi"][i], sh["fx"][i] >= 0.5, rr)
        orders.append({"shap": o, "anti": o[::-1], "random": np.stack([rr.permutation(F10) for _ in range(3)])})
        Zrep.append(Zb[rr.integers(0, len(Zb), 4)])
    fc = faithfulness_curves(f10, Xa, Zrep, orders, grid)
    auc = {k: curve_auc(v["del"], grid, F10).mean(axis=1) for k, v in fc["curves"].items()}
    ins = {k: curve_auc(v["ins"], grid, F10).mean(axis=1) for k, v in fc["curves"].items()}
    ok = (auc["shap"] < auc["random"]).mean() > 0.9 and (auc["anti"] > auc["random"]).mean() > 0.9
    add("deletion AUC: SHAP order < random order < reversed SHAP order (model uses 3 of 10 features)",
        f"SHAP {auc['shap'].mean():.3f}, random {auc['random'].mean():.3f}, reversed {auc['anti'].mean():.3f}", "ordered", ok)
    ok2 = (ins["shap"] > ins["random"]).mean() > 0.9
    add("insertion AUC: SHAP order > random order", f"SHAP {ins['shap'].mean():.3f}, random {ins['random'].mean():.3f}",
        "SHAP higher", ok2)
    c0 = fc["curves"]["shap"]["del"][:, 0, 0]
    pred_p = np.where(fc["pred"] == 1, fc["fx"], 1 - fc["fx"])
    add("deletion curve starts at the predicted-class probability of x", f"{np.abs(c0 - pred_p).max():.1e}", "0",
        np.abs(c0 - pred_p).max() < 1e-12)
    endv = fc["curves"]["shap"]["del"][:, 0, -1]
    beg_ins = fc["curves"]["shap"]["ins"][:, 0, 0]
    add("deletion end point = insertion start point (all features from the background)", f"{np.abs(endv - beg_ins).max():.1e}",
        "0", np.abs(endv - beg_ins).max() < 1e-12)
    top = set(np.argsort(-global_importance(sh["phi"]))[:3])
    add("global importance ranks the 3 used features first", str(sorted(int(i) for i in top)), "[2, 5, 7]", top == {2, 5, 7})

    # similarity helpers
    a = rng.normal(size=12)
    add("Spearman of a vector with itself / its negative", f"{spearman(a, a):.3f} / {spearman(a, -a):.3f}", "1 / -1",
        abs(spearman(a, a) - 1) < 1e-12 and abs(spearman(a, -a) + 1) < 1e-12)
    add("top-k Jaccard of identical rankings", f"{topk_jaccard(a, a, 5):.2f}", "1", topk_jaccard(a, a, 5) == 1)
    phiA = rng.normal(size=(6, 9))
    cmp_ = compare_attributions(phiA, 2 * phiA)
    add("rank similarities ignore scale; magnitude ratio detects it", f"{cmp_['local_abs_spearman']:.3f}, ratio {cmp_['magnitude_ratio']:.2f}",
        "1.000, ratio 2.00", abs(cmp_["local_abs_spearman"] - 1) < 1e-12 and abs(cmp_["magnitude_ratio"] - 2) < 1e-12)
    add("group share of all features = 1, of none = 0", f"{group_share(np.ones(5), [1]*5)}, {group_share(np.ones(5), [0]*5)}", "1.0, 0.0",
        group_share(np.ones(5), [1] * 5) == 1 and group_share(np.ones(5), [0] * 5) == 0)

    # label permutation
    y = (rng.random(5000) < 0.3).astype(int)
    y0, c0_ = permute_fraction(y, 0.0, np.random.default_rng(1))
    y1, c1 = permute_fraction(y, 1.0, np.random.default_rng(1))
    yh, ch = permute_fraction(y, 0.5, np.random.default_rng(1))
    exp_c1 = 2 * 0.3 * 0.7
    add("label permutation keeps class counts; p = 0 changes nothing", f"counts {np.bincount(y1).tolist()} vs {np.bincount(y).tolist()}, p=0 changed {c0_}",
        "equal, 0", (np.bincount(y1) == np.bincount(y)).all() and (np.bincount(yh) == np.bincount(y)).all() and c0_ == 0)
    add("share of labels changed at p = 1 (binary, 30 % positives) ~ 2*0.3*0.7 = 0.42; at p = 0.5 ~ 0.21",
        f"{c1:.3f}, {ch:.3f}", "0.42 +- 0.03, 0.21 +- 0.03", abs(c1 - exp_c1) < 0.03 and abs(ch - exp_c1 / 2) < 0.03)

    # randomisation test end to end on a tree model (data randomisation test of Adebayo et al. 2018)
    try:
        from xgboost import XGBClassifier
        n = 3000
        Xr = rng.normal(size=(n, 8))
        yr = ((Xr[:, 0] + 0.8 * Xr[:, 1] + 0.3 * rng.normal(size=n)) > 0).astype(int)
        Xe, Ze = Xr[:40], Xr[2000:2064]
        def fit_pred(yy):
            m = XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.2, random_state=0, n_jobs=1).fit(Xr[100:], yy[100:])
            return lambda A: m.predict_proba(A)[:, 1]
        de = [shap_draws(8, len(Ze), 6, np.random.default_rng(300 + i)) for i in range(len(Xe))]
        ref = shap_permutation(fit_pred(yr), Xe, Ze, de)["phi"]
        yp, _ = permute_fraction(yr, 1.0, np.random.default_rng(5))
        rnd = shap_permutation(fit_pred(yp), Xe, Ze, de)["phi"]
        cmp_r = compare_attributions(ref, rnd, k=2)
        topr = set(np.argsort(-global_importance(ref))[:2])
        add("tree model: features 0 and 1 carry the signal and rank first", str(sorted(int(i) for i in topr)), "[0, 1]", topr == {0, 1})
        add("tree model retrained on fully permuted labels: explanations change (local |phi| Spearman < 0.5)",
            f"{cmp_r['local_abs_spearman']:.3f}", "< 0.5", cmp_r["local_abs_spearman"] < 0.5)
    except ImportError:
        add("tree randomisation test (xgboost missing)", "skipped", "xgboost installed", False)

    # flow-level paired inference (Table 2)
    r2 = np.random.default_rng(seed + 77)
    nullp = [signflip_p([r2.normal(size=30), r2.normal(size=30)], n_perm=2000, rng=np.random.default_rng(i)) for i in range(200)]
    shiftp = signflip_p([r2.normal(0.8, 1, 30), r2.normal(0.8, 1, 30)], n_perm=2000, rng=np.random.default_rng(1))
    add("sign-flip test: uniform p under no difference (share p < 0.05), small p under a shift of 0.8 SD",
        f"{np.mean(np.array(nullp) < 0.05):.3f}, {shiftp:.4f}", "0.05 +- 0.04, < 0.01",
        abs(np.mean(np.array(nullp) < 0.05) - 0.05) < 0.04 and shiftp < 0.01)
    cover = 0
    for i in range(200):
        gg = [r2.normal(0.3, 1, 40), r2.normal(0.3, 1, 40)]
        lo, hi = stratified_bootstrap_ci(gg, n_boot=1000, rng=np.random.default_rng(i))
        cover += lo <= 0.3 <= hi
    add("stratified bootstrap 95% CI covers the true mean (200 simulated data sets)", f"{cover/200:.3f}", "0.95 +- 0.04", abs(cover / 200 - 0.95) < 0.04)

    # label-free score: infinite inputs are treated as missing, so the score stays finite and unaffected
    Cc = r2.normal(size=(300, 4)); Aa = r2.normal(size=(20, 4))
    s0 = labelfree_knn_score(Cc, Aa, k=5)
    Ci = Cc.copy(); Ci[::7, 1] = np.inf; Ai = Aa.copy(); Ai[3, 2] = -np.inf
    s1 = labelfree_knn_score(Ci, Ai, k=5)
    add("label-free distance score is finite with +-inf inputs and close to the score without them",
        f"finite {bool(np.isfinite(s1).all())}, Spearman (rows without inf) {spearman(np.delete(s0, 3), np.delete(s1, 3)):.3f}", "True, > 0.9",
        bool(np.isfinite(s1).all()) and spearman(np.delete(s0, 3), np.delete(s1, 3)) > 0.9)

    # Holm
    hp = holm([0.01, 0.04, 0.03, np.nan])
    add("Holm adjustment", str(np.round(hp, 3).tolist()), "[0.03, 0.06, 0.06, nan]",
        np.allclose(hp[:3], [0.03, 0.06, 0.06]) and np.isnan(hp[3]))
    return res
