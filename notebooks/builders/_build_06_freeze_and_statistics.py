"""Builds 06_freeze_and_statistics.ipynb.
Usage: python _build_06_freeze_and_statistics.py <nb06_lib.py> <out.ipynb>"""
import json, sys
from pathlib import Path

LIB = Path(sys.argv[1]).read_text()
OUTP = Path(sys.argv[2])
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# =====================================================================================
md(r"""
# Notebook 06: Statistical tests on the saved results, and the results freeze

**Project:** Trustworthy tabular foundation models for network intrusion detection (target: *Computers & Security*).

This notebook **retrains nothing and needs no GPU**. It reads the outputs that Notebooks 01, 03, 04 and 05 saved on Drive, adds the statistical tests the evidence summary found missing, and then freezes the results folder so that no number in the paper can change afterwards.

| Part | What it adds | Evidence-summary gap |
|---|---|---|
| Table S1 | Paired bootstrap test with Holm correction for every comparison in Notebook 03 Table 4 (foundation model − best tree), replacing the uncorrected per-seed t-intervals | G1 |
| Table S2 | Bootstrap intervals and Holm-corrected tests for the duplicate inflation of Table 3b | G2 |
| Table S3 | Paired bootstrap test of the cross-network calibration difference (Notebook 04 Table 3), raw and after source-fitted temperature scaling | G3 (H2, part b) |
| Tables S4a–b | Identifier shortcut analysis from saved results: how much label information the identifiers carry on each split (Notebook 01 probe), and whether the foundation models put less attribution on them than matched trees (Notebook 05 part D, flow-level paired bootstrap). Replaces hypothesis H4b | G5 |
| Freeze | Copy of `IDS_FM_trust` to `IDS_FM_trust_FROZEN_<date>`, SHA-256 of every file, record of the software environment | freeze checklist |

**Method in one paragraph.** Every test is *paired*: in Notebook 03 all models of one seed were scored on the same class-stratified evaluation rows, so each bootstrap replicate redraws those rows (within each attack family, with the Horvitz–Thompson weights) and applies the same redraw to both models. The **two-level bootstrap** (primary) also redraws the seeds with replacement, so the interval covers both model randomness and test-sample noise. The row-only version (seeds fixed) is kept as a sensitivity analysis. p-values are two-sided bootstrap p-values, adjusted with **Holm's step-down procedure** over a stated family of tests. Each vectorised metric is first checked against the code that produced the original tables (scikit-learn, `nb03_lib`, `nb04_lib`), and every point estimate is checked against the saved value.

**Notes for the paper.**
- With B bootstrap replicates and m tests, the smallest attainable Holm-adjusted p is about 2m/(B+1); B = 10,000 keeps it below 0.025 for m = 120.
- On the temporal split there is one deterministic split, so "seed" variance is model variance only (as in Notebooks 03–05).
- The best tree is chosen per row by its mean score, as in Notebook 03 (this favours the trees), and is not re-chosen inside the bootstrap.

**How to run (Colab)**
1. *Runtime > Change runtime type*: **CPU** with **High-RAM** (Table S2 hashes the ToN-IoT and CSE-CIC-IDS2018 caches, as Table 3b did).
2. **Smoke test:** keep `SMOKE_TEST = True` and *Run all*. Three datasets, 1,000 replicates, no freeze; it ends with "No step failed".
3. **Full run:** set `SMOKE_TEST = False` and *Run all*. The statistics take about **2–3 hours** (projected from the Colab smoke run of 2 Dec 2026: Table S1 about 1.5 h, Table S2 about 40 min, Table S3 about 10 min). Each dataset-seed unit is saved as it finishes, so if Colab disconnects, *Run all* again and finished units are skipped. The freeze then copies about 2.4 GB (raw files and caches excluded; sizes are printed first).
""")

# =====================================================================================
md(r"""
## 0. Environment (pinned versions)

The same pins as Notebook 04. Nothing here needs PyTorch, TabPFN or TabICL.
""")
code(r"""
PINS = {"numpy": "2.2.6", "pandas": "2.3.3", "scikit-learn": "1.7.2", "pyarrow": "21.0.0", "scipy": "1.15.3",
        "matplotlib": "3.10.3", "python-docx": "1.2.0", "psutil": None}
import importlib.metadata as md_, subprocess, sys
def _installed(k):
    try: return md_.version(k)
    except md_.PackageNotFoundError: return None
need = [(f"{k}=={v}" if v else k) for k, v in PINS.items() if (_installed(k) != v if v else _installed(k) is None)]
if need:
    print("Installing:", need)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
    print("\n>>> Versions changed. The runtime will now restart. Afterwards, choose Run all again.")
    import os, time as _t
    _t.sleep(2)
    if "google.colab" in sys.modules:
        os.kill(os.getpid(), 9)
    else:
        raise SystemExit("Restart the kernel and run again from the top.")
else:
    print("All pinned versions present.")
""")

# =====================================================================================
md(r"""
## 1. Configuration
""")
code(r"""
import os, sys, json, time, platform, zlib, shutil, hashlib, csv, subprocess
from pathlib import Path

SMOKE_TEST = True     # True: 3 datasets, 1,000 replicates, no freeze (outputs in nb06_smoke/). False: FULL run (outputs in nb06/).
RUN_FREEZE = True     # full run only: copy IDS_FM_trust to IDS_FM_trust_FROZEN_<FREEZE_TAG> and hash every file
FREEZE_TAG = "2026-12-02"
FREEZE_EXCLUDE_TOP = {"raw", "cache", "cache_smoke"}   # DECISION: raw downloads and parquet caches are rebuilt by Notebook 01
                                                       # from the public files; their SHA-256 is still recorded (HASH_EXCLUDED)
HASH_EXCLUDED = True  # record SHA-256 of the excluded cache files (row order matters for the split files)
FORCE = False

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/IDS_FM_trust")
else:
    ROOT = Path(os.environ.get("IDS_ROOT", "./IDS_FM_trust"))
NB01, CACHE, CODE = ROOT / "nb01", ROOT / "cache", ROOT / "code"
NB03, NB04, NB05 = ROOT / "nb03_fast", ROOT / "nb04", ROOT / "nb05"
OUT = ROOT / ("nb06_smoke" if SMOKE_TEST else "nb06")
FIG, TAB = OUT / "figures", OUT / "tables"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

DATASETS = ["cic2017_original", "cic2017_corrected", "nf_unsw", "nf_ton", "nf_cse2018"]
NETFLOW = ["nf_unsw", "nf_ton", "nf_cse2018"]
TREES, TFMS = ["xgboost", "lightgbm"], ["tabpfn", "tabicl"]
T4_SETTINGS = ["dedup", "temporal_forward"]
T4_METRICS = ["macro_f1", "mcc", "pr_auc"]
PRIMARY_METRIC = "macro_f1"     # Holm family 1 = all Macro-F1 comparisons (the primary metric of Notebook 03)
B_MAIN = 10_000                 # bootstrap replicates (S1, S2, S3)
B_ID = 10_000                   # bootstrap replicates (S4b)
SELFTEST_REPS = 200
# the library versions that produced the frozen results (from the executed notebooks of 28 Nov - 2 Dec 2026)
EXPECTED_LIB_SHA = {"ids_common.py": "99c3fa23028e9877", "nb03_lib.py": "b70287691d2b8205",
                    "nb04_lib.py": "d4d46f2560b00ff8", "nb05_lib.py": "f4aa13066a5a29f6"}

if SMOKE_TEST:
    DATASETS = ["cic2017_original", "nf_unsw", "nf_ton"]
    B_MAIN = B_ID = 1_000
    SELFTEST_REPS = 100
print("ROOT =", ROOT, "| SMOKE_TEST =", SMOKE_TEST, "| writes", OUT.name, "| B =", B_MAIN)
""")

# =====================================================================================
md(r"""
## 2. Library and self-tests

The next cell writes `nb06_lib.py` to Drive `code/`. Figure style and table export come from `nb03_lib.py`; calibration metrics and temperature scaling from `nb04_lib.py`, so S3 uses exactly the code of Notebook 04. The self-tests compare every vectorised metric with scikit-learn, check the Holm adjustment on a textbook example, and check that the two-level bootstrap test keeps its false-positive rate under a true null and detects a real difference. The notebook stops if any check fails.
""")
code("%%writefile {CODE}/nb06_lib.py\n" + LIB)
code(r"""
import importlib, traceback, gc, warnings
sys.path.insert(0, str(CODE))
import ids_common as ic
import nb03_lib as L
import nb04_lib as C
import nb06_lib as M
importlib.reload(ic); importlib.reload(L); importlib.reload(C); importlib.reload(M)
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in
           ["ids_common.py", "nb03_lib.py", "nb04_lib.py", "nb05_lib.py", "nb06_lib.py"] if (CODE / f).exists()}
print("library hashes:", LIB_SHA, "| nb06_lib", M.LIB_VERSION)

WARNINGS = []
def warn(where, msg, level="error", exc=None):
    w = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "where": where, "level": level, "message": str(msg)[:2000]}
    if exc is not None:
        w["error_type"] = type(exc).__name__
        w["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
    WARNINGS.append(w)
    L.atomic_json(WARNINGS, OUT / "run_warnings.json")
    print(f"\n!!! {'WARNING' if level == 'error' else 'NOTE'} [{where}]: {str(msg)[:600]}" + (f" ({type(exc).__name__})" if exc is not None else "") + "\n")

def rng_for(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))

import pickle
REPC = OUT / f"replicates_B{B_MAIN}_{M.LIB_VERSION}"   # resume cache: one file per dataset-seed unit (S1, S2)
REPC.mkdir(parents=True, exist_ok=True)
def load_cache(p):
    if FORCE or not p.exists():
        return None
    try:
        return pickle.load(open(p, "rb"))
    except Exception:
        return None
def save_cache(p, obj):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)

CHECKS = []      # point estimates recomputed here vs the values saved by Notebooks 03-05
def check(name, err, tol):
    ok = bool(np.isfinite(err) and err <= tol)
    CHECKS.append(dict(check=name, max_abs_diff=float(err), tolerance=tol, passed=ok))
    if not ok:
        warn("check", f"{name}: max |difference| = {err:.3g} > {tol:g}")
    return ok

for f, h in EXPECTED_LIB_SHA.items():
    if LIB_SHA.get(f) != h:
        warn("library", f"{f} on Drive has hash {LIB_SHA.get(f)}, but the frozen results were produced with {h}. "
             "The results are read from files, so the tests are still valid; but do not re-run Notebooks 01-05 with this code "
             "before the freeze.", level="note")

t0 = time.time()
ST = pd.DataFrame(M.self_tests(reps=SELFTEST_REPS))
ST.to_csv(OUT / "self_tests.csv", index=False)
print(f"{int(ST.passed.sum())}/{len(ST)} self-tests passed in {time.time() - t0:.0f} s")
if not ST.passed.all():
    raise RuntimeError("A self-test failed: the statistics below would not be trustworthy. Send self_tests.csv to me.")
""")

# =====================================================================================
md(r"""
## 3. Provenance of the results

Reads the manifests of Notebooks 01, 03, 04 and 05, and the GPU recorded in every Notebook 05 job file. This is the record the methods section cites (versions, hardware, dates).
""")
code(r"""
def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

PROV = []
for nb_, p in [("01", NB01 / "manifest.json"), ("03", NB03 / "manifest.json"), ("04", NB04 / "manifest.json"), ("05", NB05 / "manifest.json")]:
    m = jload(p)
    if m is None:
        warn("provenance", f"manifest of Notebook {nb_} not found at {p}", level="note"); continue
    lib = m.get("lib_version") or m.get("lib_versions") or m.get("ids_common_sha256")
    PROV.append(dict(notebook=nb_, finished_utc=m.get("finished_utc") or m.get("run_started_utc"),
                     lib=json.dumps(lib) if isinstance(lib, (dict, list)) else lib,
                     lib_sha=json.dumps(m.get("lib_sha")) if isinstance(m.get("lib_sha"), dict) else m.get("lib_sha"),
                     gpu=m.get("gpu"), torch=m.get("torch"), python=(m.get("python") or "").split(" ")[0] or None,
                     platform=m.get("platform"), keys=", ".join(sorted(m.keys()))[:300]))
PROV = pd.DataFrame(PROV)
PROV.to_csv(OUT / "provenance_manifests.csv", index=False)
display(PROV.drop(columns=["keys"]))

jobs = []
for f in sorted((NB05 / "jobs").rglob("*.json")) if (NB05 / "jobs").exists() else []:
    j = jload(f)
    if j and j.get("part") and j.get("dataset"):   # job records only (other JSON files in jobs/ carry no part/dataset)
        jobs.append(dict(part=j.get("part"), dataset=j.get("dataset"), gpu=j.get("gpu"), lib_version=j.get("lib_version")))
GPUJOBS = pd.DataFrame(jobs)
if len(GPUJOBS):
    GPUJOBS = GPUJOBS.fillna("none").groupby(["dataset", "part", "gpu", "lib_version"]).size().rename("jobs").reset_index()
    GPUJOBS.to_csv(OUT / "provenance_nb05_gpu_per_job.csv", index=False)
    display(GPUJOBS)
else:
    warn("provenance", "no Notebook 05 job files found", level="note")
""")

# =====================================================================================
md(r"""
## 4. Table S1: paired bootstrap with Holm correction for Notebook 03 Table 4

Binary task, deduplicated and temporal splits, all features without identifiers, 5 seeds. For each foundation model and each reference (best tree on the full data; best tree on the same 10k-row context), the difference in Macro-F1, MCC and PR-AUC. Holm families: (1) the 40 Macro-F1 comparisons (primary); (2) all 120 comparisons.
""")
code(r"""
R03 = pd.read_csv(NB03 / "results_long.csv")
man03 = jload(NB03 / "manifest.json") or {}
_cs = (man03.get("config") or {}).get("CONTEXT_SIZES") or [10000]
MAIN_N = f"N{_cs[0]}"
SER = [("xgboost", "full"), ("lightgbm", "full"), ("xgboost", MAIN_N), ("lightgbm", MAIN_N), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
print("matched context:", MAIN_N)

def preds_path(nb, ds, setting, fs, task, seed, m, reg):
    return nb / "runs" / ds / setting / fs / task / f"seed{seed}" / f"{m}_{reg}.preds.parquet"

def load_eval(ds, setting, seed, ev="test", fs="no_id", task="binary", nb=None, ser=None):
    # predictions of every series on one evaluation set; checks that all series share rows, labels and weights
    nb = nb or NB03; ser = ser or SER
    E = {}
    for m, reg in ser:
        p = preds_path(nb, ds, setting, fs, task, seed, m, reg)
        if not p.exists():
            continue
        pr = pd.read_parquet(p)
        pr = pr[pr.evalset == ev]
        if not len(pr):
            continue
        E[(m, reg)] = pr.reset_index(drop=True)
    if E:
        ref = next(iter(E.values()))
        for k, v in E.items():
            if not (np.array_equal(v["row"].to_numpy(), ref["row"].to_numpy()) and np.array_equal(v["y"].to_numpy(), ref["y"].to_numpy())
                    and np.allclose(v["w"].to_numpy(), ref["w"].to_numpy())):
                raise ic.LeakageError(f"{ds}/{setting}/seed{seed}/{ev}: {k} was scored on other rows than {next(iter(E))}; a paired test is impossible")
    return E

def saved03(ds, setting, seed, m, reg, metric, ev="test", fs="no_id", task="binary", R=None):
    R = R03 if R is None else R
    s = R[(R.dataset == ds) & (R.setting == setting) & (R.featset == fs) & (R.task == task) & (R.seed == seed) &
          (R.model == m) & (R.regime == reg) & (R.evalset == ev) & (R.metric == metric)]
    return float(s.value.iloc[0]) if len(s) else np.nan

def best_tree(ds, setting, reg, metric, R=None):
    R = R03 if R is None else R
    s = R[(R.dataset == ds) & (R.setting == setting) & (R.featset == "no_id") & (R.task == "binary") & (R.evalset == "test") &
          (R.metric == metric) & (R.regime == reg) & (R.model.isin(TREES))]
    mu = s.groupby("model").value.mean()
    if not len(mu):
        return None
    return (mu.idxmin() if metric in M.LOWER_IS_BETTER else mu.idxmax())

S1_REP, S1_PT, diffs = {}, {}, []
t0 = time.time()
for st in T4_SETTINGS:
    for ds in DATASETS:
        seeds = sorted(R03[(R03.dataset == ds) & (R03.setting == st) & (R03.featset == "no_id") & (R03.task == "binary")].seed.unique())
        for seed in seeds:
            try:
                cp = REPC / f"S1_{st}_{ds}_seed{seed}.pkl"
                hit = load_cache(cp)
                if hit is None:
                    E = load_eval(ds, st, seed)
                    if len(E) < len(SER):
                        warn(f"S1 {ds}/{st}/seed{seed}", f"only {len(E)} of {len(SER)} series found", level="note")
                    ref = next(iter(E.values()))
                    y, w, fam = ref["y"].to_numpy().astype(int), ref["w"].to_numpy(), ref["family"].astype(str).to_numpy()
                    pts_u, d_u = {}, []
                    for k, pr in E.items():
                        met = L.binary_metrics(y, pr["p_1"].to_numpy(dtype="float64"), w)
                        for mt in T4_METRICS:
                            pts_u[(k, mt)] = met[mt]
                            d_u.append((mt, abs(met[mt] - saved03(ds, st, seed, *k, mt)), f"{st}/{ds}/seed{seed}/{k[0]}_{k[1]}"))
                    reps = {(k, mt): np.empty(B_MAIN) for k in E for mt in T4_METRICS}
                    for s0, W in M.iter_replicate_weights(w, fam, B_MAIN, rng_for("S1", ds, st, seed)):
                        for k, pr in E.items():
                            p1 = pr["p_1"].to_numpy(dtype="float64")
                            for mt in T4_METRICS:
                                reps[(k, mt)][s0:s0 + len(W)] = M.BINARY_METRICS[mt](W, y, p1)
                    hit = (pts_u, reps, d_u)
                    save_cache(cp, hit)
                pts_u, reps, d_u = hit
                for kk, v in pts_u.items():
                    S1_PT[(st, ds, seed) + kk] = v
                for kk, v in reps.items():
                    S1_REP[(st, ds, seed) + kk] = v
                diffs.extend(d_u)
            except ic.LeakageError:
                raise
            except Exception as e:
                warn(f"S1 {ds}/{st}/seed{seed}", e, exc=e)
        print(f"  {st:16s} {ds:18s} {len(seeds)} seeds | {time.time() - t0:.0f} s")
# Notebook 03 computed its metrics from float64 probabilities and then stored the predictions as float32. Threshold metrics
# (Macro-F1, MCC) are unaffected and must match exactly. PR-AUC changes slightly because rounding to float32 merges scores
# near 0 or 1 into ties. The smoke run on Colab (2 Dec 2026) found up to 0.10 pp. The check therefore uses 0.5 pp for PR-AUC
# (a bug detector, not a precision claim); the largest differences are listed, and Table S1 tests the recomputed PR-AUC.
DIFFS_S1 = pd.DataFrame(diffs, columns=["metric", "abs_diff", "run"])
DIFFS_S1.to_csv(OUT / "S1_point_differences.csv", index=False)
for mt in T4_METRICS:
    d_ = DIFFS_S1[DIFFS_S1.metric == mt].abs_diff
    check(f"S1: {mt} recomputed from Notebook 03's stored (float32) predictions vs results_long.csv",
          d_.max() if len(d_) else np.nan, 5e-3 if mt == "pr_auc" else 1e-9)
top = DIFFS_S1[DIFFS_S1.metric == "pr_auc"].nlargest(5, "abs_diff")
print("PR-AUC: largest differences from Notebook 03 Table 4 (float32 rounding; in pp):")
print(top.assign(pp=top.abs_diff * 100).drop(columns="abs_diff").to_string(index=False))
""")
code(r"""
def compare(rep_store, pt_store, key_prefix, seeds, a, b, mt, rng_key):
    # a, b: (model, regime) series; returns dict of point Δ (mean over seeds), t-interval, bootstrap CIs and p-values
    per_seed, pts = [], []
    for s in seeds:
        ka, kb = key_prefix + (s, a, mt), key_prefix + (s, b, mt)
        if ka in pt_store and kb in pt_store:
            pts.append(pt_store[ka] - pt_store[kb])
            per_seed.append(rep_store[key_prefix + (s,) + (a, mt)] - rep_store[key_prefix + (s,) + (b, mt)])
    if not pts:
        return None
    two = M.two_level(per_seed, rng_for("two", *key_prefix, a, b, mt, rng_key))
    one = M.rows_only(per_seed)
    m_, h, n = L.t_interval(np.array(pts))
    lo, hi = M.boot_ci(two); lo1, hi1 = M.boot_ci(one)
    return dict(delta=float(np.mean(pts)), t_lo=m_ - h, t_hi=m_ + h, n_seeds=n, boot_lo=lo, boot_hi=hi, p=M.boot_p(two),
                rows_lo=lo1, rows_hi=hi1, p_rows=M.boot_p(one), wins=int(np.sum(np.array(pts) < 0 if mt in M.LOWER_IS_BETTER else np.array(pts) > 0)))

S1 = []
for st in T4_SETTINGS:
    for ds in DATASETS:
        seeds = sorted({k[2] for k in S1_PT if k[0] == st and k[1] == ds})
        for tfm in TFMS:
            for treg in ["full", MAIN_N]:
                for mt in T4_METRICS:
                    bt = best_tree(ds, st, treg, mt)
                    if bt is None:
                        continue
                    r = compare(S1_REP, S1_PT, (st, ds), seeds, (tfm, MAIN_N), (bt, treg), mt, "S1")
                    if r:
                        S1.append(dict(setting=st, dataset=ds, tfm=tfm, reference=treg, metric=mt, best_tree=bt, **r))
S1 = pd.DataFrame(S1)
S1["p_holm_primary"] = np.nan
prim = S1.metric == PRIMARY_METRIC
S1.loc[prim, "p_holm_primary"] = M.holm(S1.loc[prim, "p"].to_numpy())
S1["p_holm_all"] = M.holm(S1.p.to_numpy())
S1.to_csv(OUT / "tableS1_long.csv", index=False)
print(f"{len(S1)} comparisons | Holm families: {int(prim.sum())} ({PRIMARY_METRIC}) and {len(S1)} (all); "
      f"smallest attainable adjusted p: {M.min_attainable_holm(B_MAIN, int(prim.sum())):.4f} and {M.min_attainable_holm(B_MAIN, len(S1)):.4f}")
""")

# =====================================================================================
md(r"""
## 5. Table S2: intervals for the duplicate inflation of Table 3b

Recomputes Table 3b's row subsets exactly as its cell did (exact hash of each no-identifier feature vector; "clean" = vector carries one binary label in the whole dataset; "unseen" = clean and absent from that seed's training part), checks the point values against `duplicate_inflation_within_random.csv`, and bootstraps them. Inflation = Macro-F1(clean) − Macro-F1(clean ∩ unseen). Label-noise penalty = Macro-F1(all) − Macro-F1(clean). Random split, 3 seeds. Holm family: the inflation tests.
""")
code(r"""
SPECS = {}
for ds in DATASETS:
    sj = CACHE / f"{ds}.spec.json"
    if sj.exists():
        SPECS[ds] = ic.DatasetSpec(**json.load(open(sj)))

def f1_subset(W, y, p1, mask):
    # Macro-F1 on a row subset, labels = classes present in the subset; NaN unless both classes are present (as Table 3b)
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        return np.full(len(W), np.nan)
    return M.macro_f1_binary(W[:, mask], y[mask], p1[mask], labels=np.unique(y[mask]))

T3B_SAVED = pd.read_csv(NB03 / "duplicate_inflation_within_random.csv") if (NB03 / "duplicate_inflation_within_random.csv").exists() else None
if T3B_SAVED is None:
    warn("S2", "duplicate_inflation_within_random.csv (Table 3b cell) not found in nb03_fast/: point check skipped", level="note")
S2_REP, S2_PT, diffs2 = {}, {}, []
t0 = time.time()
for ds in DATASETS:
    run_dirs = sorted((NB03 / "runs" / ds / "random" / "no_id" / "binary").glob("seed*"))
    if not run_dirs or ds not in SPECS:
        continue
    try:
        if all((REPC / f"S2_{ds}_{sd.name}.pkl").exists() for sd in run_dirs) and not FORCE:
            h = conflict_h = None   # every seed of this dataset is cached: no need to re-hash the cache
        else:
            cols = list(SPECS[ds].features_noid)
            df_ = pd.read_parquet(CACHE / f"{ds}.parquet", columns=cols + ["__y_bin"])
            h = pd.util.hash_pandas_object(df_[cols], index=False).to_numpy()
            yb = df_["__y_bin"].to_numpy().astype(np.int8)
            del df_; gc.collect()
            hy = pd.DataFrame({"h": h, "y": yb}).groupby("h")["y"].nunique()
            conflict_h = hy.index[hy.to_numpy() > 1].to_numpy()
            del hy, yb; gc.collect()
        for sd in run_dirs:
            seed = int(sd.name.replace("seed", ""))
            cp = REPC / f"S2_{ds}_seed{seed}.pkl"
            hit = load_cache(cp)
            if hit is not None:
                pts_u, reps_u, d_u = hit
                S2_PT.update({(ds, seed) + kk: v for kk, v in pts_u.items()})
                S2_REP.update({(ds, seed) + kk: v for kk, v in reps_u.items()})
                diffs2.extend(d_u)
                continue
            n_pt0, n_d0 = len(S2_PT), len(diffs2)
            sp = ic.load_split(NB01 / "splits" / ds / "random" / f"seed{seed}.parquet")
            train_h = np.unique(h[sp["row"].to_numpy()[sp["part"].to_numpy() == ic.TRAIN]])
            E = load_eval(ds, "random", seed)
            ref = next(iter(E.values()))
            rows = ref["row"].to_numpy(); y = ref["y"].to_numpy().astype(int); w = ref["w"].to_numpy(); fam = ref["family"].astype(str).to_numpy()
            seen = np.isin(h[rows], train_h); clean = ~np.isin(h[rows], conflict_h)
            masks = {"all": np.ones(len(rows), bool), "clean": clean, "unseen": clean & ~seen}
            for k, pr in E.items():
                p1 = pr["p_1"].to_numpy(dtype="float64")
                for nm, m_ in masks.items():
                    pt = f1_subset(w[None, :], y, p1, m_)[0]
                    S2_PT[(ds, seed, k, nm)] = pt
                    if T3B_SAVED is not None:
                        s = T3B_SAVED[(T3B_SAVED.dataset == ds) & (T3B_SAVED.seed == seed) & (T3B_SAVED.model == k[0]) & (T3B_SAVED.regime == k[1])]
                        if len(s) and f"{nm}:macro_f1" in s.columns and np.isfinite(s[f"{nm}:macro_f1"].iloc[0]):
                            diffs2.append(abs(pt - s[f"{nm}:macro_f1"].iloc[0]))
            reps = {(k, nm): np.empty(B_MAIN) for k in E for nm in masks}
            for s0, W in M.iter_replicate_weights(w, fam, B_MAIN, rng_for("S2", ds, seed)):
                for k, pr in E.items():
                    p1 = pr["p_1"].to_numpy(dtype="float64")
                    for nm, m_ in masks.items():
                        reps[(k, nm)][s0:s0 + len(W)] = f1_subset(W, y, p1, m_)
            for kk, v in reps.items():
                S2_REP[(ds, seed) + kk] = v
            save_cache(cp, ({kk[2:]: v for kk, v in S2_PT.items() if kk[:2] == (ds, seed)}, reps, diffs2[n_d0:]))
        del h, conflict_h; gc.collect()
        print(f"  {ds}: {len(run_dirs)} seeds | {time.time() - t0:.0f} s")
    except ic.LeakageError:
        raise
    except Exception as e:
        warn(f"S2 {ds}", e, exc=e)
if diffs2:
    check("S2: Table 3b subset scores recomputed vs duplicate_inflation_within_random.csv", np.nanmax(diffs2), 1e-9)

S2 = []
for ds in DATASETS:
    seeds = sorted({k[1] for k in S2_PT if k[0] == ds})
    for k in SER:
        if not all((ds, s, k, "all") in S2_PT for s in seeds) or not seeds:
            continue
        out = dict(dataset=ds, model=k[0], regime=k[1], n_seeds=len(seeds))
        for name, a, b in [("inflation", "clean", "unseen"), ("noise_penalty", "all", "clean")]:
            pts = [S2_PT[(ds, s, k, a)] - S2_PT[(ds, s, k, b)] for s in seeds]
            per = [S2_REP[(ds, s, k, a)] - S2_REP[(ds, s, k, b)] for s in seeds]
            two = M.two_level(per, rng_for("S2two", ds, *k, name))
            lo, hi = M.boot_ci(two)
            out.update({name: float(np.nanmean(pts)), f"{name}_sd": float(np.nanstd(pts, ddof=1)) if len(pts) > 1 else np.nan,
                        f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_p": M.boot_p(two)})
        S2.append(out)
S2 = pd.DataFrame(S2)
if len(S2):
    S2["inflation_p_holm"] = M.holm(S2.inflation_p.to_numpy())
    S2["noise_penalty_p_holm"] = M.holm(S2.noise_penalty_p.to_numpy())
S2.to_csv(OUT / "tableS2_long.csv", index=False)
print(f"{len(S2)} rows")
""")

# =====================================================================================
md(r"""
## 6. Table S3: cross-network calibration, paired test (Notebook 04 Table 3)

Each NetFlow model trained on the deduplicated split of its source network is applied to the other two networks. Top-label ECE (15 equal-width bins, `nb04_lib.ece_top`) is computed raw and after temperature scaling fitted on the **source** calibration sample (`nb04_lib.Temperature`), exactly as in Notebook 04; the point values are checked against Notebook 04's `results_long.csv`. The temperature is fitted once on the calibration sample and kept fixed inside the bootstrap, which redraws the target rows (within each target family). Δ = foundation model − the tree with the lower mean ECE (negative = foundation model better calibrated). Holm family: all rows of the table.
""")
code(r"""
R04 = pd.read_csv(NB04 / "results_long.csv") if (NB04 / "results_long.csv").exists() else None
if R04 is None:
    warn("S3", "Notebook 04 results_long.csv not found: point check skipped", level="note")
S3_REP, S3_PT, diffs3 = {}, {}, []
NF = [d for d in DATASETS if d in NETFLOW]
t0 = time.time()
for src in NF:
    seeds = sorted(R03[(R03.dataset == src) & (R03.setting == "dedup") & (R03.featset == "no_id") & (R03.task == "binary")].seed.unique())
    for seed in seeds:
        try:
            Ecal = load_eval(src, "dedup", seed, ev="cal")
            for tgt in [t for t in NF if t != src]:
                Et = load_eval(src, "dedup", seed, ev=f"cross:{tgt}")
                if not Et:
                    continue
                ref = next(iter(Et.values()))
                y, w, fam = ref["y"].to_numpy().astype(int), ref["w"].to_numpy(), ref["family"].astype(str).to_numpy()
                Ps = {}
                for k, pr in Et.items():
                    P = pr[["p_0", "p_1"]].to_numpy(dtype="float64"); P = P / P.sum(1, keepdims=True)
                    cal = Ecal[k]
                    Pc = cal[["p_0", "p_1"]].to_numpy(dtype="float64"); Pc = Pc / Pc.sum(1, keepdims=True)
                    T = C.Temperature().fit(Pc, cal["y"].to_numpy().astype(int), cal["w"].to_numpy(dtype="float64"))
                    Ps[(k, "none")], Ps[(k, "temperature")] = P, T.transform(P)
                for (k, meth), P in Ps.items():
                    pt = C.ece_top(y, P, w)
                    S3_PT[(src, tgt, seed, k, meth)] = pt
                    if R04 is not None:
                        s = R04[(R04.dataset == src) & (R04.setting == "dedup") & (R04.task == "binary") & (R04.seed == seed) &
                                (R04.model == k[0]) & (R04.regime == k[1]) & (R04.scenario == f"cross:{tgt}") &
                                (R04.block == "calib") & (R04.method == meth) & (R04.metric == "ece")]
                        if len(s):
                            diffs3.append(abs(pt - s.value.iloc[0]))
                reps = {kk: np.empty(B_MAIN) for kk in Ps}
                for s0, W in M.iter_replicate_weights(w, fam, B_MAIN, rng_for("S3", src, tgt, seed)):
                    for kk, P in Ps.items():
                        reps[kk][s0:s0 + len(W)] = M.ece_top_linear(W, y, P)
                for (k, meth), v in reps.items():
                    S3_REP[(src, tgt, seed, k, meth)] = v
        except ic.LeakageError:
            raise
        except Exception as e:
            warn(f"S3 {src}/seed{seed}", e, exc=e)
    print(f"  {src}: {len(seeds)} seeds | {time.time() - t0:.0f} s")
if diffs3:
    check("S3: cross-network ECE (raw and temperature) recomputed vs Notebook 04 results_long.csv", np.nanmax(diffs3), 1e-9)

S3 = []
for src in NF:
    for tgt in [t for t in NF if t != src]:
        seeds = sorted({k[2] for k in S3_PT if k[0] == src and k[1] == tgt})
        if not seeds:
            continue
        for meth in ["none", "temperature"]:
            for treg in ["full", MAIN_N]:
                mu = {t: np.mean([S3_PT[(src, tgt, s, (t, treg), meth)] for s in seeds if (src, tgt, s, (t, treg), meth) in S3_PT] or [np.nan]) for t in TREES}
                bt = min(mu, key=lambda t: mu[t] if np.isfinite(mu[t]) else np.inf)
                for tfm in TFMS:
                    pts, per = [], []
                    for s in seeds:
                        ka, kb = (src, tgt, s, (tfm, MAIN_N), meth), (src, tgt, s, (bt, treg), meth)
                        if ka in S3_PT and kb in S3_PT:
                            pts.append(S3_PT[ka] - S3_PT[kb]); per.append(S3_REP[ka] - S3_REP[kb])
                    if not pts:
                        continue
                    two = M.two_level(per, rng_for("S3two", src, tgt, meth, treg, tfm))
                    lo, hi = M.boot_ci(two)
                    S3.append(dict(source=src, target=tgt, recalibration=meth, tfm=tfm, reference=treg, best_tree=bt,
                                   ece_tfm=float(np.mean([S3_PT[(src, tgt, s, (tfm, MAIN_N), meth)] for s in seeds])),
                                   ece_tree=float(mu[bt]), delta=float(np.mean(pts)), boot_lo=lo, boot_hi=hi, p=M.boot_p(two), n_seeds=len(pts)))
S3 = pd.DataFrame(S3)
if len(S3):
    S3["p_holm"] = M.holm(S3.p.to_numpy())
S3.to_csv(OUT / "tableS3_long.csv", index=False)
print(f"{len(S3)} comparisons")
""")

# =====================================================================================
md(r"""
## 7. Tables S4a–b: identifier shortcuts from saved results (replaces H4b)

**S4a** (Notebook 01's identifier probe): balanced accuracy of a classifier that sees **only** the identifiers (IPs, ports, timestamps, flow-ID artefacts), on each split. It measures how much label information the identifiers carry, that is, how available the shortcut is, split by split.

**S4b** (Notebook 05 part D): matched-context models refitted with the identifiers added. The share of mean |SHAP| carried by the identifiers is recomputed from the saved attributions (checked against the job files), and the foundation model is compared with the matched tree that has the **lower** identifier share (the comparison least favourable to the claim "foundation models rely less on identifiers"). The same explained flows are resampled for both models (paired), and the two seeds are redrawn (two-level). Holm family: all rows of S4b. The change in Macro-F1 when identifiers are added is shown for context (per-seed values from part D).
""")
code(r"""
S4A = pd.DataFrame()
idp_p = NB01 / "identifier_probe.csv"
if idp_p.exists():
    idp = pd.read_csv(idp_p)
    allid = idp[idp.features.astype(str).str.contains(r"\+", regex=True)]
    S4A = allid.pivot_table(index=["dataset", "target"], columns="split", values="balanced_accuracy", aggfunc="first").reset_index()
    S4A = S4A[S4A.dataset.isin(DATASETS)]
    S4A.to_csv(OUT / "tableS4a_long.csv", index=False)
    display(S4A)
else:
    warn("S4a", f"{idp_p} not found", level="note")

S4B, diffs4 = [], []
DJ = NB05 / "jobs" / "D"
for ds in DATASETS:
    if not (DJ / ds).exists():
        continue
    id_feats = set(SPECS[ds].id_features) if ds in SPECS else None
    seeds = sorted(int(p.name.replace("seed", "")) for p in (DJ / ds / "dedup").glob("seed*"))
    SH, PT, DF1 = {}, {}, {}
    for seed in seeds:
        try:
            jobs_ = {}
            for m in TREES + TFMS:
                jf = DJ / ds / "dedup" / f"seed{seed}" / f"{m}_{MAIN_N}.json"
                nf = jf.with_suffix(".npz")
                if jf.exists() and nf.exists():
                    jobs_[m] = (jload(jf), np.load(nf))
            if len(jobs_) < 2:
                continue
            rows0 = next(iter(jobs_.values()))[1]["rows"]
            n = len(rows0)
            counts = rng_for("S4b", ds, seed).multinomial(n, np.full(n, 1.0 / n), size=B_ID).astype(float)
            for m, (j, z) in jobs_.items():
                if not np.array_equal(z["rows"], rows0):
                    raise ic.LeakageError(f"S4b {ds}/seed{seed}: {m} explained other flows than the other models")
                feats = j["features"]
                mem = np.array([(c in id_feats) if id_feats else str(c).startswith("id_") for c in feats])
                A = np.abs(z["phi"].astype("float64"))
                PT[(seed, m)] = M.share_point(A, mem)
                diffs4.append(abs(PT[(seed, m)] - j["summary"]["id_share"]))
                SH[(seed, m)] = (counts @ A[:, mem].sum(1)) / (counts @ A.sum(1))
                DF1[(seed, m)] = j["summary"].get("delta_macro_f1", np.nan)
        except ic.LeakageError:
            raise
        except Exception as e:
            warn(f"S4b {ds}/seed{seed}", e, exc=e)
    for tfm in TFMS:
        tr_mu = {t: np.mean([PT[(s, t)] for s in seeds if (s, t) in PT] or [np.nan]) for t in TREES}
        tr_ok = {t: v for t, v in tr_mu.items() if np.isfinite(v)}
        if not tr_ok or not any((s, tfm) in PT for s in seeds):
            continue
        bt = min(tr_ok, key=tr_ok.get)
        ss = [s for s in seeds if (s, tfm) in PT and (s, bt) in PT]
        per = [SH[(s, tfm)] - SH[(s, bt)] for s in ss]
        two = M.two_level(per, rng_for("S4btwo", ds, tfm))
        lo, hi = M.boot_ci(two)
        S4B.append(dict(dataset=ds, tfm=tfm, tree=bt, share_tfm=float(np.mean([PT[(s, tfm)] for s in ss])),
                        share_tree=float(np.mean([PT[(s, bt)] for s in ss])), delta=float(np.mean([PT[(s, tfm)] - PT[(s, bt)] for s in ss])),
                        boot_lo=lo, boot_hi=hi, p=M.boot_p(two), n_seeds=len(ss),
                        d_f1_tfm=float(np.mean([DF1[(s, tfm)] for s in ss])), d_f1_tree=float(np.mean([DF1[(s, bt)] for s in ss]))))
S4B = pd.DataFrame(S4B)
if len(S4B):
    S4B["p_holm"] = M.holm(S4B.p.to_numpy())
S4B.to_csv(OUT / "tableS4b_long.csv", index=False)
if diffs4:
    check("S4b: identifier share recomputed from saved attributions vs Notebook 05 job files", np.nanmax(diffs4), 1e-5)
print(f"S4b: {len(S4B)} comparisons")
""")

# =====================================================================================
md(r"""
## 8. Tables (CSV, LaTeX, Word) and Figure S1
""")
code(r"""
DOC_T = L.new_docx("Notebook 06 tables" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""), landscape=True)
TABS = []
def emit(df, stem, caption, note=None, group_col="Dataset"):
    if df is None or not len(df):
        print(f"{stem}: no data"); return
    if SMOKE_TEST:
        caption = "[SMOKE TEST, not results] " + caption
    L.export_table(df, TAB / stem, caption, note=note, group_col=group_col if group_col in df.columns else None, docs=[DOC_T], landscape=True)
    TABS.append(stem)
    L.show_table(df, caption, None, note)

DSN = lambda d: L.DATASET_SHORT.get(d, d)
def pp(x, d=2):
    return f"{x*100:+.{d}f}" if np.isfinite(x) else "–"
def ci(lo, hi, d=2):
    return f"[{lo*100:+.{d}f}, {hi*100:+.{d}f}]" if np.isfinite(lo) and np.isfinite(hi) else "–"
def pv(p):
    return "–" if not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")
def mark(p):
    return "†" if np.isfinite(p) and p < 0.05 else ""
REFN = {"full": "full data", MAIN_N: f"{L._fmt_n(int(MAIN_N[1:]))} rows"}

if len(S1):
    t1 = pd.DataFrame({"Dataset": S1.dataset.map(DSN), "Setting": S1.setting.map(L.SETTING_NAMES), "Foundation model": S1.tfm.map(L.MODEL_NAMES),
                       "Reference": "best tree (" + S1.reference.map(REFN) + ")", "Metric": S1.metric.map(L.METRIC_NAMES),
                       "Best tree": S1.best_tree.map(L.MODEL_NAMES), "Δ (pp)": S1.delta.map(pp),
                       "t-interval, Table 4 (pp)": [ci(a, b) for a, b in zip(S1.t_lo, S1.t_hi)],
                       "Bootstrap 95% CI (pp)": [ci(a, b) for a, b in zip(S1.boot_lo, S1.boot_hi)],
                       "p": S1.p.map(pv), "p Holm, Macro-F1 family": S1.p_holm_primary.map(pv), "p Holm, all": S1.p_holm_all.map(pv)})
    t1["Δ (pp)"] = t1["Δ (pp)"] + S1.p_holm_all.map(mark).to_numpy()
    emit(t1, "tableS1_paired_bootstrap_holm",
         "Table S1. Paired differences between each foundation model and the best tree ensemble (binary task), with two-level bootstrap intervals and Holm-adjusted p-values.",
         f"Δ = foundation model − best tree (mean over seeds of the per-seed difference). Bootstrap: {B_MAIN:,} replicates redrawing seeds and, within each "
         "seed, the evaluation rows within each attack family (Horvitz–Thompson weights, same redraw for both models). Holm families: the "
         f"{int((S1.metric == PRIMARY_METRIC).sum())} Macro-F1 comparisons, and all {len(S1)} comparisons. † = Holm-adjusted p < 0.05 over all comparisons. "
         "The best tree is chosen by its mean score, which favours the trees. Temporal split: one split, so seeds vary the models only. "
         "PR-AUC is recomputed from the stored (float32) predictions and can differ from Table 4 in the fourth decimal.")

if len(S2):
    t2 = pd.DataFrame({"Dataset": S2.dataset.map(DSN), "Model": [L.model_label(m, r) for m, r in zip(S2.model, S2.regime)],
                       "Inflation, Macro-F1 (pp)": S2.inflation.map(pp) + S2.inflation_p_holm.map(mark).to_numpy(),
                       "95% CI (pp)": [ci(a, b) for a, b in zip(S2.inflation_lo, S2.inflation_hi)],
                       "p Holm": S2.inflation_p_holm.map(pv),
                       "Label-noise penalty (pp)": S2.noise_penalty.map(pp) + S2.noise_penalty_p_holm.map(mark).to_numpy(),
                       "95% CI (pp) ": [ci(a, b) for a, b in zip(S2.noise_penalty_lo, S2.noise_penalty_hi)],
                       "Seeds": S2.n_seeds})
    emit(t2, "tableS2_duplicate_inflation_intervals",
         "Table S2. Duplicate inflation and label-noise penalty within the random split (Table 3b), with two-level bootstrap intervals.",
         f"Inflation = Macro-F1 on rows whose feature vector carries one label minus Macro-F1 on those of them without an exact copy in training. "
         f"Penalty = Macro-F1 on all rows minus on rows whose vector carries one label. {B_MAIN:,} replicates; † = Holm-adjusted p < 0.05 "
         "(separate families for inflation and penalty). Random split, 3 seeds.")

if len(S3):
    t3 = pd.DataFrame({"Dataset": (S3.source.map(DSN) + " → " + S3.target.map(DSN)),
                       "Recalibration": S3.recalibration.map({"none": "none", "temperature": "temperature (source)"}),
                       "Foundation model": S3.tfm.map(L.MODEL_NAMES), "Reference": "best tree (" + S3.reference.map(REFN) + ")",
                       "Best tree": S3.best_tree.map(L.MODEL_NAMES), "ECE FM (%)": S3.ece_tfm.map(lambda x: f"{x*100:.2f}"),
                       "ECE tree (%)": S3.ece_tree.map(lambda x: f"{x*100:.2f}"),
                       "Δ ECE (pp)": S3.delta.map(pp) + S3.p_holm.map(mark).to_numpy(),
                       "95% CI (pp)": [ci(a, b) for a, b in zip(S3.boot_lo, S3.boot_hi)], "p Holm": S3.p_holm.map(pv)})
    emit(t3, "tableS3_cross_network_calibration_test",
         "Table S3. Cross-network calibration: top-label ECE of each foundation model minus the better-calibrated tree, raw and after temperature scaling fitted on the source network.",
         f"Negative Δ = the foundation model is better calibrated on the target network. {B_MAIN:,} two-level replicates (seeds, and target rows within "
         f"each target family); the temperature is fitted on the source calibration sample and kept fixed. † = Holm-adjusted p < 0.05 over all {len(S3)} rows.")

if len(S4A):
    a = S4A.copy()
    a.insert(0, "Dataset", a.pop("dataset").map(DSN))
    a["target"] = a["target"].map({"__y_bin": "attack vs benign", "__y_family": "attack family"}).fillna(a["target"])
    SPLITN = {**L.SETTING_NAMES, "temporal_forward": "Temporal", "temporal_within_class": "Temporal within class"}
    a = a.rename(columns={"target": "Target", **{c: f"{SPLITN.get(c, c)} (bal. acc.)" for c in a.columns if c not in ("Dataset", "target", "Target")}})
    for c in a.columns[2:]:
        a[c] = a[c].map(lambda x: f"{x:.3f}" if np.isfinite(x) else "–")
    emit(a, "tableS4a_identifier_probe",
         "Table S4a. Label information carried by the identifiers alone (Notebook 01 probe): balanced accuracy of a classifier that sees only the identifier features.",
         "Identifiers = IP addresses, ports, timestamps and flow-ID artefacts. Balanced accuracy without information = 0.5 for attack vs benign "
         "and 1/K for K attack families. – = this split was not probed for this target in Notebook 01. Split names as in Notebook 01.")

if len(S4B):
    t4 = pd.DataFrame({"Dataset": S4B.dataset.map(DSN), "Foundation model": S4B.tfm.map(L.MODEL_NAMES),
                       "Matched tree (lower share)": S4B.tree.map(L.MODEL_NAMES),
                       "Identifier share FM (%)": S4B.share_tfm.map(lambda x: f"{x*100:.1f}"),
                       "Identifier share tree (%)": S4B.share_tree.map(lambda x: f"{x*100:.1f}"),
                       "Δ (pp)": S4B.delta.map(lambda x: f"{x*100:+.1f}") + S4B.p_holm.map(mark).to_numpy(),
                       "95% CI (pp)": [ci(a_, b_, 1) for a_, b_ in zip(S4B.boot_lo, S4B.boot_hi)], "p Holm": S4B.p_holm.map(pv),
                       "ΔMacro-F1 with identifiers, FM / tree (pp)": [f"{a_*100:+.2f} / {b_*100:+.2f}" for a_, b_ in zip(S4B.d_f1_tfm, S4B.d_f1_tree)],
                       "Seeds": S4B.n_seeds})
    emit(t4, "tableS4b_identifier_share_test",
         "Table S4b. Share of mean |SHAP| carried by the identifiers when they are added as features (Notebook 05 part D, deduplicated split), foundation model vs matched-context tree.",
         f"The tree is the matched-context tree with the lower identifier share. {B_ID:,} two-level replicates (seeds, and explained flows resampled "
         "identically for both models). † = Holm-adjusted p < 0.05 over all rows. ΔMacro-F1 = with minus without identifiers (Notebook 05 Table 5).")
DOC_T.save(TAB / "nb06_all_tables.docx")
""")
code(r"""
QC = []
L.set_pub_style()
import matplotlib.pyplot as plt
def fig_s1():
    d = S1[S1.metric == PRIMARY_METRIC].copy()
    if not len(d):
        print("no data"); return
    panels = [(st, ref) for st in T4_SETTINGS for ref in ["full", MAIN_N] if ((d.setting == st) & (d.reference == ref)).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(L.WIDTH_2COL, 0.32 * len(DATASETS) * 2 + 1.0), sharey=True, squeeze=False)
    labels = [DSN(ds) for ds in DATASETS]
    for ax, (st, ref) in zip(axes[0], panels):
        for j, tfm in enumerate(TFMS):
            s = d[(d.setting == st) & (d.reference == ref) & (d.tfm == tfm)].set_index("dataset").reindex(DATASETS)
            ypos = np.arange(len(DATASETS)) + (j - 0.5) * 0.3
            x = s.delta.to_numpy() * 100
            err = np.vstack([x - s.boot_lo.to_numpy() * 100, s.boot_hi.to_numpy() * 100 - x])
            sig = (s.p_holm_primary < 0.05).to_numpy()
            c = L.MODEL_COLORS[tfm]
            ax.errorbar(x, ypos, xerr=err, fmt="none", ecolor=c, elinewidth=1.4, capsize=2.5)
            ax.scatter(x[sig], ypos[sig], color=c, s=30, zorder=3, label=f"{L.MODEL_NAMES[tfm]} (Holm p < 0.05)")
            ax.scatter(x[~sig], ypos[~sig], facecolor="white", edgecolor=c, s=30, zorder=3, label=f"{L.MODEL_NAMES[tfm]} (n.s.)")
        ax.axvline(0, color="black", lw=1.0)
        ax.set_yticks(np.arange(len(DATASETS))); ax.set_yticklabels(labels)
        ax.set_title(f"{L.SETTING_NAMES[st]}\nvs " + ("full-data tree" if ref == "full" else f"tree on same {REFN[ref]}"))
        ax.set_xlabel("Δ Macro-F1 (pp)")
    axes[0][0].invert_yaxis()   # once: the y axis is shared, so inverting every panel would cancel out
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    L.save_fig(fig, FIG / "figS1_paired_bootstrap_macro_f1", qc_log=QC)
try:
    fig_s1()
except Exception as e:
    warn("figure S1", e, exc=e)
pd.DataFrame(QC).to_csv(FIG / "figure_qc.csv", index=False)
print("figure QC:", "pass" if QC and all(q["qc_pass"] for q in QC) else QC)
""")

# =====================================================================================
md(r"""
## 9. Checks and manifest

Every recomputed point estimate must equal the saved value: tolerance 1e-9 where the saved value was computed from the stored predictions (Table 3b, Notebook 04), 1e-9 for Notebook 03's Macro-F1 and MCC and 1e-3 for its PR-AUC (computed before the predictions were stored as float32, which creates ties) and 1e-5 for attributions stored in float32. A failed check means the tests above are not about the published numbers, and the notebook ends with an error.
""")
code(r"""
CK = pd.DataFrame(CHECKS)
CK.to_csv(OUT / "point_estimate_checks.csv", index=False)
display(CK)
manifest = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "platform": platform.platform(),
            "smoke": SMOKE_TEST, "lib_version": M.LIB_VERSION, "lib_sha": LIB_SHA, "B_MAIN": B_MAIN, "B_ID": B_ID, "datasets": DATASETS,
            "matched_context": MAIN_N, "checks_passed": bool(len(CK) and CK.passed.all()), "tables": TABS,
            "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()}
L.atomic_json(manifest, OUT / "manifest.json")
print("manifest ->", OUT / "manifest.json")
""")

# =====================================================================================
md(r"""
## 10. Freeze

Full run only (`SMOKE_TEST = False`, `RUN_FREEZE = True`). Copies `IDS_FM_trust` to `IDS_FM_trust_FROZEN_<FREEZE_TAG>` next to it, without the top-level folders in `FREEZE_EXCLUDE_TOP`, and writes inside the copy:
- `FREEZE_MANIFEST.csv`: path, size and SHA-256 of every copied file;
- `EXCLUDED_SHA256.csv`: SHA-256 of the excluded cache files (not copied);
- `ENV_AT_FREEZE.json` and `pip_freeze_at_freeze.txt`: this runtime's software (the environments of the original runs are in each notebook's `manifest.json`, which the copy contains);
- `CHECKPOINT_SHA256.json`: hashes of the TabPFN and TabICL checkpoint files if this runtime has them cached (a CPU runtime normally does not; the version strings are in Notebook 03's manifest).

It never overwrites an existing frozen copy, and it does not run if any step above failed. **After the freeze, do not edit anything inside the frozen folder.** New runs (for example Notebook 07) write to their own folders under `IDS_FM_trust`, never into the copy.
""")
code(r"""
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def tree_size(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size

DST = ROOT.parent / f"{ROOT.name}_FROZEN_{FREEZE_TAG}"
print("Top-level folders of", ROOT)
for d in sorted(ROOT.iterdir()):
    print(f"  {d.name:30s} {tree_size(d) / 1e9:8.2f} GB", "(excluded)" if d.name in FREEZE_EXCLUDE_TOP else "")
ERRS_BEFORE_FREEZE = [w for w in WARNINGS if w["level"] == "error"]
if ERRS_BEFORE_FREEZE and not SMOKE_TEST and RUN_FREEZE:
    print(f"\nNOT FROZEN: {len(ERRS_BEFORE_FREEZE)} step(s) above failed. Fix them first (send run_warnings.json); "
          "the freeze runs only after a clean run.")
elif SMOKE_TEST or not RUN_FREEZE:
    print("\nSmoke test (or RUN_FREEZE = False): nothing copied. In the full run the copy goes to", DST)
elif DST.exists():
    warn("freeze", f"{DST} already exists; it was not touched (a frozen copy is never overwritten)", level="note")
else:
    t0 = time.time()
    shutil.copytree(ROOT, DST, ignore=lambda d, names: [n for n in names if Path(d) == ROOT and n in FREEZE_EXCLUDE_TOP])
    print(f"copied in {(time.time() - t0) / 60:.1f} min -> {DST}")
    rows_ = []
    for p in sorted(DST.rglob("*")):
        if p.is_file():
            rows_.append({"path": str(p.relative_to(DST)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    pd.DataFrame(rows_).to_csv(DST / "FREEZE_MANIFEST.csv", index=False)
    print(f"{len(rows_)} files hashed -> FREEZE_MANIFEST.csv")
    if HASH_EXCLUDED:
        ex_ = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
               for top in sorted(FREEZE_EXCLUDE_TOP) if (ROOT / top).exists() and top != "raw"
               for p in sorted((ROOT / top).rglob("*")) if p.is_file()]
        pd.DataFrame(ex_).to_csv(DST / "EXCLUDED_SHA256.csv", index=False)
        print(f"{len(ex_)} excluded cache files hashed -> EXCLUDED_SHA256.csv")
    env = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "platform": platform.platform(),
           "source": str(ROOT), "excluded_top_level": sorted(FREEZE_EXCLUDE_TOP)}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        env["torch"] = None
    (DST / "ENV_AT_FREEZE.json").write_text(json.dumps(env, indent=2))
    (DST / "pip_freeze_at_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    ck = {}
    for base in [Path.home() / ".cache", Path("/root/.cache"), Path("/content")]:
        if base.exists():
            for pat in ["tabpfn-v3.5-20260909*", "tabicl-classifier-v2-20260212*"]:
                for p in base.rglob(pat):
                    if p.is_file() and p.stat().st_size > 1_000_000 and str(p) not in ck:
                        ck[str(p)] = sha256(p)
    (DST / "CHECKPOINT_SHA256.json").write_text(json.dumps(ck, indent=2))
    print("checkpoints found in this runtime:", len(ck), "(none is normal on a CPU runtime)")
    print(f"\nFreeze complete in {(time.time() - t0) / 60:.1f} min: {DST}")
""")

# =====================================================================================
md(r"""
## 11. Summary
""")
code(r"""
errs = [w for w in WARNINGS if w["level"] == "error"]
for w in WARNINGS:
    print(f"  {'ERROR' if w['level'] == 'error' else 'note '} [{w['where']}] {w['message'][:300]}")
print(f"\nMode: {'SMOKE TEST' if SMOKE_TEST else 'FULL RUN'} | tables: {', '.join(TABS)} | outputs in {OUT}")
print(f"Point-estimate checks: {int(CK.passed.sum()) if len(CK) else 0}/{len(CK)} passed | self-tests {int(ST.passed.sum())}/{len(ST)}")
if errs:
    raise RuntimeError(f"{len(errs)} step(s) failed (details in {OUT / 'run_warnings.json'}). Send that file to me.")
print("\nNo step failed." + (" Smoke test passed: set SMOKE_TEST = False and Run all for the full run and the freeze." if SMOKE_TEST else ""))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"nb06-{i:03d}"
    c.setdefault("metadata", {})["id"] = c["id"]
OUTP.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUTP, len(cells), "cells")
