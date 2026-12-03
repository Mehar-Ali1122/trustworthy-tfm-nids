"""Builds 04_calibration_conformal.ipynb.
Usage: python _build_04_calibration_conformal.py <nb04_lib.py> <out.ipynb>"""
import json, sys
from pathlib import Path

LIB = Path(sys.argv[1]).read_text()
OUTP = Path(sys.argv[2])
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# =====================================================================================
md(r"""
# Notebook 04: Calibration, conformal reliability and selective prediction

**Project:** Trustworthy tabular foundation models for network intrusion detection (target: *Computers & Security*).

This notebook asks whether the probabilities of **XGBoost, LightGBM, TabPFN and TabICL** can be trusted, and whether conformal guarantees still hold when the traffic shifts. It **retrains nothing**: it reads the predictions that Notebook 03 saved for the calibration and test samples of every run, so the four models are exactly the ones compared in Notebook 03. **No GPU is needed.**

**Research questions served**

| RQ | Question | Sections |
|---|---|---|
| RQ2 | Are the probabilities calibrated, and does recalibration on in-distribution data still help under shift? | 8 (Figures 1–3), 9 (Tables 1–3) |
| RQ3 | Does split-conformal coverage hold within a dataset and break under temporal and cross-network shift? Does an attack-miss-rate guarantee (conformal risk control) hold? | Figures 4–7, Tables 4–9 |
| RQ4 | Can uncertainty-based abstention reduce missed attacks at a fixed analyst workload? | Figures 8–9, Table 10 |

**Why this is leakage-free.** Notebook 01 split every dataset into training, calibration and test parts. In Notebook 03 every model was fitted only on training rows (contexts, tree training rows and early-stopping rows all come from the training part), and predictions were saved for a class-stratified sample of the calibration part and of the test part. Here, every recalibration map, conformal threshold and risk-control threshold is fitted on the **calibration sample only**, and evaluated on the test sample. Section 5 verifies this against the split files, and section 6 checks that permuting the test labels leaves every fitted parameter unchanged.

**Scenarios**

| Scenario | Calibration rows | Test rows | What it measures |
|---|---|---|---|
| Deduplicated (`dedup`) | calibration part of the deduplicated split (same distribution as test) | test part | the in-distribution guarantee (control) |
| Temporal (`temporal_forward`) | class-stratified random quarter of the **training period** | later period (drift, and unseen families except on UNSW-NB15) | what shift does to a guarantee calibrated in-distribution |
| Cross-network (NetFlow v3) | source network's deduplicated calibration part | another network (all its deduplicated rows) | stress test only (Notebook 01: domain AUC ≈ 1.0) |

**Methods** (all standard; this notebook claims no new method)
- *Calibration metrics:* top-label ECE (15 equal-width bins, as in Notebook 03), equal-mass ECE, classwise ECE, negative log-likelihood (NLL), Brier score. *Recalibration:* temperature scaling and isotonic regression, fitted on the calibration sample.
- *Conformal prediction:* split conformal with the LAC score; Mondrian (class-conditional) conformal, with families too rare to reach 1 − α on their own pooled into one shared threshold (clustered conformal, Ding et al. 2023; the strict version is kept in the summary file); APS (adaptive sets, attack-family task); weighted conformal for covariate shift, with density ratios from a domain classifier trained on **unlabelled** calibration-part and test-part rows that are disjoint from the evaluation samples. Miscoverage levels α ∈ {1 %, 5 %, 10 %}.
- *Conformal risk control* of the attack-miss rate: the alert threshold that keeps the expected share of missed attacks at most α ∈ {1 %, 5 %}, and the false-positive rate it costs.
- *Selective prediction:* risk–coverage curves and AURC (confidence = maximum class probability), and the share of attacks missed when an analyst reviews the 1 %, 5 % or 10 % least-confident flows.
- All metrics use Notebook 03's Horvitz–Thompson weights, so they estimate the value on the full test part. Seeds: as in Notebook 03 (5 seeds; on the temporal split the seeds vary only the models, not the split).

**Markers.** `GUESS:` a default I chose without a source. `DECISION:` a protocol choice that is yours.

**How to run (Colab)**
1. Notebooks 01 and 03 must have finished their full runs (done on 28 Nov 2026; Notebook 03's outputs are in `IDS_FM_trust/nb03_fast/`).
2. *Runtime > Change runtime type*: **CPU** with **High-RAM** is enough (a GPU is not used; a CPU runtime costs far fewer compute units).
3. **Smoke test:** keep `SMOKE_TEST = True` and choose *Run all*. It uses 3 datasets and 2 seeds of the real Notebook 03 outputs and should end with "No step failed".
4. **Full run:** set `SMOKE_TEST = False` and *Run all*. The time estimate is printed in section 4 and updated while it runs. If Colab disconnects, *Run all* again: finished steps are skipped.
""")

# =====================================================================================
md(r"""
## 0. Environment (pinned versions)

The same pins as Notebook 03 for every shared package. TabPFN, TabICL, XGBoost and PyTorch are not needed, because nothing is trained here.
""")
code(r"""
PINS = {"numpy": "2.2.6", "pandas": "2.3.3", "scikit-learn": "1.7.2", "pyarrow": "21.0.0", "scipy": "1.15.3",
        "matplotlib": "3.10.3", "lightgbm": "4.7.0", "python-docx": "1.2.0", "psutil": None}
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
import os, sys, json, time, platform, zlib
from pathlib import Path

SMOKE_TEST = True     # True: 3 datasets x 2 seeds of the REAL Notebook 03 outputs (outputs in nb04_smoke/).
                      # False: FULL run (outputs in nb04/).
FORCE = False         # True: recompute steps whose results already exist (normally keep False)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/IDS_FM_trust")
else:
    ROOT = Path(os.environ.get("IDS_ROOT", "./IDS_FM_trust"))
NB01 = ROOT / "nb01"     # split files of Notebook 01's full run
CACHE = ROOT / "cache"   # Notebook 01's parquet copies of the datasets
CODE = ROOT / "code"     # ids_common.py (Notebook 01), nb03_lib.py (Notebook 03), nb04_lib.py (this notebook)
NB03 = ROOT / "nb03_fast"                                   # Notebook 03 full run ("fast" protocol, 2026-11-28)
OUT = ROOT / ("nb04_smoke" if SMOKE_TEST else "nb04")
RUNS, DOM, FIG, TAB = OUT / "runs", OUT / "domain", OUT / "figures", OUT / "tables"
for p in (OUT, RUNS, DOM, FIG, TAB, CODE):
    p.mkdir(parents=True, exist_ok=True)

DATASETS = ["cic2017_original", "cic2017_corrected", "nf_unsw", "nf_ton", "nf_cse2018"]
NETFLOW = ["nf_unsw", "nf_ton", "nf_cse2018"]
SETTINGS = ["dedup", "temporal_forward"]            # the settings for which Notebook 03 saved calibration predictions
TASKS = {"dedup": ["binary", "family"], "temporal_forward": ["binary"]}
SEEDS = [0, 1, 2, 3, 4]

ALPHAS = [0.01, 0.05, 0.10]       # miscoverage levels of the conformal sets
MAIN_ALPHA = 0.05                 # DECISION: level shown in the figures (95 % sets); tables report every level
CRC_ALPHAS = [0.01, 0.05]         # DECISION: attack-miss-rate targets for conformal risk control
RECAL = ["none", "temperature", "isotonic"]
RUN_WEIGHTED = True               # weighted conformal (covariate shift) with domain-classifier density ratios
DOMAIN_N = 20_000                 # GUESS: unlabelled rows per side for each domain classifier (calibration part vs test part)
WORKLOADS = [0.0, 0.01, 0.05, 0.10]   # shares of flows an analyst reviews (least confident first)
MIN_TEST_ROWS_PER_CLASS = 30      # per-family results only above this; smaller families pooled as "rare (pooled)" (as in Notebook 03)
COVERAGE_TOL = 0.01               # tables mark coverage below the nominal level by more than 1 pp with '*'
WEIGHTED_UNINFORMATIVE = 0.10     # DECISION: weighted conformal marked '‡' (uninformative) when more than 10 % of test flows get an
                                  # infinite threshold (full set), and '§' when the shift-reweighted calibration sample keeps < 5 % of its ESS
ESS_MIN_RETAINED = 0.05
REL_MIN_ROWS = 20                 # reliability diagrams show bins with at least this many sampled rows (pooled over seeds)
SELFTEST_REPS = 300

if SMOKE_TEST:
    DATASETS = ["cic2017_original", "nf_unsw", "nf_ton"]   # one CIC dataset and two NetFlow datasets (exercises cross-network code)
    SEEDS = [0, 1]
    DOMAIN_N = 2_000
    SELFTEST_REPS = 100

CFG = dict(SMOKE_TEST=SMOKE_TEST, NB03=str(NB03), DATASETS=DATASETS, SETTINGS=SETTINGS, TASKS=TASKS, SEEDS=SEEDS,
           ALPHAS=ALPHAS, MAIN_ALPHA=MAIN_ALPHA, CRC_ALPHAS=CRC_ALPHAS, RECAL=RECAL, RUN_WEIGHTED=RUN_WEIGHTED,
           DOMAIN_N=DOMAIN_N, WORKLOADS=WORKLOADS, MIN_TEST_ROWS_PER_CLASS=MIN_TEST_ROWS_PER_CLASS,
           COVERAGE_TOL=COVERAGE_TOL, REL_MIN_ROWS=REL_MIN_ROWS)
print("ROOT =", ROOT, "| SMOKE_TEST =", SMOKE_TEST, "| reads", NB03.name, "| writes", OUT.name)
""")

# =====================================================================================
md(r"""
## 2. Shared library

The next cell writes `nb04_lib.py` (calibration, conformal and selective-prediction methods, with their self-tests) to Drive `code/`. Figure style, figure QC and table export come from Notebook 03's `nb03_lib.py`, so both notebooks' figures and tables look the same.
""")
code("%%writefile {CODE}/nb04_lib.py\n" + LIB)
code(r"""
import importlib, hashlib, traceback, gc, warnings
sys.path.insert(0, str(CODE))
import ids_common as ic
import nb03_lib as L
import nb04_lib as C
importlib.reload(ic); importlib.reload(L); importlib.reload(C)
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in ["ids_common.py", "nb03_lib.py", "nb04_lib.py"]}
print("library hashes:", LIB_SHA, "| nb03_lib", L.LIB_VERSION, "| nb04_lib", C.LIB_VERSION)

def done(p):
    return Path(p).exists() and not FORCE
def done_run(p):
    # a run result counts as done only if it was written by the current nb04_lib version (v1.0 results are recomputed)
    if not done(p):
        return False
    try:
        return json.load(open(p)).get("lib_version") == C.LIB_VERSION
    except Exception:
        return False

WARNINGS = []
def warn(where, msg, level="error", exc=None):
    # level 'error': a step failed (the notebook continues; the last cell then raises). 'note': for information.
    w = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "where": where, "level": level, "message": str(msg)[:2000]}
    if exc is not None:
        w["error_type"] = type(exc).__name__
        w["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
    WARNINGS.append(w)
    L.atomic_json(WARNINGS, OUT / "run_warnings.json")
    print(f"\n!!! {'WARNING' if level == 'error' else 'NOTE'} [{where}]: {str(msg)[:500]}" +
          (f" ({type(exc).__name__})" if exc is not None else "") + "\n")

def mem():
    try:
        import psutil
        return f"{psutil.Process().memory_info().rss/1e9:.1f} GB RAM"
    except ImportError:
        return ""

def rng_for(*key):
    # deterministic, process-independent seed from a key (Python's hash() is randomised per process)
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))

if not L.LIB_VERSION.startswith("nb03-v2"):
    warn("library", f"nb03_lib.py on Drive is {L.LIB_VERSION}; Notebook 04 was written for nb03-v2.x", level="note")
""")

# =====================================================================================
md(r"""
## 3. Method self-tests on synthetic data

Before touching real predictions, every method is checked on synthetic problems where the right answer is known: split, Mondrian and APS coverage on exchangeable data, coverage with Horvitz–Thompson weights on a stratified sample, weighted conformal under a known covariate shift, the conformal-risk-control miss rate, recovery of a known temperature, isotonic recalibration, ECE of a calibrated model, AURC of random and perfect rankings, and the textbook conformal rank. The notebook stops if any check fails.
""")
code(r"""
t0 = time.time()
ST = pd.DataFrame(C.self_tests(log=print, reps=SELFTEST_REPS))
ST.to_csv(OUT / "selftest.csv", index=False)
print(f"{int(ST['pass'].sum())}/{len(ST)} self-tests passed in {time.time() - t0:.0f} s")
if not ST["pass"].all():
    raise RuntimeError("METHOD SELF-TEST FAILED (nothing else has run). Send selftest.csv:\n" +
                       ST[~ST["pass"]].to_string(index=False))
""")

# =====================================================================================
md(r"""
## 4. Inputs from Notebook 03, and time estimate

Reads Notebook 03's manifest and lists every run whose calibration and test predictions this notebook uses (all features, deduplicated and temporal settings, both regimes). A missing or failed run is reported and skipped.
""")
code(r"""
man03_p = NB03 / "manifest.json"
if not man03_p.exists():
    raise RuntimeError(f"Notebook 03's manifest is missing ({man03_p}). Finish Notebook 03's full run first.")
man03 = json.load(open(man03_p))
cfg03 = man03.get("config", {})
CONTEXT_SIZES = cfg03.get("CONTEXT_SIZES", [10_000])
MAIN_N = f"N{CONTEXT_SIZES[0]}"
TREES, TFMS = ["xgboost", "lightgbm"], ["tabpfn", "tabicl"]
SER6 = [("xgboost", "full"), ("lightgbm", "full"), ("xgboost", MAIN_N), ("lightgbm", MAIN_N), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
SER4 = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
print("Notebook 03:", {k: man03.get(k) for k in ["finished_utc", "gpu", "lib_version", "runs_ok", "runs_planned"]})
print("  TabPFN version:", cfg03.get("TABPFN_VERSION"), "| context size:", CONTEXT_SIZES, "| seeds:", cfg03.get("SEEDS"),
      "| calibration predictions for:", cfg03.get("CAL_SETTINGS"))
if cfg03.get("SMOKE_TEST"):
    warn("inputs", "Notebook 03's manifest says SMOKE_TEST = True: these are not full-run predictions", level="note")
miss_seeds = [s for s in SEEDS if s not in cfg03.get("SEEDS", SEEDS)]
if miss_seeds:
    warn("inputs", f"Notebook 03 has no runs for seeds {miss_seeds}; they are skipped", level="note")
    SEEDS = [s for s in SEEDS if s not in miss_seeds]

SPECS, INV = {}, []
for ds in DATASETS:
    sj = CACHE / f"{ds}.spec.json"
    if not sj.exists():
        warn(ds, f"skipped: {sj.name} missing in cache/"); continue
    SPECS[ds] = ic.DatasetSpec(**json.load(open(sj)))
    for setting in SETTINGS:
        for task in TASKS[setting]:
            for seed in SEEDS:
                d = NB03 / "runs" / ds / setting / "no_id" / task / f"seed{seed}"
                for m, reg in SER6:
                    j, p = d / f"{m}_{reg}.json", d / f"{m}_{reg}.preds.parquet"
                    st = (json.load(open(j)).get("status", "?") if j.exists() else "missing")
                    if st == "ok" and not p.exists():
                        st = "predictions missing"
                    INV.append(dict(dataset=ds, setting=setting, task=task, seed=seed, model=m, regime=reg, status=st,
                                    preds=str(p), out=str(RUNS / ds / setting / task / f"seed{seed}" / f"{m}_{reg}.json")))
inv = pd.DataFrame(INV)
if not len(inv):
    raise RuntimeError("No Notebook 03 runs found: check ROOT and NB03.")
cov_ = inv.groupby(["dataset", "setting", "task"]).status.apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}").unstack("task")
display(cov_)
for (ds, setting, task), g in inv[inv.status != "ok"].groupby(["dataset", "setting", "task"]):
    warn(f"{ds}/{setting}/{task}", f"{len(g)} Notebook 03 run(s) not usable ({sorted(set(g.status))}); skipped", level="error")
inv = inv[inv.status == "ok"].reset_index(drop=True)
AVAIL = [d for d in DATASETS if d in set(inv.dataset)]
NF_AVAIL = [d for d in NETFLOW if d in AVAIL]
inv["done"] = [done_run(p) for p in inv.out]

# ---- time estimate (GUESS until measured; measured projections are printed while the steps run)
n_within = len({(r.dataset, r.setting, r.seed if r.setting == "dedup" else "all") for r in inv.itertuples()})
n_cross = len(NF_AVAIL) * max(0, len(NF_AVAIL) - 1) * len(SEEDS)
n_todo = int((~inv.done).sum())
SEC_RUN, SEC_DOMFIT, SEC_READ = 2.5, 8.0, 60.0     # GUESS: seconds per run analysed, per domain classifier, per dataset read
est = n_todo * SEC_RUN + (n_within + n_cross) * SEC_DOMFIT * RUN_WEIGHTED + len(AVAIL) * SEC_READ * RUN_WEIGHTED + 300
print(f"\n{len(inv)} usable Notebook 03 runs ({n_todo} still to analyse), {n_within} within-dataset and {n_cross} cross-network "
      f"domain classifiers.\nROUGH TIME ESTIMATE (GUESS, before measuring): about {est/60:.0f} min "
      f"(range {0.5*est/60:.0f}-{2.5*est/60:.0f} min) on a Colab CPU runtime, plus figures and tables (about 5 min).")
""")

# =====================================================================================
md(r"""
## 5. Evaluation rows and leakage checks

For every dataset, setting and seed: the calibration and test rows of Notebook 03's samples must be (i) inside the calibration and test parts of Notebook 01's split file, (ii) disjoint from each other and from the training part, and (iii) identical for every model (paired comparison). A failure of (i) or (ii) raises `LeakageError` and stops the notebook.

The same pass draws the **unlabelled** rows for the domain classifiers: uniform samples of the calibration part and of the test part (or, for cross-network, of the target network) that exclude every evaluation row, so no row is used both to estimate a density ratio and to evaluate.
""")
code(r"""
def split_path(ds, setting, seed):
    return NB01 / "splits" / ds / setting / ("seed_all.parquet" if setting == "temporal_forward" else f"seed{seed}.parquet")

def seedkey(setting, seed):
    return "all" if setting == "temporal_forward" else seed   # the temporal split (and its samples) is the same for every seed

EVROWS, DOMROWS, LEAK = {}, {}, []
CROSS_ROWS = {}
t0 = time.time()
for (ds, setting, seed), g in inv.groupby(["dataset", "setting", "seed"], sort=False):
    ref = None
    for r in g.itertuples():
        pr = pd.read_parquet(r.preds, columns=["evalset", "row", "w"])
        sig = {ev: (s.row.to_numpy(), s.w.to_numpy()) for ev, s in pr.groupby("evalset", sort=False)}
        if "cal" not in sig or "test" not in sig:
            warn(f"{ds}/{setting}/seed{seed}/{r.model}_{r.regime}", "no calibration or test predictions in this run; skipped")
            inv.loc[r.Index, "status"] = "no cal"; continue
        if ref is None:
            ref = sig
        else:
            for ev in ("cal", "test"):
                if not (np.array_equal(sig[ev][0], ref[ev][0]) and np.allclose(sig[ev][1], ref[ev][1])):
                    warn(f"{ds}/{setting}/seed{seed}", f"{ev} rows of {r.model}_{r.regime} differ from the other models: "
                         "paired comparisons are not valid for this seed")
        for ev in sig:
            if ev.startswith("cross:"):
                CROSS_ROWS.setdefault(ev[6:], set()).add(tuple(sig[ev][0][:5]))   # identical sample for every source (checked below)
                CROSS_ROWS.setdefault(("rows", ev[6:]), sig[ev][0])
    if ref is None:
        continue
    k = (ds, setting, seedkey(setting, seed))
    if k in EVROWS:
        if not (np.array_equal(EVROWS[k]["cal"][0], ref["cal"][0]) and np.array_equal(EVROWS[k]["test"][0], ref["test"][0])):
            warn(f"{ds}/{setting}", "temporal evaluation rows differ between seeds; using the first seed's rows for the domain weights")
        continue
    EVROWS[k] = {"cal": ref["cal"], "test": ref["test"]}
inv = inv[inv.status == "ok"].reset_index(drop=True)

for (ds, setting, sk), ev in EVROWS.items():
    sp = ic.load_split(split_path(ds, setting, 0 if sk == "all" else sk))
    pos, part = sp["row"].to_numpy(), sp["part"].to_numpy()
    tr, ca, te = pos[part == ic.TRAIN], pos[part == ic.CAL], pos[part == ic.TEST]
    cr, tr_ = ev["cal"][0], ev["test"][0]
    checks = {"cal rows inside the calibration part": np.isin(cr, ca).all(), "test rows inside the test part": np.isin(tr_, te).all(),
              "cal and test rows disjoint": not np.intersect1d(cr, tr_).size,
              "no evaluation row in the training part": not (np.isin(cr, tr).any() or np.isin(tr_, tr).any()),
              "training, calibration and test parts disjoint": len(np.unique(pos)) == len(pos)}
    bad = [c for c, ok in checks.items() if not ok]
    if bad:
        raise ic.LeakageError(f"{ds}/{setting}/seed {sk}: " + "; ".join(bad))
    rng = rng_for("domain", ds, setting, sk)
    cal_pool, test_pool = np.setdiff1d(ca, cr), np.setdiff1d(te, tr_)
    DOMROWS[(ds, setting, sk)] = {"src": np.sort(rng.choice(cal_pool, min(DOMAIN_N, len(cal_pool)), replace=False)),
                                  "tgt": np.sort(rng.choice(test_pool, min(DOMAIN_N, len(test_pool)), replace=False))}
    LEAK.append(dict(dataset=ds, setting=setting, seed=sk, n_train=len(tr), n_cal=len(ca), n_test=len(te), cal_sample=len(cr),
                     test_sample=len(tr_), domain_rows_cal=len(DOMROWS[(ds, setting, sk)]["src"]),
                     domain_rows_test=len(DOMROWS[(ds, setting, sk)]["tgt"]), checks_passed=len(checks)))
    del sp, pos, part, tr, ca, te; gc.collect()

for tgt in NF_AVAIL:
    if ("rows", tgt) not in CROSS_ROWS:
        continue
    if len(CROSS_ROWS.get(tgt, set())) > 1:
        warn(f"cross:{tgt}", "the cross-network evaluation sample differs between source runs")
    rows_t = CROSS_ROWS[("rows", tgt)]
    sp = ic.load_split(NB01 / "splits" / tgt / "cross_target" / "seed_all.parquet")
    pool = sp["row"].to_numpy()
    if not np.isin(rows_t, pool).all():
        raise ic.LeakageError(f"cross:{tgt}: evaluation rows outside the target's cross_target rows")
    pool = np.setdiff1d(pool, rows_t)
    DOMROWS[("cross", tgt)] = {"tgt": np.sort(rng_for("domain_cross", tgt).choice(pool, min(DOMAIN_N, len(pool)), replace=False))}
    LEAK.append(dict(dataset=tgt, setting="cross_target", seed="all", n_test=len(sp), test_sample=len(rows_t),
                     domain_rows_test=len(DOMROWS[("cross", tgt)]["tgt"]), checks_passed=1))
LEAKDF = pd.DataFrame(LEAK)
LEAKDF.to_csv(OUT / "leakage_checks.csv", index=False)
display(LEAKDF)
print(f"All leakage checks passed for {len(LEAKDF)} split files in {time.time() - t0:.0f} s. "
      f"{len(inv)} runs will be analysed.")
""")

# =====================================================================================
md(r"""
## 6. Analysis functions, and the test-label independence check

`analyze_run` fits everything on the calibration sample (recalibration maps, conformal thresholds, risk-control thresholds) and only then evaluates on the test sample and, for NetFlow models trained on the deduplicated split, on the other networks. The check below runs it twice on one real run, once with the test labels randomly permuted: every fitted parameter must be identical, which shows that no test label reaches any fitting step.
""")
code(r"""
def load_run(path):
    pr = pd.read_parquet(path)
    pcols = [c for c in pr.columns if c.startswith("p_")]
    E = {}
    for ev, s in pr.groupby("evalset", sort=False):
        P = s[pcols].to_numpy(dtype="float64")
        if not np.isfinite(P).all():
            raise ValueError(f"non-finite probabilities in {ev}")
        dev = np.abs(P.sum(1) - 1).max()
        if dev > 1e-3:
            raise ValueError(f"probabilities in {ev} do not sum to 1 (max deviation {dev:.2e})")
        E[ev] = dict(P=P / P.sum(1, keepdims=True), y=s["y"].to_numpy().astype(int), w=s["w"].to_numpy(dtype="float64"),
                     fam=s["family"].astype(str).to_numpy(), rows=s["row"].to_numpy())
    return E, [c[2:] for c in pcols]

_DOMCACHE = {}
def domain_r(kind, *key):
    # density ratios r(x) for the calibration and test rows of a scenario (None when not available)
    p = (DOM / "cross" / f"{key[0]}__{key[1]}" / f"seed{key[2]}.parquet") if kind == "cross" else \
        (DOM / key[0] / key[1] / f"seed{key[2]}.parquet")
    if p not in _DOMCACHE:
        _DOMCACHE[p] = pd.read_parquet(p) if p.exists() else None
    d = _DOMCACHE[p]
    if d is None:
        return None
    return {role: s.set_index("row")["r"] for role, s in d.groupby("role")}

def analyze_run(r, permute_test_labels=False):
    E, class_names = load_run(r.preds)
    cal = E["cal"]
    binary = r.task == "binary"
    base = dict(dataset=r.dataset, setting=r.setting, task=r.task, seed=int(r.seed), model=r.model, regime=r.regime)
    rows, fam_rows, curves, rel = [], [], {}, {}
    params = {}
    # ---------------- fit on the calibration sample only ----------------
    maps = {name: C.RECALIBRATORS[name]().fit(cal["P"], cal["y"], cal["w"]) for name in RECAL}
    for name, m_ in maps.items():
        params[f"recal:{name}"] = m_.params()
    crc = {a: C.crc_attack_threshold(cal["P"][:, 1], cal["y"], cal["w"], a) for a in CRC_ALPHAS} if binary else {}
    for a, (lam, info) in crc.items():
        params[f"crc@{a}"] = lam
    # ---------------- evaluate: own test part, then other networks ----------------
    scen = {r.setting: E["test"]}
    for ev in E:
        if ev.startswith("cross:"):
            scen[ev] = E[ev]
    for sc, T in scen.items():
        y = rng_for("perm", r.preds, sc).permutation(T["y"]) if permute_test_labels else T["y"]
        w, fam, P = T["w"], T["fam"], T["P"]
        nfam = pd.Series(w).groupby(fam).sum().round().astype(int).to_dict()
        fam_label = pd.Series(T["y"]).groupby(fam).max().to_dict()     # 1 = attack family, 0 = benign-labelled
        def add(block, method, alpha, met):
            for k, v in met.items():
                if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                    rows.append({**base, "scenario": sc, "block": block, "method": method, "alpha": alpha, "metric": k, "value": float(v)})
        def add_fam(block, method, alpha, famd):
            for g, (v, n) in famd.items():
                fam_rows.append({**base, "scenario": sc, "block": block, "method": method, "alpha": alpha, "family": g,
                                 "value": float(v), "n_test": int(n), "is_attack": int(fam_label.get(g, 1))})
        # calibration
        for name, m_ in maps.items():
            Q = m_.transform(P)
            add("calib", name, -1.0, C.calib_metrics(y, Q, w))
            if binary:
                rel.setdefault(sc, {})[name] = C.reliability_bins(y, Q[:, 1], w)
        if sc == r.setting:
            add("calib", "temperature", -1.0, {"T": params["recal:temperature"]["T"]})
        # conformal sets
        dr = None
        if RUN_WEIGHTED:
            dr = domain_r("cross", r.dataset, sc[6:], r.seed) if sc.startswith("cross:") else \
                 domain_r("within", r.dataset, r.setting, seedkey(r.setting, r.seed))
        for a in ALPHAS:
            S_ = {"split_lac": C.sets_split_lac(cal["P"], cal["y"], cal["w"], P, a),
                  "mondrian_lac": C.sets_mondrian_lac(cal["P"], cal["y"], cal["w"], P, a)}
            if not binary:
                S_["aps"] = C.sets_aps(cal["P"], cal["y"], cal["w"], P, a, rng_for("aps", r.preds, sc, a))
                S_["mondrian_lac_strict"] = C.sets_mondrian_lac(cal["P"], cal["y"], cal["w"], P, a, pool_rare=False)
            if dr is not None:
                rc, rt = dr["cal"].reindex(cal["rows"]).to_numpy(), dr["test"].reindex(T["rows"]).to_numpy()
                if np.isfinite(rc).all() and np.isfinite(rt).all():
                    S_["weighted_lac"] = C.sets_weighted_lac(cal["P"], cal["y"], cal["w"], rc, P, rt, a)
                else:
                    warn(f"{r.dataset}/{r.setting}/{sc}", "density ratios missing for some rows; weighted conformal skipped", level="note")
                    dr = None
            for meth, (S, info) in S_.items():
                if meth != "weighted_lac":
                    params[f"{meth}@{a}:{sc}"] = info["q"]
                met, famd = C.set_metrics(S, y, w, fam, nfam, MIN_TEST_ROWS_PER_CLASS, alpha=a)
                if meth == "weighted_lac":
                    met["q_inf_share"] = info["q_inf_share"]
                if meth.startswith("mondrian"):
                    met["n_pooled"] = info["n_pooled"]; met["n_infinite"] = info["n_infinite"]
                    met["fallback_marginal"] = float(info["fallback_marginal"])
                    if info["pooled"]:
                        # coverage of the test flows whose true class is one of the pooled (rare) classes
                        mp = np.isin(y, info["pooled"])
                        met["pooled_test_rows"] = float(round(w[mp].sum()))
                        if mp.any():
                            met["pooled_coverage"] = C.wavg(S[np.flatnonzero(mp), y[mp]].astype(float), w[mp])
                add("conformal", meth, a, met)
                if a == MAIN_ALPHA:
                    add_fam("conformal", meth, a, famd)
        # conformal risk control of the attack-miss rate
        if binary:
            att, ben = y == 1, y == 0
            for a, (lam, info) in crc.items():
                alert = P[:, 1] >= lam
                add("crc", "crc_fnr", a, {"lambda": lam, "miss_rate": C.wavg(~alert[att], w[att]) if att.any() else np.nan,
                                          "fpr": C.wavg(alert[ben], w[ben]) if ben.any() else np.nan, "alert_rate": C.wavg(alert, w)})
                add_fam("crc", "crc_fnr", a, C.group_rates(fam, alert.astype(float), w, nfam, MIN_TEST_ROWS_PER_CLASS))
        # selective prediction (raw probabilities; temperature scaling does not change the binary ranking)
        conf, pred = P.max(1), P.argmax(1)
        risk, aurc = C.risk_coverage(conf, (pred != y).astype(float), w, rng_for("sel", r.preds, sc))
        add("selective", "msp", -1.0, {"aurc": aurc, "risk@0.5": risk[49], "risk@0.9": risk[89], "risk@1.0": risk[99]})
        curves[sc] = risk.tolist()
        if binary:
            mw = C.missed_at_workload(conf, pred, y, w, WORKLOADS, rng_for("work", r.preds, sc))
            for k, d in mw.items():
                add("selective", "workload", float(k), d)
    return dict(meta=base, rows=rows, fam=fam_rows, curves=curves, rel=rel, params=params, lib=LIB_SHA,
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

# ---- test-label independence check on one real run per task
for task in sorted(set(inv.task)):
    r0 = next(inv[inv.task == task].itertuples())
    a_ = analyze_run(r0)["params"]; b_ = analyze_run(r0, permute_test_labels=True)["params"]
    same = json.dumps(a_, sort_keys=True, default=str) == json.dumps(b_, sort_keys=True, default=str)
    print(f"test-label independence ({task}, {r0.dataset}/{r0.setting}/seed{r0.seed}/{r0.model}_{r0.regime}): "
          f"{len(a_)} fitted parameters, identical after permuting the test labels: {same}")
    if not same:
        raise ic.LeakageError("a fitted parameter changed when the test labels were permuted")
""")

# =====================================================================================
md(r"""
## 7. Domain classifiers (density ratios for weighted conformal)

For each scenario a LightGBM classifier separates unlabelled calibration-part rows (source) from test-part rows (target; for cross-network, the other network). Its held-out AUC measures how far the inputs shift (0.5 = no detectable shift), and its odds give the density ratio r(x) used by weighted conformal. The Kish effective sample size of the reweighted calibration sample, relative to that under the sampling weights alone ("ESS retained"), shows how much information survives the reweighting. Features are read from Notebook 01's cache one row group at a time, only for the rows needed. Results are saved per scenario and seed; a re-run skips finished ones.

Limitation: weighted conformal is valid under *covariate* shift only. The temporal split also has label shift and unseen attack families, so a failure here is expected and informative.
""")
code(r"""
FEAT = {}
def needed_rows(ds):
    parts = [v for k, d in DOMROWS.items() if k[0] == ds for v in d.values()]
    parts += [v[0] for k, e in EVROWS.items() if k[0] == ds for v in e.values()]
    if ("cross", ds) in DOMROWS:
        parts += [DOMROWS[("cross", ds)]["tgt"], CROSS_ROWS[("rows", ds)]]
    return np.unique(np.concatenate(parts)) if parts else np.array([], int)

def feats(ds):
    if ds not in FEAT:
        t0 = time.time()
        FEAT[ds] = C.read_rows(CACHE / f"{ds}.parquet", list(SPECS[ds].features_noid), needed_rows(ds))
        print(f"  read {len(FEAT[ds]):,} rows x {FEAT[ds].shape[1]} features of {ds} in {time.time() - t0:.0f} s | {mem()}")
    return FEAT[ds]

def Xof(ds, rows, cols=None):
    F = feats(ds)
    return F.loc[rows, cols or list(SPECS[ds].features_noid)].to_numpy(dtype="float32", na_value=np.nan)

def fit_and_save(out, Xs, Xt, Xc_eval, Xt_eval, rows_c, rows_t, w_c, seed, meta):
    t0 = time.time()
    model, info = C.fit_domain_classifier(Xs, Xt, seed)
    rc, rt = C.density_ratio(model, Xc_eval, info), C.density_ratio(model, Xt_eval, info)
    v = C.norm_w(w_c) * rc
    # ESS retained: Kish ESS of the shift-reweighted sample relative to the ESS of the sampling weights alone
    info.update(meta, ess=C.kish_ess(v), ess_ratio=C.kish_ess(v) / C.kish_ess(C.norm_w(w_c)), n_cal_eval=len(rc), seconds=time.time() - t0,
                r_cal_median=float(np.median(rc)), r_test_median=float(np.median(rt)), r_test_max=float(np.max(rt)))
    L.atomic_parquet(pd.DataFrame({"role": ["cal"] * len(rc) + ["test"] * len(rt), "row": np.r_[rows_c, rows_t], "r": np.r_[rc, rt]}),
                     out)
    L.atomic_json(info, out.with_suffix(".json"))
    return info

T_DOM = time.time(); N_DOM = 0
if RUN_WEIGHTED:
    order = [d for d in AVAIL if d not in NETFLOW] + NF_AVAIL     # NetFlow last: their rows stay loaded for cross-network
    for ds in order:
        for key, dr in DOMROWS.items():
            if len(key) != 3 or key[0] != ds:
                continue
            _, setting, sk = key
            out = DOM / ds / setting / f"seed{sk}.parquet"
            if done(out):
                continue
            try:
                ev = EVROWS[(ds, setting, sk)]
                info = fit_and_save(out, Xof(ds, dr["src"]), Xof(ds, dr["tgt"]), Xof(ds, ev["cal"][0]), Xof(ds, ev["test"][0]),
                                    ev["cal"][0], ev["test"][0], ev["cal"][1], 0 if sk == "all" else int(sk),
                                    dict(kind="within", dataset=ds, setting=setting, seed=str(sk)))
                N_DOM += 1
                print(f"  {ds} | {setting} | seed {sk}: domain AUC {info['domain_auc']:.3f}, ESS retained {info['ess_ratio']*100:.1f} % "
                      f"({info['seconds']:.0f} s)")
            except ic.LeakageError:
                raise
            except Exception as e:
                warn(f"domain {ds}/{setting}/seed{sk}", e, exc=e)
        if ds not in NETFLOW:
            FEAT.pop(ds, None); gc.collect()
    for src in NF_AVAIL:
        for tgt in NF_AVAIL:
            if tgt == src or ("cross", tgt) not in DOMROWS:
                continue
            cols = list(SPECS[src].features_noid)
            if not set(cols) <= set(SPECS[tgt].features_noid):
                warn(f"domain cross {src}->{tgt}", "feature sets differ; skipped", level="note"); continue
            for seed in SEEDS:
                out = DOM / "cross" / f"{src}__{tgt}" / f"seed{seed}.parquet"
                if done(out) or (src, "dedup", seed) not in EVROWS:
                    continue
                try:
                    ev = EVROWS[(src, "dedup", seed)]
                    rows_t = CROSS_ROWS[("rows", tgt)]
                    info = fit_and_save(out, Xof(src, DOMROWS[(src, "dedup", seed)]["src"]), Xof(tgt, DOMROWS[("cross", tgt)]["tgt"], cols),
                                        Xof(src, ev["cal"][0]), Xof(tgt, rows_t, cols), ev["cal"][0], rows_t, ev["cal"][1], seed,
                                        dict(kind="cross", dataset=src, setting=f"cross:{tgt}", seed=str(seed)))
                    N_DOM += 1
                    print(f"  {src} -> {tgt} | seed {seed}: domain AUC {info['domain_auc']:.3f}, ESS retained {info['ess_ratio']*100:.2f} %")
                except Exception as e:
                    warn(f"domain cross {src}->{tgt}/seed{seed}", e, exc=e)
FEAT.clear(); gc.collect()
print(f"Domain classifiers: {N_DOM} new in {(time.time() - T_DOM)/60:.1f} min")
""")

# =====================================================================================
md(r"""
## 8. Analyse every run

One JSON per Notebook 03 run, written atomically; a re-run skips finished runs. Failures are recorded and the loop continues (except a leakage error, which stops everything). The remaining time is projected from this session's measured speed.
""")
code(r"""
T_START = time.time(); N_NEW = 0
todo = inv[[not done_run(p) for p in inv.out]]
print(f"{len(todo)} of {len(inv)} runs to analyse")
for i, r in enumerate(todo.itertuples()):
    where = f"{r.dataset}/{r.setting}/{r.task}/seed{r.seed}/{r.model}_{r.regime}"
    try:
        res = analyze_run(r)
        res["lib_version"] = C.LIB_VERSION
        L.atomic_json(res, r.out)
        N_NEW += 1
    except ic.LeakageError:
        raise
    except Exception as e:
        warn(where, e, exc=e)
    if (i + 1) % 25 == 0 or i + 1 == len(todo):
        el = time.time() - T_START
        print(f"  [{time.strftime('%H:%M:%S')}] {i + 1}/{len(todo)} runs, {el/60:.1f} min so far, "
              f"about {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min left | {mem()}")
print(f"Finished this session: {N_NEW} runs analysed in {(time.time() - T_START)/60:.1f} min")
""")

# =====================================================================================
md(r"""
## 9. Collect results

Reads every run JSON into long tables (`results_long.csv`: one row per run, scenario, method, level and metric; `per_family_long.csv`) and summarises over seeds (mean, SD, number of seeds). From here on the notebook uses only these files.
""")
code(r"""
rows_, fam_, CURVES, REL, PARAMS = [], [], [], [], []
for f in sorted(RUNS.rglob("*.json")):
    j = json.load(open(f))
    rows_ += j["rows"]; fam_ += j["fam"]
    for sc, c in j["curves"].items():
        CURVES.append({**j["meta"], "scenario": sc, "risk": c})
    for sc, d in j["rel"].items():
        for meth, b in d.items():
            REL.append({**j["meta"], "scenario": sc, "method": meth, "bins": b})
R4 = pd.DataFrame(rows_); F4 = pd.DataFrame(fam_); CURVES = pd.DataFrame(CURVES); REL = pd.DataFrame(REL)
if not len(R4):
    raise RuntimeError("No analysed runs found: see the warnings above.")
R4.to_csv(OUT / "results_long.csv", index=False); F4.to_csv(OUT / "per_family_long.csv", index=False)
KEYS = ["dataset", "setting", "task", "scenario", "model", "regime", "block", "method", "alpha", "metric"]
S4 = R4.groupby(KEYS)["value"].agg(mean="mean", sd="std", n="count").reset_index()
S4.to_csv(OUT / "results_summary.csv", index=False)
DOMINFO = pd.DataFrame([json.load(open(f)) for f in sorted(DOM.rglob("*.json"))])
if len(DOMINFO):
    DOMINFO.to_csv(OUT / "domain_shift.csv", index=False)
_IDX = {k: g for k, g in R4.groupby(["dataset", "setting", "task", "model", "regime", "block", "method", "alpha", "metric"])}
DS_DONE = [d for d in AVAIL if d in set(R4.dataset)]
print(f"{R4[['dataset','setting','task','seed','model','regime']].drop_duplicates().shape[0]} runs collected, "
      f"{len(R4):,} metric values, {len(F4):,} per-family values, {len(DOMINFO)} domain classifiers")

def seedvals(ds, setting, task, scen, m, reg, block, method, alpha, metric):
    # per-seed values; scen = 'within' (own test part), 'cross' (mean over the other networks) or 'cross:<target>'
    g = _IDX.get((ds, setting, task, m, reg, block, method, float(alpha), metric))
    if g is None:
        return pd.Series(dtype=float)
    if scen == "within":
        g = g[g.scenario == setting]
    elif scen == "cross":
        g = g[g.scenario.str.startswith("cross:")]
    else:
        g = g[g.scenario == scen]
    return g.groupby("seed")["value"].mean()

def msd(*a, **k):
    v = seedvals(*a, **k).dropna()
    return (float(v.mean()), float(v.std()) if len(v) > 1 else np.nan, len(v)) if len(v) else (np.nan, np.nan, 0)
def _dominfo(ds, st, sc):
    if not len(DOMINFO):
        return pd.DataFrame()
    if sc.startswith("cross:"):
        return DOMINFO[(DOMINFO.get("kind", pd.Series(dtype=str)) == "cross") & (DOMINFO.dataset == ds) & (DOMINFO.setting == sc)]
    return DOMINFO[(DOMINFO.get("kind", pd.Series(dtype=str)) != "cross") & (DOMINFO.dataset == ds) & (DOMINFO.setting == st)]
def weighted_mark(ds, st, sc, m, reg, a):
    # '‡' = more than WEIGHTED_UNINFORMATIVE of test flows get the full set (infinite threshold);
    # '§' = median ESS retained after reweighting below ESS_MIN_RETAINED. Either one: weighted conformal is uninformative.
    qinf = msd(ds, st, "binary", sc, m, reg, "conformal", "weighted_lac", a, "q_inf_share")[0]
    d = _dominfo(ds, st, sc)
    ess = float(d.ess_ratio.median()) if len(d) else np.nan
    return ("‡" if np.isfinite(qinf) and qinf > WEIGHTED_UNINFORMATIVE else "") + ("§" if np.isfinite(ess) and ess < ESS_MIN_RETAINED else "")
def weighted_uninformative(ds, st, sc, m, reg, a):
    return weighted_mark(ds, st, sc, m, reg, a) != ""
def med_range(v, scale=100, digits=1):
    v = pd.Series(v, dtype=float).dropna() * scale
    if not len(v):
        return "–"
    if len(v) == 1:
        return f"{v.iloc[0]:.{digits}f}"
    return f"{v.median():.{digits}f} [{v.min():.{digits}f}–{v.max():.{digits}f}]"
""")

# =====================================================================================
md(r"""
## 10. Figures (600 dpi PNG + vector PDF + SVG)

Same style rules and automatic QC as Notebook 03: journal widths (90 / 190 mm), text ≥ 7 pt at printed size, pure black opaque text, colour-blind-safe palette with a second cue per series (marker shape; trees trained on the matched context are hollow and dashed). Error bars are ±1 SD over seeds, clipped to the feasible range for display only. Each figure is shown in its own cell (downscaled for the screen; the 600 dpi files are on Drive).
""")
code(r"""
import matplotlib
import matplotlib.pyplot as plt
FONT = L.set_pub_style()
print("font:", FONT)
QC = []
lab = L.model_label
def letter(i):
    return f"({'abcdefghijklmnopqrstuvwxyz'[i]}) "
def panel_grid(n, ncols, w, h_per):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h_per * nrows), squeeze=False)
    return fig, axes.ravel()
SCN = {"dedup": "Dedup.", "temporal_forward": "Temporal", "cross": "Cross-net."}
NOMINAL = 100 * (1 - MAIN_ALPHA)
_BENIGN_LIKE = {}
def benign_like(ds):
    if ds not in _BENIGN_LIKE:
        s = F4[(F4.dataset == ds)]
        _BENIGN_LIKE[ds] = set(s.loc[s.is_attack == 0, "family"])
    return _BENIGN_LIKE[ds]
NOVEL = pd.read_csv(NB01 / "temporal_forward_novelty.csv") if (NB01 / "temporal_forward_novelty.csv").exists() else pd.DataFrame()
def title_overlaps(fig):
    # extra QC (not in nb03_lib): axes titles, legends and figure-level labels must not overlap each other
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    items = [(f"title '{ax.get_title()[:25]}'", ax.title.get_window_extent(rend)) for ax in fig.axes if ax.get_title().strip()]
    items += [(f"legend {i}", lg.get_window_extent(rend)) for i, lg in enumerate(fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()])]
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            inter = a.intersection(a, b)
            if inter is not None and inter.width > 1 and inter.height > 1:
                out.append(f"{items[i][0]} overlaps {items[j][0]}")
    return out
def save(fig, name):
    extra = title_overlaps(fig)
    rec = L.save_fig(fig, FIG / name, qc_log=QC)
    if extra:
        rec["qc_pass"] = False
        rec["issues"] = "; ".join([x for x in [rec.get("issues", "")] + extra if x])
    return rec
def dot_rows(ax, rowlabels, getter, ser, xlab, ref=None, dodge=0.62):
    # one row per item, one dodged point (mean ± SD) per model
    dy = np.linspace(-dodge / 2, dodge / 2, len(ser))
    for k, (m, reg) in enumerate(ser):
        vals = [getter(m, reg, i) for i in range(len(rowlabels))]
        mu = np.array([v[0] for v in vals]); sd = np.array([v[1] for v in vals])
        st_ = L.series_style(m, reg)
        ax.errorbar(mu, np.arange(len(rowlabels)) + dy[k], xerr=np.nan_to_num(sd), fmt=st_["marker"], color=st_["color"],
                    markerfacecolor=st_["markerfacecolor"], markeredgecolor=st_["color"], markeredgewidth=1.2, markersize=5.5,
                    elinewidth=1.1, capsize=1.8, label=lab(m, reg))
    if ref is not None:
        ax.axvline(ref, color="black", lw=1.1, ls=(0, (4, 2)))
    ax.set_yticks(range(len(rowlabels))); ax.set_yticklabels(rowlabels)
    ax.set_ylim(len(rowlabels) - 0.5, -0.5); ax.set_xlabel(xlab); ax.grid(axis="y", visible=False)
""")

md(r"""
### Figure 1. Reliability of the attack probability, deduplicated split (in-distribution)

Binary task, uncalibrated probabilities, test sample pooled over seeds (Horvitz–Thompson weights). Both axes are on a logit scale, because almost every flow has an attack probability within 1 % of 0 or 1. Bins follow fixed edges (0.0001 … 0.9999); bins with fewer than 20 sampled rows are not drawn. Points on the diagonal are calibrated; below it the model over-predicts attacks.
""")
code(r"""
LO = 2e-5
def pooled_rel(ds, setting, scen, m, reg, method="none"):
    s = REL[(REL.dataset == ds) & (REL.setting == setting) & (REL.task == "binary") & (REL.scenario == scen) &
            (REL.model == m) & (REL.regime == reg) & (REL.method == method)]
    if not len(s):
        return np.array([]), np.array([])
    A = np.sum([np.array(b, float) for b in s.bins], 0)
    ok = A[:, 3] >= REL_MIN_ROWS
    return np.clip(A[ok, 1] / A[ok, 0], LO, 1 - LO), np.clip(A[ok, 2] / A[ok, 0], LO, 1 - LO)

def logit_axis(ax, which="both"):
    ticks = [1e-4, 1e-2, 0.5, 0.99, 0.9999]
    labels = ["0.0001", "0.01", "0.5", "0.99", "0.9999"]
    for ax_set, lim, tk in (("x", ax.set_xlim, ax.set_xticks), ("y", ax.set_ylim, ax.set_yticks)):
        if which in ("both", ax_set):
            (ax.set_xscale if ax_set == "x" else ax.set_yscale)("logit")
            lim(LO, 1 - LO); tk(ticks)
            (ax.set_xticklabels if ax_set == "x" else ax.set_yticklabels)(labels)
            (ax.xaxis if ax_set == "x" else ax.yaxis).set_minor_formatter(matplotlib.ticker.NullFormatter())

def fig_reliability(setting, name):
    dss = [d for d in DS_DONE if ((REL.dataset == d) & (REL.setting == setting)).any()]
    if not dss:
        print("no data"); return None
    fig, axes = panel_grid(len(dss) + 1, 3, L.WIDTH_2COL, 2.45)
    for i_, (ax, ds) in enumerate(zip(axes, dss)):
        ax.plot([LO, 1 - LO], [LO, 1 - LO], color="black", lw=1.0, ls=(0, (4, 2)), zorder=1)
        for m, reg in SER4:
            x, y = pooled_rel(ds, setting, setting, m, reg)
            if len(x):
                ax.plot(x, y, **L.series_style(m, reg), zorder=3)
        logit_axis(ax)
        ax.set_title(letter(i_) + L.DATASET_NAMES.get(ds, ds))
        ax.set_xlabel("Predicted attack probability"); ax.set_ylabel("Observed attack share")
    for ax in axes[len(dss):]:
        ax.axis("off")
    axes[len(dss)].legend(handles=L.legend_handles([(m, r, lab(m, r)) for m, r in SER4]), loc="center", title="Model (training rows)")
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    return save(fig, name)
print(fig_reliability("dedup", "fig1_reliability_dedup"))
""")
md(r"""
### Figure 2. Reliability of the attack probability, temporal split (later traffic)

As Figure 1, on the temporal split: models trained (and, for Figure 3, recalibrated) on the earlier period and tested on the later one.
""")
code(r"""
print(fig_reliability("temporal_forward", "fig2_reliability_temporal"))
""")

md(r"""
### Figure 3. Calibration error before and after recalibration

Binary task. Top-label ECE (%, log scale) on the test sample: (a) uncalibrated, (b) after temperature scaling, (c) after isotonic regression, both fitted on the calibration sample of the same scenario. *Cross-net.* = models trained and recalibrated on one NetFlow network and tested on the other two (mean over the two targets). Mean ± SD over seeds.
""")
code(r"""
def scen_rows(include_cross=True):
    out = []
    for ds in DS_DONE:
        for st in SETTINGS:
            if ((R4.dataset == ds) & (R4.setting == st) & (R4.task == "binary")).any():
                out.append((ds, st, "within"))
        if include_cross and ds in NF_AVAIL and ((R4.dataset == ds) & R4.scenario.str.startswith("cross:")).any():
            out.append((ds, "dedup", "cross"))
    return out
def row_label(ds, st, sc):
    return f"{L.DATASET_SHORT.get(ds, ds)} · {SCN['cross' if sc == 'cross' else st]}"

def fig_ece(name="fig3_ece_recalibration", metric="ece"):
    rws = scen_rows()
    if not rws:
        print("no data"); return None
    fig, axes = plt.subplots(1, 3, figsize=(L.WIDTH_2COL, 0.36 * len(rws) + 1.45), sharey=True)
    for ax, meth, ttl in zip(axes, RECAL, ["(a) Uncalibrated", "(b) Temperature scaling", "(c) Isotonic regression"]):
        def g(m, reg, i, meth=meth):
            ds, st, sc = rws[i]
            mu, sd, n = msd(ds, st, "binary", sc, m, reg, "calib", meth, -1.0, metric)
            return max(mu * 100, 1e-3) if np.isfinite(mu) else np.nan, sd * 100
        dot_rows(ax, [row_label(*x) for x in rws], g, SER6, "ECE (%, log scale)")
        ax.set_xscale("log"); ax.set_title(ttl)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for yb in [i - 0.5 for i in range(1, len(rws)) if rws[i][0] != rws[i - 1][0]]:
            ax.axhline(yb, color="#7F7F7F", lw=0.8, gid="guide")
    handles = L.legend_handles([(m, r, lab(m, r)) for m, r in SER6])
    for h in handles: h.set_linestyle("none")
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.0), frameon=True)
    return save(fig, name)
print(fig_ece())
""")

md(r"""
### Figure 4. Conformal coverage within a dataset and under temporal shift

Binary task, 1 − α = 95 % (dashed line). (a) Split conformal, marginal coverage. (b) Weighted conformal (density ratios from the domain classifier), marginal coverage. (c) Mondrian conformal, coverage of the attack class (= share of attacks whose set contains "attack"; 1 − this = guaranteed miss rate). (d) Mondrian conformal, mean set size (1 = decisive, 2 = "don't know"). Mean ± SD over seeds.
""")
code(r"""
def fig_coverage(name="fig4_conformal_coverage"):
    rws = scen_rows(include_cross=False)
    if not rws:
        print("no data"); return None
    panels = [("split_lac", "coverage", "(a) Split", "Marginal coverage (%)", 100),
              ("weighted_lac", "coverage", "(b) Weighted", "Marginal coverage (%)", 100),
              ("mondrian_lac", "attack_coverage", "(c) Mondrian", "Attack coverage (%)", 100),
              ("mondrian_lac", "set_size", "(d) Mondrian", "Mean set size", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(L.WIDTH_2COL, 0.36 * len(rws) + 1.5), sharey=True)
    for ax, (meth, met, ttl, xl, sc_) in zip(axes, panels):
        def g(m, reg, i, meth=meth, met=met, sc_=sc_):
            ds, st, sc = rws[i]
            mu, sd, n = msd(ds, st, "binary", sc, m, reg, "conformal", meth, MAIN_ALPHA, met)
            return mu * sc_, sd * sc_
        dot_rows(ax, [row_label(*x) for x in rws], g, SER6, xl, ref=NOMINAL if sc_ == 100 else None)
        ax.set_title(ttl)
        lo = np.nanmin([g(m, r, i)[0] for m, r in SER6 for i in range(len(rws))] + [NOMINAL if sc_ == 100 else 1])
        if sc_ == 100:
            ax.set_xlim(max(0, lo - 3), 100.8)
        for yb in [i - 0.5 for i in range(1, len(rws)) if rws[i][0] != rws[i - 1][0]]:
            ax.axhline(yb, color="#7F7F7F", lw=0.8, gid="guide")
    handles = L.legend_handles([(m, r, lab(m, r)) for m, r in SER6])
    for h in handles: h.set_linestyle("none")
    fig.tight_layout(w_pad=0.8)
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.0), frameon=True)
    return save(fig, name)
print(fig_coverage())
""")

md(r"""
### Figure 5. Conformal coverage across networks (NetFlow v3 stress test)

Rows of each matrix = training (and calibration) network, columns = test network; the diagonal is the network's own deduplicated test part. Top: split conformal, marginal coverage. Middle: weighted conformal, marginal coverage. Bottom: Mondrian conformal, attack-class coverage. Values: %, mean over seeds, at 1 − α = 95 %. Weighted conformal is uninformative where marked: ‡ = more than 10 % of test flows get the full set; § = less than 5 % of the effective calibration sample is retained after reweighting.
""")
code(r"""
def fig_cross_cov(name="fig5_cross_network_coverage"):
    from matplotlib.colors import Normalize
    nf = [d for d in NF_AVAIL if d in DS_DONE]
    if len(nf) < 2 or not R4.scenario.str.startswith("cross:").any():
        print("no cross-network results"); return None
    rows_ = [("split_lac", "coverage", "Split, marginal"), ("weighted_lac", "coverage", "Weighted, marginal"),
             ("mondrian_lac", "attack_coverage", "Mondrian, attack")]
    cmap = plt.get_cmap("Blues"); norm = Normalize(0, 100)
    fig, axes = plt.subplots(len(rows_), len(SER4), figsize=(L.WIDTH_2COL, 1.95 * len(rows_) + 0.6), squeeze=False)
    im = None
    for r_, (meth, met, rname) in enumerate(rows_):
        for c_, (m, reg) in enumerate(SER4):
            ax = axes[r_, c_]
            M = np.full((len(nf), len(nf)), np.nan)
            for i, a in enumerate(nf):
                for j, b in enumerate(nf):
                    M[i, j] = msd(a, "dedup", "binary", "within" if a == b else f"cross:{b}", m, reg, "conformal", meth, MAIN_ALPHA, met)[0] * 100
            im = ax.imshow(M, cmap=cmap, norm=norm)
            for i in range(len(nf)):
                for j in range(len(nf)):
                    if np.isfinite(M[i, j]):
                        mk = weighted_mark(nf[i], "dedup", f"cross:{nf[j]}", m, reg, MAIN_ALPHA) if (meth == "weighted_lac" and i != j) else ""
                        ax.text(j, i, f"{M[i, j]:.1f}" + mk, ha="center", va="center", fontsize=8 if len(mk) < 2 else 7,
                                color=L.text_color_on(cmap, norm, M[i, j]), fontweight="bold" if i == j else "normal")
            short = [L.DATASET_SHORT[d] for d in nf]
            ax.set_xticks(range(len(nf)))
            ax.set_xticklabels(short if r_ == len(rows_) - 1 else [""] * len(nf), rotation=30, ha="right", rotation_mode="anchor", fontsize=8)
            ax.set_yticks(range(len(nf))); ax.set_yticklabels(short if c_ == 0 else [""] * len(nf), fontsize=8)
            ax.grid(False)
            for sp_ in ax.spines.values():
                sp_.set_visible(True); sp_.set_linewidth(1.0)
            if r_ == 0:
                ax.set_title(lab(m, reg), fontsize=8.5)
            if c_ == 0:
                ax.set_ylabel(f"{rname}\nTrained on", fontsize=8.5)
    fig.supxlabel("Tested on", fontsize=9, y=0.0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.015)
    cb.set_label("Coverage (%)"); cb.outline.set_linewidth(1.0)
    return save(fig, name)
print(fig_cross_cov())
""")

md(r"""
### Figure 6. Attack coverage per family on the temporal split

Mondrian conformal at 1 − α = 95 %, binary task: share of each attack family's test flows whose prediction set contains "attack" (dashed line = the 95 % that holds on average over the attack mix of the calibration period). † = family never seen in training. Benign-labelled families (Attempted in the corrected CIC-IDS2017) are not shown. Mean ± SD over seeds.
""")
code(r"""
def fig_family_cov(name="fig6_temporal_family_coverage"):
    sub = F4[(F4.setting == "temporal_forward") & (F4.task == "binary") & (F4.scenario == "temporal_forward") &
             (F4.block == "conformal") & (F4.method == "mondrian_lac") & (F4.alpha == MAIN_ALPHA) & (F4.is_attack == 1)]
    dss = [d for d in DS_DONE if d in set(sub.dataset)]
    if not dss:
        print("no data"); return None
    fig, axes = plt.subplots(len(dss), 1, figsize=(L.WIDTH_2COL, 1.75 * len(dss) + 0.5), squeeze=False)
    for ax, ds in zip(axes[:, 0], dss):
        s = sub[sub.dataset == ds]
        classes = sorted(s["family"].unique(), key=lambda c: (c.startswith("rare"), c))
        unseen = set(NOVEL[(NOVEL.dataset == ds) & (~NOVEL.seen_in_train.astype(bool))].test_family) if len(NOVEL) else set()
        dx = np.linspace(-0.27, 0.27, len(SER4))
        for k, (m, reg) in enumerate(SER4):
            g = s[(s.model == m) & (s.regime == reg)].groupby("family").value.agg(["mean", "std"])
            mu = np.array([g["mean"].get(c, np.nan) for c in classes]) * 100
            sd = np.array([g["std"].get(c, np.nan) for c in classes]) * 100
            st_ = L.series_style(m, reg); st_["linestyle"] = "none"
            ax.errorbar(np.arange(len(classes)) + dx[k], mu, yerr=L.clipped_err(mu, sd, 0, 100), capsize=2, elinewidth=1.1,
                        label=lab(m, reg), **st_)
        ax.axhline(NOMINAL, color="black", lw=1.0, ls=(0, (4, 2)))
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([(c.replace("_", " ") + (" †" if c in unseen else "")) for c in classes], rotation=25, ha="right",
                           rotation_mode="anchor", fontsize=8)
        ax.set_ylim(-5, 105); ax.set_ylabel("Attack coverage (%)"); ax.set_title(letter(dss.index(ds)) + L.DATASET_NAMES.get(ds, ds))
        ax.set_xlim(-0.6, len(classes) - 0.4); ax.grid(axis="x", visible=False)
        for xb in np.arange(len(classes) - 1) + 0.5:
            ax.axvline(xb, color="#BDBDBD", lw=0.6, zorder=0, gid="guide")
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=4, frameon=True)
    fig.tight_layout(h_pad=0.8)
    return save(fig, name)
print(fig_family_cov())
""")

md(r"""
### Figure 7. Prediction sets for the attack-family task (deduplicated split)

Rows: dataset × method (split LAC, APS, Mondrian LAC) at 1 − α = 95 %. (a) Marginal coverage; (b) coverage of the worst-covered family with at least 30 test rows (what Mondrian protects); (c) mean set size (number of families in the set). Mean ± SD over seeds.
""")
code(r"""
def fig_family_sets(name="fig7_family_task_sets"):
    meths = [("split_lac", "Split"), ("aps", "APS"), ("mondrian_lac", "Mondrian")]
    rws = [(ds, mth, mn) for ds in DS_DONE for mth, mn in meths
           if ((R4.dataset == ds) & (R4.task == "family") & (R4.method == mth)).any()]
    if not rws:
        print("no data"); return None
    panels = [("coverage", "(a) Marginal coverage", "Coverage (%)", 100), ("worst_class_coverage", "(b) Worst family", "Coverage (%)", 100),
              ("set_size", "(c) Set size", "Mean set size", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(L.WIDTH_2COL, 0.33 * len(rws) + 1.5), sharey=True)
    for ax, (met, ttl, xl, sc_) in zip(axes, panels):
        def g(m, reg, i, met=met, sc_=sc_):
            ds, mth, _ = rws[i]
            mu, sd, n = msd(ds, "dedup", "family", "within", m, reg, "conformal", mth, MAIN_ALPHA, met)
            return mu * sc_, sd * sc_
        dot_rows(ax, [f"{L.DATASET_SHORT.get(ds, ds)} · {mn}" for ds, _, mn in rws], g, SER6, xl, ref=NOMINAL if sc_ == 100 else None)
        ax.set_title(ttl)
        if sc_ == 100:
            lo = np.nanmin([g(m, r, i)[0] for m, r in SER6 for i in range(len(rws))] + [NOMINAL])
            ax.set_xlim(max(0, lo - 3), 100.8)
        for yb in [i - 0.5 for i in range(1, len(rws)) if rws[i][0] != rws[i - 1][0]]:
            ax.axhline(yb, color="#7F7F7F", lw=0.8, gid="guide")
    handles = L.legend_handles([(m, r, lab(m, r)) for m, r in SER6])
    for h in handles: h.set_linestyle("none")
    fig.tight_layout(w_pad=0.8)
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.0), frameon=True)
    return save(fig, name)
print(fig_family_sets())
""")

md(r"""
### Figure 8. Risk–coverage curves on the temporal split (selective prediction)

Binary task. Flows are accepted from the most to the least confident (confidence = larger class probability); y = error rate among the accepted flows, x = share of flows accepted. A curve that falls steeply to the left means the model's confidence separates its errors from its correct decisions. Mean over seeds.
""")
code(r"""
def fig_rc(setting="temporal_forward", name="fig8_risk_coverage"):
    sub = CURVES[(CURVES.setting == setting) & (CURVES.task == "binary") & (CURVES.scenario == setting)] if len(CURVES) else CURVES
    dss = [d for d in DS_DONE if len(sub) and d in set(sub.dataset)]
    if not dss:
        print("no data"); return None
    fig, axes = panel_grid(len(dss) + 1, 3, L.WIDTH_2COL, 2.3)
    x = C.COV_GRID * 100
    for i_, (ax, ds) in enumerate(zip(axes, dss)):
        for m, reg in SER4:
            s = sub[(sub.dataset == ds) & (sub.model == m) & (sub.regime == reg)]
            if len(s):
                y = np.mean(np.vstack(s.risk.to_numpy()), 0) * 100
                st_ = L.series_style(m, reg)
                ax.plot(x, y, color=st_["color"], linestyle=st_["linestyle"], linewidth=st_["linewidth"])
                ax.plot(x[9::15], y[9::15], linestyle="none", **{k: v for k, v in st_.items() if k not in ("linestyle", "linewidth")})
        ax.set_xlim(0, 101); ax.set_ylim(bottom=0)
        ax.set_title(letter(i_) + L.DATASET_NAMES.get(ds, ds)); ax.set_xlabel("Flows accepted (%)"); ax.set_ylabel("Error among accepted (%)")
    for ax in axes[len(dss):]:
        ax.axis("off")
    axes[len(dss)].legend(handles=L.legend_handles([(m, r, lab(m, r)) for m, r in SER4]), loc="center", title="Model (training rows)")
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    return save(fig, name)
print(fig_rc())
""")

md(r"""
### Figure 9. Missed attacks at a fixed analyst workload (temporal split)

Binary task. The analyst reviews the given share of flows, least confident first; every other flow is decided by the model at threshold 0.5. y = share of all attacks that are neither reviewed nor flagged. 0 % workload is the model alone. Mean ± SD over seeds.
""")
code(r"""
def fig_workload(setting="temporal_forward", name="fig9_workload_missed"):
    dss = [d for d in DS_DONE if ((R4.dataset == d) & (R4.setting == setting) & (R4.method == "workload")).any()]
    if not dss:
        print("no data"); return None
    fig, axes = panel_grid(len(dss) + 1, 3, L.WIDTH_2COL, 2.3)
    xs = [k * 100 for k in WORKLOADS]
    for i_, (ax, ds) in enumerate(zip(axes, dss)):
        for m, reg in SER4:
            v = [msd(ds, setting, "binary", "within", m, reg, "selective", "workload", k, "missed_attack_share") for k in WORKLOADS]
            mu = np.array([a[0] for a in v]) * 100; sd = np.array([a[1] for a in v]) * 100
            ax.errorbar(xs, mu, yerr=L.clipped_err(mu, sd, 0, 100), capsize=2, elinewidth=1.1, **L.series_style(m, reg))
        ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs]); ax.set_ylim(bottom=0)
        ax.set_title(letter(i_) + L.DATASET_NAMES.get(ds, ds)); ax.set_xlabel("Flows reviewed by analyst (%)"); ax.set_ylabel("Attacks missed (%)")
    for ax in axes[len(dss):]:
        ax.axis("off")
    axes[len(dss)].legend(handles=L.legend_handles([(m, r, lab(m, r)) for m, r in SER4]), loc="center", title="Model (training rows)")
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    return save(fig, name)
print(fig_workload())
""")

# =====================================================================================
md(r"""
## 11. Tables (CSV, LaTeX booktabs, Word)

Each table is written as `.csv` (UTF-8 with BOM so Excel shows ±), `.tex` (booktabs) and `.docx` (journal style), and appended to `nb04_all_tables.docx`. Percentages are mean ± SD over seeds; NLL and Brier are on their natural scale. Bold = best in the block (same dataset and scenario), decided on unrounded means, only where "best" is meaningful (lower calibration error, NLL, Brier, AURC). In coverage tables `*` marks a mean coverage more than 1 pp below the nominal level.
""")
code(r"""
DOC_T = L.new_docx("Notebook 04 tables" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""), landscape=True)
TABS = []
def emit(df, bold, stem, caption, note=None, landscape=True, group_col="Dataset"):
    if df is None or not len(df):
        print(f"{stem}: no data"); return
    if SMOKE_TEST:
        caption = "[SMOKE TEST, not results] " + caption
    L.export_table(df, TAB / stem, caption, bold=bold, note=note, group_col=group_col if group_col in df.columns else None,
                   docs=[DOC_T], landscape=landscape)
    tex = TAB / f"{stem}.tex"
    if tex.exists():   # marks that nb03_lib's LaTeX escaping does not map (pdflatex-safe)
        t_ = tex.read_text(encoding="utf-8")
        for a_, b_ in [("‡§", r"$^{\ddagger\S}$"), ("‡", r"$^\ddagger$"), ("§", r"$^\S$"), ("→", r"$\rightarrow$")]:
            t_ = t_.replace(a_, b_)
        tex.write_text(t_, encoding="utf-8")
    TABS.append(stem)
    L.show_table(df, caption, bold, note)
    DOC_T.save(TAB / "nb04_all_tables.docx")

def fmt(mu, sd, scale, digits):
    return L.fmt_pm(mu, sd, scale, digits)
def covfmt(mu, sd, nominal):
    s = L.fmt_pm(mu, sd, 100, 2)
    return s + ("*" if np.isfinite(mu) and mu < nominal - COVERAGE_TOL else "")
def bold_min(df, cols, block_cols, raw):
    # raw: same-shape frame of unrounded means; bold the minimum of each column within each block
    b = pd.DataFrame(False, index=df.index, columns=df.columns)
    for _, idx in df.groupby(block_cols).groups.items():
        for c in cols:
            v = raw.loc[idx, c].astype(float)
            if v.notna().any():
                b.loc[v.idxmin(), c] = True
    return b
def scen_label(st, sc):
    return L.SETTING_NAMES.get(st, st) if sc == "within" else ("Cross-network (mean)" if sc == "cross" else
                                                                f"→ {L.DATASET_SHORT.get(sc[6:], sc[6:])}")
NOTE_W = ("Horvitz–Thompson-weighted estimates for the full test part, from Notebook 03's class-stratified test sample; recalibration "
          "maps and conformal thresholds are fitted on the calibration sample of the same scenario only. Mean ± SD over seeds "
          "(temporal split: model variance only).")
print("table helpers ready")
""")

md("### Table 0. Evaluation design of this notebook")
code(r"""
t0_rows = []
for (ds, setting, sk), ev in EVROWS.items():
    if ds not in DS_DONE: continue
    lk = LEAKDF[(LEAKDF.dataset == ds) & (LEAKDF.setting == setting) & (LEAKDF.seed.astype(str) == str(sk))]
    t0_rows.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES.get(setting, setting), "Seed": str(sk),
                    "Calibration part": int(lk.n_cal.iloc[0]), "Calibration sample": len(ev["cal"][0]),
                    "Test part": int(lk.n_test.iloc[0]), "Test sample": len(ev["test"][0]),
                    "Domain rows (cal / test)": f"{int(lk.domain_rows_cal.iloc[0])} / {int(lk.domain_rows_test.iloc[0])}"})
t0 = pd.DataFrame(t0_rows)
if len(t0):
    agg = t0.groupby(["Dataset", "Scenario"], sort=False).agg(**{"Seeds": ("Seed", lambda s: len(s) if s.iloc[0] != "all" else 1),
        "Calibration part": ("Calibration part", "median"), "Calibration sample": ("Calibration sample", "median"),
        "Test part": ("Test part", "median"), "Test sample": ("Test sample", "median"),
        "Domain rows (cal / test)": ("Domain rows (cal / test)", "first")}).reset_index()
    for c in ["Calibration part", "Calibration sample", "Test part", "Test sample"]:
        agg[c] = agg[c].map(lambda v: f"{int(v):,}")
    emit(agg, None, "table0_design", "Table 0. Calibration and test rows per scenario (median over seeds).",
         "The calibration and test samples are those of Notebook 03 (class-stratified, Horvitz–Thompson weights); domain rows are "
         "unlabelled uniform rows of each part, disjoint from both samples, used only for the density-ratio classifier. "
         "The temporal split is one deterministic split, so its seeds share one sample.")
""")

md("### Table 1. Calibration of the binary detector, before and after recalibration")
code(r"""
def calib_table(task, settings, cols, ser=SER6):
    out, raw = [], []
    for ds in DS_DONE:
        for st in settings:
            for m, reg in ser:
                rec, rr = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES[st], "Model": lab(m, reg)}, {}
                ok = False
                for cname, (meth, met, scale, dig) in cols.items():
                    mu, sd, n = msd(ds, st, task, "within", m, reg, "calib", meth, -1.0, met)
                    rec[cname] = fmt(mu, sd, scale, dig); rr[cname] = mu; ok |= n > 0
                if ok:
                    out.append(rec); raw.append(rr)
    df = pd.DataFrame(out)
    return df, pd.DataFrame(raw, index=df.index)
COLS1 = {"ECE raw (%)": ("none", "ece", 100, 2), "ECE temp. (%)": ("temperature", "ece", 100, 2), "ECE iso. (%)": ("isotonic", "ece", 100, 2),
         "NLL raw": ("none", "nll", 1, 4), "NLL temp.": ("temperature", "nll", 1, 4), "NLL iso.": ("isotonic", "nll", 1, 4),
         "Brier raw": ("none", "brier", 1, 4), "Brier iso.": ("isotonic", "brier", 1, 4), "Temperature T": ("temperature", "T", 1, 2)}
df1, raw1 = calib_table("binary", SETTINGS, COLS1)
if len(df1):
    emit(df1, bold_min(df1, [c for c in COLS1 if c != "Temperature T"], ["Dataset", "Scenario"], raw1), "table1_calibration_binary",
         "Table 1. Calibration of the binary detector (benign vs attack): top-label ECE, NLL and Brier score, uncalibrated and after "
         "temperature scaling or isotonic regression.",
         NOTE_W + " T > 1: the model was over-confident on the calibration sample.")
""")

md("### Table 2. Calibration of the attack-family classifier (deduplicated split)")
code(r"""
COLS2 = {"ECE raw (%)": ("none", "ece", 100, 2), "ECE temp. (%)": ("temperature", "ece", 100, 2), "ECE iso. (%)": ("isotonic", "ece", 100, 2),
         "Classwise ECE raw (%)": ("none", "ece_classwise", 100, 3), "Classwise ECE iso. (%)": ("isotonic", "ece_classwise", 100, 3),
         "NLL raw": ("none", "nll", 1, 4), "NLL temp.": ("temperature", "nll", 1, 4), "NLL iso.": ("isotonic", "nll", 1, 4),
         "Temperature T": ("temperature", "T", 1, 2)}
df2, raw2 = calib_table("family", ["dedup"], COLS2)
if len(df2):
    emit(df2.drop(columns=["Scenario"]), bold_min(df2, [c for c in COLS2 if c != "Temperature T"], ["Dataset"], raw2).drop(columns=["Scenario"]),
         "table2_calibration_family", "Table 2. Calibration of the attack-family classifier on the deduplicated split.",
         NOTE_W + " Classwise ECE averages the ECE of each family's probability over the families present in the test sample.")
""")

md("### Table 3. Calibration across networks (NetFlow v3 stress test)")
code(r"""
out, raw = [], []
for src in NF_AVAIL:
    for tgt in NF_AVAIL:
        if tgt == src: continue
        for m, reg in SER4:
            rec, rr = {"Dataset": f"{L.DATASET_SHORT[src]} → {L.DATASET_SHORT[tgt]}", "Model": lab(m, reg)}, {}
            ok = False
            for cname, (meth, met, scale, dig) in {k: v for k, v in COLS1.items() if k not in ("Temperature T",)}.items():
                mu, sd, n = msd(src, "dedup", "binary", f"cross:{tgt}", m, reg, "calib", meth, -1.0, met)
                rec[cname] = fmt(mu, sd, scale, dig); rr[cname] = mu; ok |= n > 0
            if ok: out.append(rec); raw.append(rr)
df3 = pd.DataFrame(out)
if len(df3):
    raw3 = pd.DataFrame(raw, index=df3.index)
    emit(df3, bold_min(df3, [c for c in df3.columns if c not in ("Dataset", "Model")], ["Dataset"], raw3), "table3_calibration_cross",
         "Table 3. Calibration when a NetFlow model is tested on another network (binary task).",
         NOTE_W + " Recalibration is fitted on the source network's calibration sample: nothing from the target network is used.")
""")

md("### Table 4. Conformal prediction sets for the binary detector (1 − α = 95 %)")
code(r"""
def conf_row(ds, st, task, sc, m, reg, a):
    nominal = 1 - a
    g = lambda meth, met: msd(ds, st, task, sc, m, reg, "conformal", meth, a, met)
    wcov = covfmt(*g("weighted_lac", "coverage")[:2], nominal)
    wcov += weighted_mark(ds, st, sc, m, reg, a)
    rec = {"Split coverage (%)": covfmt(*g("split_lac", "coverage")[:2], nominal),
           "Split set size": fmt(*g("split_lac", "set_size")[:2], 1, 3),
           "Weighted coverage (%)": wcov,
           "Mondrian attack cov. (%)": covfmt(*g("mondrian_lac", "attack_coverage")[:2], nominal),
           "Mondrian benign cov. (%)": covfmt(*g("mondrian_lac", "benign_coverage")[:2], nominal),
           "Mondrian set size": fmt(*g("mondrian_lac", "set_size")[:2], 1, 3),
           "Empty sets (%)": fmt(*g("mondrian_lac", "empty_rate")[:2], 100, 2),
           "Both labels (%)": fmt(*g("mondrian_lac", "both_rate")[:2], 100, 2)}
    return rec, g("split_lac", "coverage")[2] > 0
out = []
for ds in DS_DONE:
    for st in SETTINGS:
        for m, reg in SER6:
            rec, ok = conf_row(ds, st, "binary", "within", m, reg, MAIN_ALPHA)
            if ok:
                out.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES[st], "Model": lab(m, reg), **rec})
df4 = pd.DataFrame(out)
emit(df4, None, "table4_conformal_binary",
     "Table 4. Conformal prediction sets for the binary detector at 1 − α = 95 %: split (marginal), weighted (covariate shift) and "
     "Mondrian (class-conditional) conformal.",
     NOTE_W + " Set size 1 = a decision, 2 = both labels ('don't know'), 0 = empty set. Empty sets and both-label sets are reported "
     "separately for Mondrian conformal: an empty set arises when the model's error rate is below α (the set is emptied to spend the "
     "unused error budget) and is not an analyst case in the usual sense; both-label sets are genuine 'don't know' cases. "
     "* = mean coverage more than 1 pp below 95 %. Weighted conformal uninformative where marked: ‡ = more than "
     f"{WEIGHTED_UNINFORMATIVE*100:g} % of test flows get the full set (part of its coverage comes from full sets); § = the reweighted "
     f"calibration sample keeps less than {ESS_MIN_RETAINED*100:g} % of its effective sample size (Table 9).")
""")

md("### Table 5. Conformal risk control of the attack-miss rate")
code(r"""
out = []
for ds in DS_DONE:
    scs = [(st, "within") for st in SETTINGS] + ([("dedup", f"cross:{t}") for t in NF_AVAIL if t != ds] if ds in NF_AVAIL else [])
    for st, sc in scs:
        for m, reg in SER4:
            rec = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": scen_label(st, sc), "Model": lab(m, reg)}
            ok = False
            for a in CRC_ALPHAS:
                mu, sd, n = msd(ds, st, "binary", sc, m, reg, "crc", "crc_fnr", a, "miss_rate"); ok |= n > 0
                rec[f"Missed, target {a*100:g} % (%)"] = fmt(mu, sd, 100, 2) + ("*" if np.isfinite(mu) and mu > a + COVERAGE_TOL else "")
                rec[f"FPR at that threshold (%) [{a*100:g}]"] = fmt(*msd(ds, st, "binary", sc, m, reg, "crc", "crc_fnr", a, "fpr")[:2], 100, 2)
            if ok: out.append(rec)
df5 = pd.DataFrame(out)
emit(df5, None, "table5_crc_attack_miss",
     "Table 5. Conformal risk control of the attack-miss rate: realised share of missed attacks on the test part, and the false-positive "
     "rate the guarantee costs.",
     NOTE_W + " The alert threshold is the largest one whose corrected miss rate on the calibration attacks is at most the target. "
              "* = realised miss rate more than 1 pp above the target. '→ X' = tested on network X.")
""")

md("### Table 6. Attack coverage per family on the temporal split")
code(r"""
sub = F4[(F4.setting == "temporal_forward") & (F4.task == "binary") & (F4.scenario == "temporal_forward") & (F4.block == "conformal") &
         (F4.method == "mondrian_lac") & (F4.alpha == MAIN_ALPHA) & (F4.is_attack == 1)]
out = []
for ds in [d for d in DS_DONE if d in set(sub.dataset)]:
    s = sub[sub.dataset == ds]
    unseen = set(NOVEL[(NOVEL.dataset == ds) & (~NOVEL.seen_in_train.astype(bool))].test_family) if len(NOVEL) else set()
    for c in sorted(s["family"].unique(), key=lambda c: (c.startswith("rare"), c)):
        rec = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Family": c, "Seen in training": "no †" if c in unseen else ("–" if c.startswith("rare") else "yes"),
               "Test rows": f"{int(s[s.family == c].n_test.max()):,}"}
        for m, reg in SER4:
            v = s[(s.family == c) & (s.model == m) & (s.regime == reg)].value
            rec[lab(m, reg)] = fmt(v.mean(), v.std() if len(v) > 1 else np.nan, 100, 1) if len(v) else "–"
        out.append(rec)
emit(pd.DataFrame(out), None, "table6_temporal_family_coverage",
     "Table 6. Attack coverage (%) per family on the temporal split, Mondrian conformal at 1 − α = 95 % (binary task).",
     NOTE_W + " † = family absent from the training period. Coverage = share of the family's test flows whose set contains 'attack'. "
              f"Families with fewer than {MIN_TEST_ROWS_PER_CLASS} test rows are pooled.")
""")

md("### Table 7. Prediction sets for the attack-family task (deduplicated split)")
code(r"""
out = []
MN = {"split_lac": "Split (LAC)", "aps": "APS", "mondrian_lac": "Mondrian (LAC, rare pooled)"}
def pooled_cov(g):
    mu, sd, n = g("pooled_coverage")
    if n == 0:
        return "–"
    rows = g("pooled_test_rows")[0]
    fb = g("fallback_marginal")[0]
    return fmt(mu, sd, 100, 1) + f" ({rows:,.0f} rows)" + (" [marginal]" if np.isfinite(fb) and fb > 0 else "")
for ds in DS_DONE:
    for mth in ["split_lac", "aps", "mondrian_lac"]:
        for m, reg in SER6:
            g = lambda met: msd(ds, "dedup", "family", "within", m, reg, "conformal", mth, MAIN_ALPHA, met)
            if g("coverage")[2] == 0: continue
            out.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Method": MN[mth], "Model": lab(m, reg),
                        "Coverage (%)": covfmt(*g("coverage")[:2], 1 - MAIN_ALPHA),
                        "Worst-family coverage (%)": fmt(*g("worst_class_coverage")[:2], 100, 2),
                        "Families below 95 %": f"{fmt(*g('n_classes_below')[:2], 1, 1)} of {g('n_classes_eligible')[0]:.0f}",
                        "Mean set size": fmt(*g("set_size")[:2], 1, 3), "Singleton share (%)": fmt(*g("singleton_rate")[:2], 100, 1),
                        "Empty share (%)": fmt(*g("empty_rate")[:2], 100, 2),
                        "Families pooled": fmt(*g("n_pooled")[:2], 1, 1) if mth == "mondrian_lac" else "–",
                        "Pooled families coverage (%)": pooled_cov(g) if mth == "mondrian_lac" else "–"})
df7 = pd.DataFrame(out)
if len(df7):
    raw7 = df7["Mean set size"].str.split(" ").str[0].astype(float)
    b7 = pd.DataFrame(False, index=df7.index, columns=df7.columns)
    for _, idx in df7.groupby(["Dataset", "Method"]).groups.items():
        b7.loc[raw7.loc[idx].idxmin(), "Mean set size"] = True
    emit(df7, b7, "table7_family_task_sets", "Table 7. Conformal prediction sets for the attack-family task on the deduplicated split (1 − α = 95 %).",
         NOTE_W + f" Worst-family coverage = lowest coverage over the families with at least {MIN_TEST_ROWS_PER_CLASS} rows in the test part "
                  "(the minimum of several noisy estimates, so it is biased downwards and is not flagged). Families below 95 % = number of "
                  "those families whose coverage is significantly below 95 % (one-sided 95 % Clopper–Pearson upper bound below 0.95), "
                  "mean ± SD over seeds, of the number of eligible families. Mondrian: a family with too few calibration rows to reach 95 % "
                  "(about 19) shares one threshold with the other such families (Families pooled; clustered conformal, Ding et al. 2023), so "
                  "its guarantee holds on average over the pooled families (Pooled families coverage = coverage of the test flows of those families, with their number of rows in the test part; [marginal] = in at least one seed the pool was still too small and the marginal threshold was used, so no family-level guarantee applies); the strict version, which puts such families in every set, is in "
                  "results_summary.csv as mondrian_lac_strict. Bold = smallest mean set size within dataset and method (meaningful only "
                  "where coverage holds). * = coverage more than 1 pp below 95 %.")
""")

md("### Table 8. Conformal prediction across networks (NetFlow v3 stress test)")
code(r"""
out = []
for src in NF_AVAIL:
    for tgt in NF_AVAIL:
        if tgt == src: continue
        dinf = DOMINFO[(DOMINFO.get("kind", pd.Series(dtype=str)) == "cross") & (DOMINFO.dataset == src) & (DOMINFO.setting == f"cross:{tgt}")] if len(DOMINFO) else pd.DataFrame()
        for m, reg in SER4:
            rec, ok = conf_row(src, "dedup", "binary", f"cross:{tgt}", m, reg, MAIN_ALPHA)
            if not ok: continue
            q = msd(src, "dedup", "binary", f"cross:{tgt}", m, reg, "conformal", "weighted_lac", MAIN_ALPHA, "q_inf_share")
            for k_ in ("Split set size", "Mondrian benign cov. (%)", "Mondrian set size"):   # in results_summary.csv; dropped for width
                rec.pop(k_, None)
            rec = {"Dataset": f"{L.DATASET_SHORT[src]} → {L.DATASET_SHORT[tgt]}", "Model": lab(m, reg), **rec,
                   "Infinite threshold (%)": fmt(q[0], q[1], 100, 1),
                   "Domain AUC": fmt(dinf.domain_auc.mean(), dinf.domain_auc.std(), 1, 3) if len(dinf) else "–",
                   "ESS retained (%)": med_range(dinf.ess_ratio, 100, 1) if len(dinf) else "–"}
            out.append(rec)
emit(pd.DataFrame(out), None, "table8_cross_network_conformal",
     "Table 8. Conformal prediction sets when a NetFlow model and its calibration are transferred to another network (1 − α = 95 %).",
     NOTE_W + " Infinite threshold = share of test flows for which weighted conformal returns the full set (the reweighted calibration "
              "sample cannot support the guarantee). ESS retained = Kish effective sample size of the shift-reweighted calibration sample, as a "
              "share of the effective sample size under the sampling weights alone; median [range] over seeds. "
              "* = coverage more than 1 pp below 95 %. Weighted conformal uninformative where marked (its coverage comes from full sets, "
              f"not from a valid reweighting, and should not be read as the guarantee holding): ‡ = more than {WEIGHTED_UNINFORMATIVE*100:g} % "
              f"of test flows get the full set; § = less than {ESS_MIN_RETAINED*100:g} % of the effective sample size retained.")
""")

md("### Table 9. How strongly the inputs shift: domain-classifier diagnostics")
code(r"""
if len(DOMINFO):
    out = []
    D_ = DOMINFO.copy()
    for (ds, st), g in D_.groupby(["dataset", "setting"], sort=False):
        out.append({"Dataset": L.DATASET_SHORT.get(ds, ds),
                    "Scenario": L.SETTING_NAMES.get(st, f"→ {L.DATASET_SHORT.get(st[6:], st[6:])}" if st.startswith("cross:") else st),
                    "Domain AUC": fmt(g.domain_auc.mean(), g.domain_auc.std() if len(g) > 1 else np.nan, 1, 3),
                    "ESS retained (%)": med_range(g.ess_ratio, 100, 1),
                    "Median r(x), test": fmt(g.r_test_median.mean(), np.nan, 1, 3),
                    "Rows per side": f"{int(g.n_source.median()):,} / {int(g.n_target.median()):,}", "Fits": len(g)})
    df9 = pd.DataFrame(out)
    order_ = {d: i for i, d in enumerate(L.DATASET_SHORT.get(d, d) for d in DS_DONE)}
    sc_order = {L.SETTING_NAMES.get("dedup"): 0, L.SETTING_NAMES.get("temporal_forward"): 1}
    df9["_d"] = df9.Dataset.map(order_); df9["_s"] = df9.Scenario.map(lambda x: sc_order.get(x, 2))
    df9 = df9.sort_values(["_d", "_s", "Scenario"], kind="stable").drop(columns=["_d", "_s"]).reset_index(drop=True)
    emit(df9, None, "table9_shift_diagnostics",
         "Table 9. Input shift between calibration and test rows, measured by a domain classifier (LightGBM, held-out AUC).",
         "AUC 0.5 = calibration and test inputs indistinguishable (the deduplicated split is the control); AUC near 1 = the weighted "
         "conformal guarantee rests on very few calibration rows (low ESS retained = Kish effective sample size after reweighting, relative "
         "to the sampling weights alone; median [range] over seeds). ESS retained can exceed 100 % when the shift weights partly undo the "
         "class-stratification weights (rows that the stratified sample over-represents are down-weighted by the shift). Unlabelled rows "
         "only; evaluation rows excluded from fitting.")
else:
    print("no domain classifiers (RUN_WEIGHTED = False or failed)")
""")

md("### Table 10. Selective prediction: AURC and missed attacks at a fixed analyst workload")
code(r"""
out, raw = [], []
for ds in DS_DONE:
    for st in SETTINGS:
        for m, reg in SER6:
            mu, sd, n = msd(ds, st, "binary", "within", m, reg, "selective", "msp", -1.0, "aurc")
            if n == 0: continue
            rec = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES[st], "Model": lab(m, reg), "AURC (%)": fmt(mu, sd, 100, 3)}
            rr = {"AURC (%)": mu}
            for k in WORKLOADS:
                v = msd(ds, st, "binary", "within", m, reg, "selective", "workload", k, "missed_attack_share")
                rec[f"Missed, {k*100:g} % reviewed (%)"] = fmt(v[0], v[1], 100, 2); rr[f"Missed, {k*100:g} % reviewed (%)"] = v[0]
            v = msd(ds, st, "binary", "within", m, reg, "selective", "workload", 0.05, "false_alert_share")
            rec["False alerts, 5 % reviewed (%)"] = fmt(v[0], v[1], 100, 2); rr["False alerts, 5 % reviewed (%)"] = v[0]
            out.append(rec); raw.append(rr)
df10 = pd.DataFrame(out)
if len(df10):
    raw10 = pd.DataFrame(raw, index=df10.index)
    emit(df10, bold_min(df10, list(raw10.columns), ["Dataset", "Scenario"], raw10), "table10_selective_prediction",
         "Table 10. Selective prediction (binary task): area under the risk–coverage curve, and the share of attacks missed when an "
         "analyst reviews the least-confident flows.",
         NOTE_W + " Confidence = larger class probability; flows not reviewed are decided at threshold 0.5. Missed = attacks neither "
                  "reviewed nor flagged, as a share of all attacks. False alerts = benign flows flagged and not reviewed, as a share of "
                  "benign flows.")
""")

md("### Table 11. Foundation models minus the best tree ensemble (paired by seed)")
code(r"""
from scipy import stats
PAIR = [("ECE raw (pp)", "calib", "none", -1.0, "ece", 100, "lower"),
        ("ECE temp. (pp)", "calib", "temperature", -1.0, "ece", 100, "lower"),
        ("NLL raw", "calib", "none", -1.0, "nll", 1, "lower"),
        ("|Split cov. − 95 %| (pp)", "conformal", "split_lac", MAIN_ALPHA, "coverage", 100, "gap"),
        ("Mondrian attack cov. (pp)", "conformal", "mondrian_lac", MAIN_ALPHA, "attack_coverage", 100, "higher"),
        ("Mondrian set size", "conformal", "mondrian_lac", MAIN_ALPHA, "set_size", 1, "lower"),
        ("AURC (pp)", "selective", "msp", -1.0, "aurc", 100, "lower")]
def holm(p):
    p = np.asarray(p, float); ok = np.isfinite(p); out = np.full(len(p), np.nan)
    idx = np.flatnonzero(ok); o = idx[np.argsort(p[idx])]; m = len(o); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); out[j] = run
    return out
recs = []
COMP = [(tfm, treg) for tfm in TFMS for treg in ["full", MAIN_N]]
def comp_name(tfm, treg):
    return f"{L.MODEL_NAMES[tfm]} vs trees ({'full data' if treg == 'full' else L._fmt_n(CONTEXT_SIZES[0]) + ' rows'})"
for ds in DS_DONE:
    for st in SETTINGS:
        for cname, block, meth, a, met, scale, direction in PAIR:
            rec = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES[st], "Metric": cname}
            any_ = False
            for tfm, treg in COMP:
                tr = (lambda v: (v - (1 - MAIN_ALPHA)).abs()) if direction == "gap" else (lambda v: v)
                A = tr(seedvals(ds, st, "binary", "within", tfm, MAIN_N, block, meth, a, met))
                best, best_score = None, None
                for t in TREES:
                    B = tr(seedvals(ds, st, "binary", "within", t, treg, block, meth, a, met))
                    if not len(B): continue
                    sc = B.mean() * (-1 if direction == "higher" else 1)   # better tree: lower error / higher coverage
                    if best is None or sc < best_score:
                        best, best_score = B, sc
                if best is None or not len(A):
                    rec[comp_name(tfm, treg)] = (np.nan, np.nan, np.nan); continue
                d = (A - best).dropna()
                mu, h, n = L.t_interval(d.to_numpy())
                p = float(stats.ttest_1samp(d, 0).pvalue) if n > 1 and d.std() > 0 else np.nan
                rec[comp_name(tfm, treg)] = (mu * scale, h * scale, p); any_ |= np.isfinite(mu)
            if any_: recs.append(rec)
df11 = pd.DataFrame(recs)
if len(df11):
    for cn in [comp_name(*c) for c in COMP]:
        hp = np.full(len(df11), np.nan)
        for metric_, idx in df11.groupby("Metric").groups.items():      # Holm within each metric and comparison
            hp[df11.index.get_indexer(idx)] = holm([df11.loc[i, cn][2] for i in idx])
        def f_(v, metric_, hpv):
            if not np.isfinite(v[0]): return "–"
            dg = 3 if ("NLL" in metric_ or "size" in metric_) else 2
            s_ = f"{v[0]:+.{dg}f}" + (f" [{v[0]-v[1]:+.{dg}f}, {v[0]+v[1]:+.{dg}f}]" if np.isfinite(v[1]) else "")
            return s_ + ("†" if np.isfinite(hpv) and hpv < 0.05 else "")
        df11[cn] = [f_(v, m_, hp[i]) for i, (v, m_) in enumerate(zip(df11[cn], df11["Metric"]))]
    emit(df11, None, "table11_paired_differences",
         "Table 11. Paired differences, foundation model minus the better tree ensemble (binary task, 1 − α = 95 %).",
         "Per seed, the foundation model (TabPFN or TabICL, trained on the shared context) minus the tree ensemble (XGBoost or LightGBM, "
         "full data or the same context) with the better mean value, which favours the trees; mean and 95 % t-interval over seeds. For "
         "ECE, NLL, the coverage gap |coverage − 95 %|, set size and AURC a negative value favours the foundation model; for attack "
         "coverage a positive value does. † = paired t-test significant at 5 % after Holm correction over the rows of the same metric "
         "and column. Temporal seeds vary only the models, so their intervals understate split variance.")
""")

md("### Table 12 (supplementary). Conformal sets at every level α")
code(r"""
out = []
for ds in DS_DONE:
    for st in SETTINGS:
        for m, reg in SER6:
            for a in ALPHAS:
                rec, ok = conf_row(ds, st, "binary", "within", m, reg, a)
                if ok:
                    out.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Scenario": L.SETTING_NAMES[st], "Model": lab(m, reg),
                                "1 − α (%)": f"{(1-a)*100:g}", **rec})
emit(pd.DataFrame(out), None, "table12_conformal_all_levels",
     "Table 12. Conformal prediction sets for the binary detector at 1 − α = 99 %, 95 % and 90 % (supplementary).",
     NOTE_W + " * = mean coverage more than 1 pp below the nominal level of the row.")
""")

md("### Table 13 (supplementary). Method self-tests on synthetic data")
code(r"""
st_ = ST.copy()
st_["Value"] = st_["value"].map(lambda v: f"{v:.4f}")
st_ = st_.rename(columns={"test": "Check", "expected": "Expected", "pass": "Passed"})[["Check", "Value", "Expected", "Passed"]]
st_["Passed"] = st_["Passed"].map({True: "yes", False: "NO"})
emit(st_, None, "table13_method_selftests", f"Table 13. Self-tests of the calibration and conformal code on synthetic data ({SELFTEST_REPS} repetitions).",
     "Each check has a known correct answer; tolerances allow for Monte-Carlo noise.", landscape=False, group_col=None)
DOC_T.save(TAB / "nb04_all_tables.docx")
print("all tables ->", TAB / "nb04_all_tables.docx")
""")

# =====================================================================================
md(r"""
## 12. Word preview of every figure, and quality-control report

`nb04_figures_preview.docx` places each figure at its journal width on an A4 page, exactly as it will appear in Word. The QC table lists the automatic checks of every figure (text ≥ 7 pt at printed size, black opaque text, line and marker widths, overlapping tick labels, 600 dpi).
""")
code(r"""
CAPTIONS = {
    "fig1_reliability_dedup": "Figure 1. Reliability of the predicted attack probability on the deduplicated split (uncalibrated; logit axes; pooled over seeds).",
    "fig2_reliability_temporal": "Figure 2. Reliability of the predicted attack probability on the temporal split (uncalibrated; logit axes; pooled over seeds).",
    "fig3_ece_recalibration": "Figure 3. Top-label ECE before and after temperature scaling and isotonic regression fitted on the calibration sample; mean ± SD over seeds.",
    "fig4_conformal_coverage": f"Figure 4. Coverage and set size of split, weighted and Mondrian conformal prediction at 1 − α = {NOMINAL:g} %; mean ± SD over seeds.",
    "fig5_cross_network_coverage": f"Figure 5. Conformal coverage (%) when NetFlow models are calibrated on one network and tested on another (1 − α = {NOMINAL:g} %); ‡ = weighted conformal gives the full set for more than 10 % of flows, § = less than 5 % of the effective calibration sample retained.",
    "fig6_temporal_family_coverage": f"Figure 6. Attack coverage per family on the temporal split, Mondrian conformal at 1 − α = {NOMINAL:g} %; † = unseen in training.",
    "fig7_family_task_sets": f"Figure 7. Conformal prediction sets for the attack-family task (deduplicated split, 1 − α = {NOMINAL:g} %).",
    "fig8_risk_coverage": "Figure 8. Risk–coverage curves on the temporal split (binary task); mean over seeds.",
    "fig9_workload_missed": "Figure 9. Share of attacks missed when an analyst reviews the least-confident flows (temporal split); mean ± SD over seeds.",
}
DOC_F = L.new_docx("Notebook 04 figures, inserted at journal width" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""))
for rec in QC:
    png = FIG / f"{rec['figure']}.png"
    w = min(rec.get("width_in_at_600dpi", L.WIDTH_2COL), L.WIDTH_2COL)
    L.docx_add_figure(DOC_F, png, CAPTIONS.get(rec["figure"], rec["figure"]), w)
DOC_F.save(FIG / "nb04_figures_preview.docx")
qc = pd.DataFrame(QC)
qc.to_csv(OUT / "figure_qc.csv", index=False)
display(qc)
for rec in QC:
    if not rec["qc_pass"]:
        warn(f"figure {rec['figure']}", f"figure QC: {rec['issues']}", level="note")
missing_figs = sorted(set(CAPTIONS) - {r["figure"] for r in QC})
if missing_figs:
    warn("figures", f"not produced (no data): {missing_figs}", level="note" if SMOKE_TEST else "error")
print(f"{int(qc.qc_pass.sum()) if len(qc) else 0}/{len(qc)} figures pass QC | {len(TABS)} tables | preview ->", FIG / "nb04_figures_preview.docx")
""")

# =====================================================================================
md(r"""
## Run status

Writes the manifest (versions, configuration, library hashes, inputs) and lists every warning of this session. Ends with an error if any step failed, so an incomplete run never looks complete.
""")
code(r"""
def pkg(p):
    try: return md_.version(p)
    except Exception: return None
n_done = sum(Path(p).exists() for p in inv.out)
manifest = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "platform": platform.platform(),
            "lib_sha": LIB_SHA, "lib_version": C.LIB_VERSION, "packages": {p: pkg(p) for p in PINS}, "config": CFG,
            "nb03_manifest": {k: man03.get(k) for k in ["finished_utc", "lib_sha", "lib_version", "runs_ok"]},
            "runs_analysed": int(n_done), "runs_usable": int(len(inv)), "domain_classifiers": int(len(DOMINFO)),
            "figures": [r["figure"] for r in QC], "tables": TABS,
            "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()}
L.atomic_json(manifest, OUT / "manifest.json")
errs = [w for w in WARNINGS if w["level"] == "error"]
for w in WARNINGS:
    print(f"  {w['level']:5s} [{w['where']}] {w['message'][:300]}")
print(f"\nMode: {'SMOKE TEST' if SMOKE_TEST else 'FULL RUN'} | {n_done} of {len(inv)} runs analysed | "
      f"{len(DOMINFO)} domain classifiers | {len(QC)} figures | {len(TABS)} tables | outputs in {OUT}")
if errs:
    raise RuntimeError(f"{len(errs)} step(s) failed (details in {OUT / 'run_warnings.json'}). Finished steps are saved; "
                       f"Run all again to retry the failed ones, or send run_warnings.json.")
if n_done < len(inv):
    print(f"{len(inv) - n_done} runs are not analysed yet (e.g. the session ended). Run all again to continue.")
else:
    print("No step failed." + (" Smoke test passed: set SMOKE_TEST = False and Run all for the full run." if SMOKE_TEST else ""))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"machine_shape": "hm"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"nb04-{i:03d}"
    c["source"] = [l for l in c["source"].splitlines(keepends=True)]
OUTP.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUTP, len(cells), "cells")
