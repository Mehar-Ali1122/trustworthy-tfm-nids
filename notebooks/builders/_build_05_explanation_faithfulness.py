"""Builds 05_explanation_faithfulness.ipynb.
Usage: python _build_05_explanation_faithfulness.py <nb05_lib.py> <out.ipynb>"""
import json, sys
from pathlib import Path

LIB = Path(sys.argv[1]).read_text()
OUTP = Path(sys.argv[2])
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# =====================================================================================
md(r"""
# Notebook 05: Explanation faithfulness, context-label randomisation and shortcut features

**Project:** Trustworthy tabular foundation models for network intrusion detection (target: *Computers & Security*).

This notebook asks whether the explanations of **XGBoost, LightGBM, TabPFN and TabICL** can be trusted (research question 5 of the brief, RQ4 of the contributions document). It explains **the same models that Notebook 03 evaluated**: Notebook 03 saved predictions, not models, so each model is refitted here from the same rows, seeds and hyperparameters, and section 7 checks that the refitted model reproduces Notebook 03's saved test predictions on the explained flows.

**Questions and parts**

| Part | Question | Output |
|---|---|---|
| A. Faithfulness | Do SHAP attributions identify the features the model actually uses? Deletion and insertion tests against random feature orders, on the deduplicated and temporal splits. | Figures 1–2, Tables 1–2 |
| B. Context-label randomisation | If the labels the model learns from are randomised (the in-context training set for TabPFN/TabICL, the training labels for the trees), do the explanations change? Dose–response over the permuted fraction, with a null distribution from resampled true-label contexts. | Figure 3, Table 3 |
| C. Testbed shortcut | How much attribution goes to the testbed-specific NetFlow fields (TTL, retransmission, ICMP), within a network and when the model is applied to another network? | Figure 4, Table 4 |
| D. Identifier shortcut | If identifiers (IPs, ports, timestamps) are allowed as features, how much do the models rely on them, and how much does accuracy change? | Figure 5, Table 5 |
| Agreement and stability | Do the models rely on the same features, and are their explanations stable across seeds (context resampling)? | Figure 6, Tables 6–7 |

**Methods** (all standard; this notebook claims no new method)
- *Attributions:* interventional SHAP values of the attack probability, estimated for **every model with the same model-agnostic estimator**: antithetic permutation sampling with one background row per permutation pair (Štrumbelj & Kononenko 2014). The background is a fixed uniform sample of the training part. Every model sees the **same permutations and background rows** for the same flow (common random numbers), so differences between models are not Monte-Carlo differences. Efficiency (attributions sum to f(x) − mean f(background)) holds exactly and is checked on every job.
- *Faithfulness:* deletion and insertion curves (Petsiuk et al., 2018, BMVC) of the predicted-class probability, removing (replacing by background values) or inserting features in SHAP order and in random orders. The faithfulness gain is the area between the random-order and SHAP-order curves (ΔDel = AUC_random − AUC_SHAP for deletion; ΔIns = AUC_SHAP − AUC_random for insertion; both in percentage points, larger = more faithful). Limitation: replacing features by background values creates combinations the model never saw (the concern behind ROAR, Hooker et al., 2019, NeurIPS). This affects every model in the same way here, but the gains measure agreement between SHAP and the model's response to such inputs, not a ground truth.
- *Randomisation test:* the data-randomisation test of Adebayo et al. (2018, NeurIPS). For an in-context learner the context is the training set, so randomising context labels is the direct instantiation of that test, and needs no retraining. A fraction p ∈ {0.25, 0.5, 1} of the labels is permuted (class counts unchanged). The trees on the same matched context are retrained on the same permuted labels with Notebook 03's hyperparameters (parity reference). The null distribution comes from contexts **resampled from the training part with their true labels**, because explanations of in-context models also vary with the sampled context.
- *Shortcut shares:* the share of the total mean |SHAP| that falls on a feature group, compared with that group's share of the features.

**Scope and budget** (DECISION, chosen to keep the GPU time low): binary task only; 3 of Notebook 03's 5 seeds for part A, 2 seeds for parts B and D, cross-network explanations for 2 seeds; 64 explained flows per job (half attacks, spread equally over the families present, half benign), 12 antithetic permutation pairs, 64 background rows. The projected GPU time is printed in section 5, from your own measured speed, before anything long runs.

**Markers.** `GUESS:` a default I chose without a source. `DECISION:` a protocol choice that is yours.

**How to run (Colab)**
1. Notebooks 01 and 03 must have finished their full runs (done; Notebook 03's outputs are in `IDS_FM_trust/nb03_fast/`).
2. *Runtime > Change runtime type*: **GPU** (A100 or L4) with **High-RAM**. The Colab secrets `TABPFN_TOKEN` and `HF_TOKEN` must be set, as for Notebook 03.
3. **Smoke test:** keep `SMOKE_TEST = True` and choose *Run all*. It runs every part on 3 datasets with tiny explanation budgets (the models themselves are full size, so expect roughly 20–40 min, mostly refitting the full-data trees; GUESS) and should end with "No step failed".
4. **Full run:** set `SMOKE_TEST = False` and *Run all*. Estimated foundation-model GPU time about 2.5 h on an L4 (from Notebook 03's measured TabPFN speed; an A100 should be faster), plus roughly 20–45 min of tree work; section 5 prints the projection from your own measured speed before the long loop starts. If Colab disconnects, *Run all* again: finished jobs are skipped.
5. Optional saving: the tree-model jobs need no GPU. If you first *Run all* on a CPU runtime, they are done there (foundation-model jobs are deferred), and the GPU session then only runs the foundation-model jobs.
""")

# =====================================================================================
md(r"""
## 0. Environment (pinned versions)

The same pins as Notebook 03, so that TabPFN, TabICL and the tree libraries behave exactly as they did when Notebook 03 produced its predictions.
""")
code(r"""
PINS = {"numpy": "2.2.6", "pandas": "2.3.3", "scikit-learn": "1.7.2", "pyarrow": "21.0.0", "scipy": "1.15.3",
        "matplotlib": "3.10.3", "xgboost": "3.4.1", "lightgbm": "4.7.0", "tabpfn": "10.2.0", "tabicl": "2.2.0",
        "tabpfn-extensions": "0.6.3", "python-docx": "1.2.0", "psutil": None}
import importlib.metadata as md_, subprocess, sys
def _installed(k):
    try: return md_.version(k)
    except md_.PackageNotFoundError: return None
need = [(f"{k}=={v}" if v else k) for k, v in PINS.items() if (_installed(k) != v if v else _installed(k) is None)]
need = [("tabpfn-extensions[many_class]==0.6.3" if n.startswith("tabpfn-extensions") else n) for n in need]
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
md(r"""
### Credentials for the gated TabPFN weights

As in Notebook 03: Colab secrets `TABPFN_TOKEN` (ux.priorlabs.ai, after accepting the licence) and `HF_TOKEN` (Hugging Face read token). The preflight in section 5 fits both foundation models once and stops with a clear message if a download fails.
""")
code(r"""
import os
os.environ["TABPFN_NO_BROWSER"] = "1"
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
try:
    from google.colab import userdata
    for k in ("TABPFN_TOKEN", "HF_TOKEN"):
        try:
            v = userdata.get(k)
            if v: os.environ[k] = v
        except Exception as e:
            print(f"secret {k} not available: {type(e).__name__}")
except ImportError:
    pass
print({k: ("set" if os.environ.get(k) else "missing") for k in ("TABPFN_TOKEN", "HF_TOKEN")})
""")

# =====================================================================================
md(r"""
## 1. Configuration
""")
code(r"""
import sys, json, time, platform, zlib
from pathlib import Path

SMOKE_TEST = True     # True: every part on 3 datasets with tiny explanation budgets (outputs in nb05_smoke/).
                      # False: FULL run (outputs in nb05/).
FORCE = False         # True: recompute jobs whose results already exist (normally keep False)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/IDS_FM_trust")
else:
    ROOT = Path(os.environ.get("IDS_ROOT", "./IDS_FM_trust"))
NB01 = ROOT / "nb01"        # split files of Notebook 01's full run
CACHE = ROOT / "cache"      # Notebook 01's parquet copies of the datasets
CODE = ROOT / "code"        # ids_common.py (Notebook 01), nb03_lib.py (Notebook 03), nb05_lib.py (this notebook)
NB03 = ROOT / "nb03_fast"   # Notebook 03 full run ("fast" protocol, 2026-11-28)
OUT = ROOT / ("nb05_smoke" if SMOKE_TEST else "nb05")
JOBS, FIG, TAB = OUT / "jobs", OUT / "figures", OUT / "tables"
for p in (OUT, JOBS, FIG, TAB, CODE):
    p.mkdir(parents=True, exist_ok=True)

DATASETS = ["cic2017_original", "cic2017_corrected", "nf_unsw", "nf_ton", "nf_cse2018"]
NETFLOW = ["nf_unsw", "nf_ton", "nf_cse2018"]
SETTINGS = ["dedup", "temporal_forward"]   # binary task only
SEEDS = [0, 1, 2]                 # DECISION (budget): 3 of Notebook 03's 5 seeds for part A

# Part A: SHAP and faithfulness
N_EXPLAIN = 64                    # GUESS: explained flows per job; half attacks (equal per family), half benign
SHAP_PAIRS = 12                   # GUESS: antithetic permutation pairs per flow (24 passes)
N_BACKGROUND = 64                 # GUESS: background rows, uniform sample of the training part
FAITH_BG = 4                      # background rows averaged in each deletion/insertion curve
FAITH_RANDOM_ORDERS = 2           # random feature orders per flow (the reference for the faithfulness gain)
MIN_EFFECT = 0.10                 # GUESS: a flow is 'informative' when |p_pred(x) - p_pred(background)| >= 0.10
TOPK = 5
TESTBED_FEATURES = ["MIN_TTL", "MAX_TTL", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
                    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "ICMP_TYPE", "ICMP_IPV4_TYPE"]   # as Notebook 03
RUN_CROSS_EXPLAIN = True          # NetFlow models (dedup) also explained on the other networks' flows
CROSS_SEEDS = [0, 1]
N_EXPLAIN_CROSS = 32

# Part B: context-label randomisation test
RUN_RANDOMISATION = True
RAND_SEEDS = [0, 1]               # DECISION (budget)
RAND_DOSES = [0.25, 0.5, 1.0]     # fractions of the labels permuted
RAND_NULL = 3                     # resampled true-label contexts per seed (null distribution)
N_EXPLAIN_RAND = 24               # the first 24 flows of part A's explained set (balanced)
RAND_EVAL_PER_CLASS, RAND_EVAL_BENIGN = 150, 600   # rows of Notebook 03's test sample used for ROC-AUC at each dose

# Part D: identifier shortcut (matched context only; identifiers added as features)
RUN_IDENTIFIER = True
ID_SEEDS = [0, 1]                 # DECISION (budget)
N_EXPLAIN_ID = 32

MAX_GPU_HOURS = 3.0               # the projection in section 5 warns above this
# Reproduction of Notebook 03 (the foundation models differ slightly between GPU types, e.g. Notebook 03's L4 vs an A100):
REPRO_TOL_DP = 0.02               # GUESS: note when a refit's attack probability differs from Notebook 03's by more than this
REPRO_MIN_AGREE = 0.99            # GUESS: note when fewer than 99 % of predicted labels (threshold 0.5) agree with Notebook 03's
# Table 2 (flow-level paired inference) and the randomisation diagnostic
TABLE2_BOOT, TABLE2_PERM = 2000, 10000   # stratified bootstrap resamples / sign-flip permutations
LABELFREE_K = 10                  # neighbours in the label-free distance-to-context score
RUN_TFM_ON_CPU = os.environ.get("IDS_RUN_TFM_ON_CPU") == "1"   # testing only: foundation models without a GPU
SELFTEST_SEED = 0

if SMOKE_TEST:
    DATASETS = ["cic2017_original", "nf_unsw", "nf_ton"]   # one CIC dataset and two NetFlow datasets (exercises cross-network)
    SEEDS = [0, 1]
    N_EXPLAIN, SHAP_PAIRS, N_BACKGROUND, FAITH_BG, FAITH_RANDOM_ORDERS = 8, 2, 16, 2, 1
    CROSS_SEEDS, N_EXPLAIN_CROSS = [0], 6
    RAND_SEEDS, RAND_DOSES, RAND_NULL, N_EXPLAIN_RAND = [0], [0.5, 1.0], 2, 6
    RAND_EVAL_PER_CLASS, RAND_EVAL_BENIGN = 30, 100
    ID_SEEDS, N_EXPLAIN_ID = [0], 6

CFG = dict(SMOKE_TEST=SMOKE_TEST, NB03=str(NB03), DATASETS=DATASETS, SETTINGS=SETTINGS, SEEDS=SEEDS, N_EXPLAIN=N_EXPLAIN,
           SHAP_PAIRS=SHAP_PAIRS, N_BACKGROUND=N_BACKGROUND, FAITH_BG=FAITH_BG, FAITH_RANDOM_ORDERS=FAITH_RANDOM_ORDERS,
           MIN_EFFECT=MIN_EFFECT, TOPK=TOPK, TESTBED_FEATURES=TESTBED_FEATURES, RUN_CROSS_EXPLAIN=RUN_CROSS_EXPLAIN,
           CROSS_SEEDS=CROSS_SEEDS, N_EXPLAIN_CROSS=N_EXPLAIN_CROSS, RUN_RANDOMISATION=RUN_RANDOMISATION, RAND_SEEDS=RAND_SEEDS,
           RAND_DOSES=RAND_DOSES, RAND_NULL=RAND_NULL, N_EXPLAIN_RAND=N_EXPLAIN_RAND, RAND_EVAL_PER_CLASS=RAND_EVAL_PER_CLASS,
           RAND_EVAL_BENIGN=RAND_EVAL_BENIGN, RUN_IDENTIFIER=RUN_IDENTIFIER, ID_SEEDS=ID_SEEDS, N_EXPLAIN_ID=N_EXPLAIN_ID,
           MAX_GPU_HOURS=MAX_GPU_HOURS, RUN_TFM_ON_CPU=RUN_TFM_ON_CPU, REPRO_TOL_DP=REPRO_TOL_DP, REPRO_MIN_AGREE=REPRO_MIN_AGREE,
           TABLE2_BOOT=TABLE2_BOOT, TABLE2_PERM=TABLE2_PERM, LABELFREE_K=LABELFREE_K)
print("ROOT =", ROOT, "| SMOKE_TEST =", SMOKE_TEST, "| reads", NB03.name, "| writes", OUT.name)
""")

# =====================================================================================
md(r"""
## 2. Shared library

The next cell writes `nb05_lib.py` (SHAP estimator, deletion/insertion curves, similarity measures, label randomisation, paired statistics and the self-tests) to Drive `code/`. Models, sampling, figure style, figure QC and table export come from Notebook 03's `nb03_lib.py`, so the refitted models and the figures and tables match Notebooks 03 and 04.
""")
code("%%writefile {CODE}/nb05_lib.py\n" + LIB)
code(r"""
import importlib, hashlib, traceback, gc, warnings
sys.path.insert(0, str(CODE))
import ids_common as ic
import nb03_lib as L
import nb05_lib as X
importlib.reload(ic); importlib.reload(L); importlib.reload(X)
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in ["ids_common.py", "nb03_lib.py", "nb05_lib.py"]}
print("library hashes:", LIB_SHA, "| nb03_lib", L.LIB_VERSION, "| nb05_lib", X.LIB_VERSION)

def done(p):
    return Path(p).exists() and not FORCE
def done_job(p):
    # a job counts as done only if it was written by the current nb05_lib version
    if not done(p):
        return False
    try:
        return json.load(open(p)).get("lib_version") == X.LIB_VERSION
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

def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)

if not L.LIB_VERSION.startswith("nb03-v2"):
    warn("library", f"nb03_lib.py on Drive is {L.LIB_VERSION}; Notebook 05 was written for nb03-v2.x", level="note")
""")

# =====================================================================================
md(r"""
## 3. Method self-tests on synthetic data

Every method is first checked where the right answer is known: the SHAP estimator against the closed form for a linear model and against exact Shapley values (all subsets enumerated) for a non-linear model with interactions; efficiency; zero attribution for an unused feature; independence from batching; common random numbers; deletion and insertion curves on a model that uses 3 of 10 features (SHAP order must beat random order, and the reversed SHAP order must be worst); similarity measures; label permutation; and the randomisation test end to end on a tree model. The notebook stops if any check fails.
""")
code(r"""
t0 = time.time()
ST = pd.DataFrame(X.self_tests(log=print, seed=SELFTEST_SEED))
ST.to_csv(OUT / "selftest.csv", index=False)
print(f"{int(ST['pass'].sum())}/{len(ST)} self-tests passed in {time.time() - t0:.0f} s")
if not ST["pass"].all():
    raise RuntimeError("METHOD SELF-TEST FAILED (nothing else has run). Send selftest.csv:\n" +
                       ST[~ST["pass"]].to_string(index=False))
""")

# =====================================================================================
md(r"""
## 4. Inputs from Notebooks 01 and 03

Reads both manifests. Every refit uses Notebook 03's own settings (context size, tree training cap, boosting rounds, TabPFN version, ensemble size, KV cache), read from its manifest, and each tree's hyperparameters and number of boosting rounds, read from its run file. A missing or failed Notebook 03 run is reported, and its jobs are skipped.
""")
code(r"""
man03_p = NB03 / "manifest.json"
if not man03_p.exists():
    raise RuntimeError(f"Notebook 03's manifest is missing ({man03_p}). Finish Notebook 03's full run first.")
man03 = json.load(open(man03_p)); cfg03 = man03.get("config", {})
man01 = json.load(open(NB01 / "manifest.json"))
NEAR_SIGFIG = int(man01["config"]["NEAR_DUP_SIGFIG"])
CONTEXT_SIZES = cfg03.get("CONTEXT_SIZES", [10_000]); N_CTX = int(CONTEXT_SIZES[0]); MAIN_N = f"N{N_CTX}"
TREE_TRAIN_CAP = cfg03.get("TREE_TRAIN_CAP", 500_000)
N_ROUNDS, ES_ROUNDS = cfg03.get("N_ROUNDS", 2000), cfg03.get("ES_ROUNDS", 50)
VAL_FRAC_FULL, VAL_FRAC_MATCHED = cfg03.get("VAL_FRAC_FULL", 0.10), cfg03.get("VAL_FRAC_MATCHED", 0.20)
MIN_PER_CLASS_IN_CONTEXT = cfg03.get("MIN_PER_CLASS_IN_CONTEXT", 10)
TUNE_TRIALS_MATCHED = cfg03.get("TUNE_TRIALS_MATCHED", 6)
TFM_PREDICT_CHUNK = cfg03.get("TFM_PREDICT_CHUNK", 50_000)
CFG03 = {k: cfg03[k] for k in ["TABPFN_VERSION", "TABICL_CHECKPOINT", "TFM_N_ESTIMATORS", "TABPFN_FIT_MODE", "TFM_KV_CACHE"] if k in cfg03}
TREES, TFMS = ["xgboost", "lightgbm"], ["tabpfn", "tabicl"]
SER6 = [("xgboost", "full"), ("lightgbm", "full"), ("xgboost", MAIN_N), ("lightgbm", MAIN_N), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
SER4 = [("xgboost", MAIN_N), ("lightgbm", MAIN_N), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]   # matched context (parts B, D)
N_JOBS = -1
print("Notebook 03:", {k: man03.get(k) for k in ["finished_utc", "gpu", "lib_version", "runs_ok", "runs_planned"]})
print("  refit settings:", CFG03, "| context", N_CTX, "| tree cap", TREE_TRAIN_CAP, "| rounds", N_ROUNDS, "/", ES_ROUNDS)
if cfg03.get("SMOKE_TEST"):
    warn("inputs", "Notebook 03's manifest says SMOKE_TEST = True: these are not full-run models", level="note")
for nm, ss in [("SEEDS", SEEDS), ("RAND_SEEDS", RAND_SEEDS), ("ID_SEEDS", ID_SEEDS), ("CROSS_SEEDS", CROSS_SEEDS)]:
    miss = [s for s in ss if s not in cfg03.get("SEEDS", ss)]
    if miss:
        warn("inputs", f"{nm}: Notebook 03 has no runs for seeds {miss}; they are skipped", level="note")
SEEDS = [s for s in SEEDS if s in cfg03.get("SEEDS", SEEDS)]
RAND_SEEDS = [s for s in RAND_SEEDS if s in cfg03.get("SEEDS", RAND_SEEDS)]
ID_SEEDS = [s for s in ID_SEEDS if s in cfg03.get("SEEDS", ID_SEEDS)]
CROSS_SEEDS = [s for s in CROSS_SEEDS if s in SEEDS]

def run03(ds, setting, seed, model, regime, fs="no_id"):
    d = NB03 / "runs" / ds / setting / fs / "binary" / f"seed{seed}"
    return d / f"{model}_{regime}.json", d / f"{model}_{regime}.preds.parquet"
def seedkey(setting, seed):
    return "all" if setting == "temporal_forward" else seed   # the temporal split, its samples and explained flows are shared by all seeds

SPECS, INV = {}, []
for ds in DATASETS:
    sj = CACHE / f"{ds}.spec.json"
    if not sj.exists():
        warn(ds, f"skipped: {sj.name} missing in cache/"); continue
    SPECS[ds] = ic.DatasetSpec(**json.load(open(sj)))
    assert not any(c.startswith("id_") for c in SPECS[ds].features_noid), f"{ds}: identifier in the no_id feature set"
    seeds_needed = sorted(set(SEEDS) | set(RAND_SEEDS) | set(ID_SEEDS))
    for setting in SETTINGS:
        for seed in (seeds_needed if setting == "dedup" else SEEDS):
            for m, reg in SER6:
                j, p = run03(ds, setting, seed, m, reg)
                st = json.load(open(j)).get("status", "?") if j.exists() else "missing"
                if st == "ok" and not p.exists():
                    st = "predictions missing"
                INV.append(dict(dataset=ds, setting=setting, seed=seed, model=m, regime=reg, status=st, json=str(j), preds=str(p)))
inv = pd.DataFrame(INV)
if not len(inv):
    raise RuntimeError("No Notebook 03 runs found: check ROOT and NB03.")
display(inv.groupby(["dataset", "setting"]).status.apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}").unstack("setting"))
for (ds, setting), g in inv[inv.status != "ok"].groupby(["dataset", "setting"]):
    warn(f"{ds}/{setting}", f"{len(g)} Notebook 03 run(s) not usable ({sorted(set(g.status))}); their jobs are skipped")
OK03 = {(r.dataset, r.setting, r.seed, r.model, r.regime): r for r in inv[inv.status == "ok"].itertuples()}
AVAIL = [d for d in DATASETS if any(k[0] == d for k in OK03)]
NF_AVAIL = [d for d in NETFLOW if d in AVAIL]
def testbed_mask(ds, cols):
    return np.array([c in TESTBED_FEATURES for c in cols])
for ds in NF_AVAIL:
    found = [c for c in TESTBED_FEATURES if c in SPECS[ds].features_noid]
    print(f"{ds}: {len(found)} of {len(TESTBED_FEATURES)} testbed features present, "
          f"{len(found)}/{len(SPECS[ds].features_noid)} = {len(found)/len(SPECS[ds].features_noid)*100:.1f} % of the features")
print("datasets available:", AVAIL)
""")

# =====================================================================================
md(r"""
## 5. Job plan, preflight and GPU-time projection

One *job* = one model of one (part, dataset, setting, seed). Each job writes one JSON (summary metrics, timings) and one compressed `.npz` (per-flow attributions and curves), so a re-run skips everything already finished. Part B saves every context variant separately, so even an interrupted randomisation job resumes where it stopped.

The preflight fits TabPFN and TabICL once on a synthetic problem of Notebook 03's context size and measures how many rows per second each predicts. The projection multiplies that speed by the number of model evaluations every pending job needs (counted exactly from the settings above), scaled by each dataset's number of features. It is an estimate, and it is updated from measured job times while the run proceeds.
""")
code(r"""
GPU = None
try:
    import torch
    GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print("GPU:", GPU, "| torch", torch.__version__)
except Exception as e:
    print("torch not importable:", e)
CAN_TFM = bool(GPU) or RUN_TFM_ON_CPU
DEVICE_TREES = "cuda" if GPU else "cpu"     # as in Notebook 03 (trees were trained on the GPU there)
if not GPU:
    warn("preflight", "no GPU: tree jobs run, foundation-model jobs are deferred to a GPU session" +
         (" (RUN_TFM_ON_CPU = True: running them on the CPU, testing only)" if RUN_TFM_ON_CPU else ""), level="note")

def nfeat(ds, fs="no_id"):
    return len(SPECS[ds].features_noid) + (len(SPECS[ds].id_features) if fs == "with_id" else 0)
def shap_rows(F, n, pairs=None):
    pairs = SHAP_PAIRS if pairs is None else pairs
    return n * (1 + pairs * (1 + 2 * (F - 1)))
def faith_rows(F, n):
    G = len(X.removal_grid(F))
    return n * (1 + (1 + FAITH_RANDOM_ORDERS) * FAITH_BG * G * 2)

JOBLIST = []
for ds in AVAIL:
    F = nfeat(ds)
    for setting in SETTINGS:
        for seed in SEEDS:
            for m, reg in SER6:
                if (ds, setting, seed, m, reg) not in OK03:
                    continue
                cross = [t for t in NF_AVAIL if t != ds] if (RUN_CROSS_EXPLAIN and ds in NF_AVAIL and setting == "dedup" and seed in CROSS_SEEDS) else []
                rows = shap_rows(F, N_EXPLAIN) + faith_rows(F, N_EXPLAIN) + len(cross) * shap_rows(F, N_EXPLAIN_CROSS)
                JOBLIST.append(dict(part="A", dataset=ds, setting=setting, seed=seed, model=m, regime=reg, fits=1, evals=rows, F=F,
                                    out=str(JOBS / "A" / ds / setting / f"seed{seed}" / f"{m}_{reg}.json"), cross=cross))
    if RUN_IDENTIFIER:
        Fi = nfeat(ds, "with_id")
        for seed in ID_SEEDS:
            for m, reg in SER4:
                if (ds, "dedup", seed, m, reg) not in OK03:
                    continue
                n_eval = json.load(open(OK03[(ds, "dedup", seed, m, reg)].json)).get("n_eval", {}).get("test", 10_000)
                JOBLIST.append(dict(part="D", dataset=ds, setting="dedup", seed=seed, model=m, regime=reg, fits=2, F=Fi,
                                    evals=shap_rows(Fi, N_EXPLAIN_ID) + 2 * n_eval,   # with identifiers + the same-GPU baseline without
                                    out=str(JOBS / "D" / ds / "dedup" / f"seed{seed}" / f"{m}_{reg}.json"), cross=[]))
    if RUN_RANDOMISATION:
        nvar = 1 + len(RAND_DOSES) + RAND_NULL
        n_auc = RAND_EVAL_BENIGN + RAND_EVAL_PER_CLASS * 10   # upper bound
        for seed in RAND_SEEDS:
            for m, reg in SER4:
                if (ds, "dedup", seed, m, reg) not in OK03:
                    continue
                JOBLIST.append(dict(part="B", dataset=ds, setting="dedup", seed=seed, model=m, regime=reg, fits=nvar, F=F,
                                    evals=nvar * (shap_rows(F, N_EXPLAIN_RAND) + n_auc),
                                    out=str(JOBS / "B" / ds / "dedup" / f"seed{seed}" / f"{m}_{reg}.json"), cross=[]))
jobs = pd.DataFrame(JOBLIST)
jobs["done"] = [done_job(p) for p in jobs.out]
jobs["tfm"] = jobs.model.isin(TFMS)
display(jobs.groupby(["part", "dataset"]).agg(jobs=("out", "size"), done=("done", "sum"),
                                             evals_millions=("evals", lambda v: round(v.sum() / 1e6, 2))))

# ---- preflight: fit each foundation model once and measure its prediction speed
PREFLIGHT, SPEED = {}, {}
F_SYN = 44
todo_tfm = jobs[jobs.tfm & ~jobs.done]
if CAN_TFM and len(todo_tfm):
    from sklearn.datasets import make_classification
    n_ctx_syn = min(N_CTX, 10_000)
    Xs, ys = make_classification(n_ctx_syn + 20_000, F_SYN, n_informative=12, random_state=0)
    Xs = Xs.astype("float32")
    for m in TFMS:
        try:
            t0 = time.time()
            mod, info = L.fit_tfm(m, Xs[:n_ctx_syn], ys[:n_ctx_syn], 0, CFG03, log=print)
            L.cuda_sync(); fit_s = time.time() - t0
            L.predict_proba_safe(mod, Xs[n_ctx_syn:n_ctx_syn + 1000], 2, chunk=TFM_PREDICT_CHUNK)   # warm-up
            L.cuda_sync(); t0 = time.time()
            Pp = L.predict_proba_safe(mod, Xs[n_ctx_syn:], 2, chunk=TFM_PREDICT_CHUNK)
            L.cuda_sync(); pred_s = time.time() - t0
            assert Pp.shape == (20_000, 2) and np.allclose(Pp.sum(1), 1, atol=1e-3)
            SPEED[m] = {"fit_s": fit_s, "rows_per_s": 20_000 / pred_s}
            PREFLIGHT[m] = {"status": "ok", "fit_seconds": round(fit_s, 1), "rows_per_second": round(20_000 / pred_s), **info}
        except Exception as e:
            PREFLIGHT[m] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:600]}"}
        mod = None; L.free_gpu()
    for k, v in PREFLIGHT.items():
        print(f"  {k:8s} {v}")
    L.atomic_json(PREFLIGHT, OUT / "preflight.json")
    bad = {k: v for k, v in PREFLIGHT.items() if v["status"] != "ok"}
    if bad:
        raise RuntimeError("PREFLIGHT FAILED, nothing long has run yet:\n" + "\n".join(f"{k}: {v['error']}" for k, v in bad.items()) +
                           "\nTabPFN: check the TABPFN_TOKEN / HF_TOKEN secrets (section 0).")

def projected_hours(df):
    s = 0.0
    for r in df[df.tfm].itertuples():
        sp = SPEED.get(r.model)
        if sp:
            s += r.evals * (r.F / F_SYN) / sp["rows_per_s"] + r.fits * sp["fit_s"]
    return s / 3600
if SPEED:
    h = projected_hours(jobs[~jobs.done])
    by_part = {p: round(projected_hours(g), 2) for p, g in jobs[~jobs.done].groupby("part")}
    print(f"\nPROJECTED GPU TIME for the {int((jobs.tfm & ~jobs.done).sum())} pending foundation-model jobs: about {h:.1f} h "
          f"(by part: {by_part}; estimate, range about {0.6*h:.1f}-{1.8*h:.1f} h) on {GPU or 'CPU'}.\n"
          f"Tree jobs add CPU time while the GPU waits (roughly 20-45 min in total for the full run, GUESS; or run the tree jobs first on a CPU runtime: 'How to run', step 5).")
    if h > MAX_GPU_HOURS:
        warn("budget", f"projected GPU time {h:.1f} h exceeds MAX_GPU_HOURS = {MAX_GPU_HOURS}. Options: SEEDS = [0, 1], "
             "RAND_SEEDS = [0], or N_EXPLAIN = 48. Continuing; finished jobs are kept if you stop.", level="note")
elif len(todo_tfm) and not CAN_TFM:
    print(f"{len(todo_tfm)} foundation-model jobs deferred: they need a GPU runtime.")
""")

# =====================================================================================
md(r"""
## 6. Rows, refits and leakage checks

For each dataset, everything a job needs is derived exactly as in Notebook 03: the split file, the context (`stratified_context`, same random key), the capped tree training rows and the inner early-stopping split (same keys), and Notebook 03's evaluation sample, read from its saved predictions. On top of that this notebook draws:
- **Explained flows**: a subset of Notebook 03's test evaluation sample. Half are attacks, with an equal number from each attack family present; half are benign-labelled, drawn in proportion to their population weight. They alternate (attack, benign, …), so the first *k* flows (used by parts B and D) are balanced too. On the temporal split the same flows are explained for every seed.
- **Background rows**: a uniform sample of the training part (the same rows for every model of a dataset, setting and seed).
- **Null contexts** (part B): contexts drawn from the training part with their true labels, with new random keys.

Checks (they raise `LeakageError`): every row a model is fitted on (context, tree rows, early-stopping rows, null contexts) and every background row lies in the training part; explained and AUC rows lie in the test part and in Notebook 03's evaluation sample; the three parts are disjoint; Notebook 03 used identical evaluation rows for every model; no identifier is a feature outside part D; cross-network flows lie in the target network's `cross_target` rows.

Features are read from Notebook 01's cache one row group at a time, only for the rows needed.
""")
code(r"""
LEAK = []
(OUT / "leakage").mkdir(exist_ok=True)
def split_parts(ds, setting, seed):
    f = NB01 / "splits" / ds / setting / ("seed_all.parquet" if setting == "temporal_forward" else f"seed{seed}.parquet")
    sp = ic.load_split(f)
    pos, part = sp["row"].to_numpy(), sp["part"].to_numpy()
    tr, ca, te = pos[part == ic.TRAIN], pos[part == ic.CAL], pos[part == ic.TEST]
    if len(np.unique(pos)) != len(pos):
        raise ic.LeakageError(f"{ds}/{setting}/seed{seed}: a row appears in two parts of the split")
    return tr, ca, te

def pick_explain(rows, fam, y, w, n, rng):
    # alternating attack / benign; attacks round-robin over families (equal per family), benign proportional to weight
    rows, fam, y, w = map(np.asarray, (rows, fam, y, w))
    att_f = sorted(set(fam[y == 1]))
    pools = {f_: list(rng.permutation(rows[(fam == f_) & (y == 1)])) for f_ in att_f}
    att = []
    while len(att) < (n + 1) // 2 and any(pools.values()):
        for f_ in att_f:
            if pools[f_] and len(att) < (n + 1) // 2:
                att.append(pools[f_].pop())
    bmask = y == 0
    nb = min(n - len(att), int(bmask.sum()))
    ben = list(rng.choice(rows[bmask], nb, replace=False, p=w[bmask] / w[bmask].sum())) if nb else []
    out = []
    for i in range(max(len(att), len(ben))):
        if i < len(att): out.append(att[i])
        if i < len(ben): out.append(ben[i])
    return np.array(out[:n], dtype="int64")

def subsample_eval(rows, fam, w, per_class, benign_cap, benign, rng):
    # stratified subsample of Notebook 03's weighted evaluation sample; weights rescaled so totals are unchanged
    r_, w_ = [], []
    for f_ in pd.unique(fam):
        m_ = fam == f_
        cap = benign_cap if f_ == benign else per_class
        idx = np.flatnonzero(m_)
        take = idx if len(idx) <= cap else np.sort(rng.choice(idx, cap, replace=False))
        r_.append(rows[take]); w_.append(w[take] * (len(idx) / len(take)))
    r_, w_ = np.concatenate(r_), np.concatenate(w_)
    o = np.argsort(r_)
    return r_[o], w_[o]

class Prepared:
    pass

def need_ds(ds):
    return bool(len(jobs[(jobs.dataset == ds) & ~jobs.done & (CAN_TFM | ~jobs.tfm)]))

CROSS_EX = {}     # target -> explained cross-network flows (rows, family, y, features)
def prepare_cross_targets():
    if not (RUN_CROSS_EXPLAIN and CROSS_SEEDS):
        return
    for tgt in NF_AVAIL:
        any_src = [s for s in NF_AVAIL if s != tgt]
        if not (RUN_CROSS_EXPLAIN and any_src):
            continue
        src = next((s for s in any_src if (s, "dedup", CROSS_SEEDS[0], "xgboost", "full") in OK03), None)
        if src is None:
            continue
        pr = pd.read_parquet(OK03[(src, "dedup", CROSS_SEEDS[0], "xgboost", "full")].preds)
        pr = pr[pr.evalset == f"cross:{tgt}"]
        if not len(pr):
            warn(f"cross:{tgt}", "no cross-network predictions in Notebook 03; cross-network explanations skipped", level="note"); continue
        rows = pick_explain(pr.row.to_numpy(), pr.family.astype(str).to_numpy(), pr.y.to_numpy(), pr.w.to_numpy(),
                            N_EXPLAIN_CROSS, rng_for("explain_cross", tgt))
        pool = ic.load_split(NB01 / "splits" / tgt / "cross_target" / "seed_all.parquet")["row"].to_numpy()
        if not np.isin(rows, pool).all():
            raise ic.LeakageError(f"cross:{tgt}: explained rows outside the target's cross_target rows")
        fe = X.read_rows(CACHE / f"{tgt}.parquet", list(SPECS[tgt].features_noid), rows)
        lab = pr.set_index("row").loc[rows]
        CROSS_EX[tgt] = dict(rows=rows, fam=lab.family.astype(str).to_numpy(), y=lab.y.to_numpy().astype(int), FE=fe)
        LEAK.append(dict(dataset=tgt, setting="cross_target", seed="all", check="explained rows inside cross_target rows", passed=True,
                         n=len(rows)))

def prepare(ds):
    t0 = time.time()
    P = Prepared(); P.ds = ds
    spec = SPECS[ds]
    P.cols = list(spec.features_noid); P.cols_id = list(spec.features_noid) + list(spec.id_features)
    lab = pd.read_parquet(CACHE / f"{ds}.parquet", columns=["__y_bin", "__y_family"])
    P.fam = lab["__y_family"].astype(str).to_numpy(); P.ybin = lab["__y_bin"].to_numpy().astype(int)
    P.benign = pd.Series(P.fam[P.ybin == 0]).value_counts().index[0]
    del lab
    P.split, P.ev, P.explain, P.bg, P.ctx, P.trees, P.null, P.randev = {}, {}, {}, {}, {}, {}, {}, {}
    seeds_d = sorted(set(SEEDS) | set(RAND_SEEDS if RUN_RANDOMISATION else []) | set(ID_SEEDS if RUN_IDENTIFIER else []))
    need_rows, need_id_rows, gneed = [], [], []
    for setting in SETTINGS:
        for seed in (seeds_d if setting == "dedup" else SEEDS):
            if not any((ds, setting, seed, m, r) in OK03 for m, r in SER6):
                continue
            sk = seedkey(setting, seed)
            if sk not in [k[1] for k in P.split if k[0] == setting]:
                P.split[(setting, sk)] = split_parts(ds, setting, seed)
            tr, ca, te = P.split[(setting, sk)]
            # Notebook 03's evaluation sample: identical for every model (checked)
            if (setting, sk) not in P.ev:
                ref = None
                for m, r in SER6:
                    if (ds, setting, seed, m, r) not in OK03:
                        continue
                    pr = pd.read_parquet(OK03[(ds, setting, seed, m, r)].preds, columns=["evalset", "row", "w", "y", "family", "p_1"])
                    pr = pr[pr.evalset == "test"]
                    if ref is None:
                        ref = pr
                    elif not np.array_equal(ref.row.to_numpy(), pr.row.to_numpy()):
                        raise ic.LeakageError(f"{ds}/{setting}/seed{seed}: Notebook 03 evaluation rows differ between models")
                ev = dict(rows=ref.row.to_numpy(), w=ref.w.to_numpy(), y=ref.y.to_numpy().astype(int), fam=ref.family.astype(str).to_numpy())
                P.ev[(setting, sk)] = ev
                P.explain[(setting, sk)] = pick_explain(ev["rows"], ev["fam"], ev["y"], ev["w"], N_EXPLAIN, rng_for("explain", ds, setting, sk))
                P.bg[(setting, sk)] = np.sort(rng_for("bg", ds, setting, sk).choice(tr, min(N_BACKGROUND, len(tr)), replace=False))
                need_rows += [P.explain[(setting, sk)], P.bg[(setting, sk)]]
                if setting == "dedup" and seed in ID_SEEDS and RUN_IDENTIFIER:
                    need_id_rows += [ev["rows"], P.bg[(setting, sk)]]
                    need_rows.append(ev["rows"])
                if setting == "dedup" and seed in RAND_SEEDS and RUN_RANDOMISATION:
                    P.randev[seed] = subsample_eval(ev["rows"], ev["fam"], ev["w"], RAND_EVAL_PER_CLASS, RAND_EVAL_BENIGN, P.benign,
                                                    rng_for("randev", ds, seed))
                    need_rows.append(P.randev[seed][0])
            ev, ex = P.ev[(setting, sk)], P.explain[(setting, sk)]
            # Notebook 03's context and capped tree rows (same functions and random keys as Notebook 03)
            ctx = L.stratified_context(tr, P.fam[tr], N_CTX, rng_for("ctx", ds, setting, seed, N_CTX), MIN_PER_CLASS_IN_CONTEXT)
            P.ctx[(setting, seed)] = ctx; need_rows.append(ctx)
            if setting == "dedup" and seed in ID_SEEDS and RUN_IDENTIFIER:
                need_id_rows.append(ctx); gneed.append(ctx)
            if (ds, setting, seed, "xgboost", "full") in OK03 or (ds, setting, seed, "lightgbm", "full") in OK03:
                rows, capped = L.capped_train_rows(tr, P.fam[tr], TREE_TRAIN_CAP, rng_for("cap", ds, setting, seed))
                P.trees[(setting, seed)] = (rows, capped); need_rows.append(rows); gneed.append(rows)
            if setting == "dedup" and seed in RAND_SEEDS and RUN_RANDOMISATION:
                P.null[seed] = [L.stratified_context(tr, P.fam[tr], N_CTX, rng_for("ctx_null", ds, setting, seed, N_CTX, r),
                                                     MIN_PER_CLASS_IN_CONTEXT) for r in range(RAND_NULL)]
                need_rows += P.null[seed]
            # ---- leakage checks
            fit_rows = [ctx] + ([P.trees[(setting, seed)][0]] if (setting, seed) in P.trees else []) + P.null.get(seed, []) * (setting == "dedup")
            checks = {"train, calibration and test parts disjoint": not (np.intersect1d(tr, te).size or np.intersect1d(tr, ca).size or np.intersect1d(ca, te).size),
                      "fitting rows inside the training part": all(np.isin(r_, tr).all() for r_ in fit_rows),
                      "background rows inside the training part": np.isin(P.bg[(setting, sk)], tr).all(),
                      "evaluation rows inside the test part": np.isin(ev["rows"], te).all(),
                      "explained rows inside Notebook 03's evaluation sample": np.isin(ex, ev["rows"]).all(),
                      "explained rows not in the training part": not np.isin(ex, tr).any(),
                      "no identifier among the features": not any(c.startswith("id_") for c in P.cols)}
            if setting == "dedup" and seed in P.randev:
                checks["AUC rows inside the evaluation sample"] = np.isin(P.randev[seed][0], ev["rows"]).all()
            for c_, ok in checks.items():
                LEAK.append(dict(dataset=ds, setting=setting, seed=seed, check=c_, passed=bool(ok), n=len(ex)))
            bad = [c_ for c_, ok in checks.items() if not ok]
            if bad:
                raise ic.LeakageError(f"{ds}/{setting}/seed{seed}: " + "; ".join(bad))
    P.groups = None
    try:
        gr = np.unique(np.concatenate(gneed)) if gneed else np.array([], int)
        g_ = X.read_rows(CACHE / f"{ds}.hashes.parquet", [f"near{NEAR_SIGFIG}_noid"], gr)
        P.groups = g_.iloc[:, 0]
    except Exception as e:
        warn(ds, f"near-duplicate groups unavailable ({e}); inner validation splits are plain random (differs from Notebook 03)", level="note")
    allr = np.unique(np.concatenate(need_rows))
    P.FE = X.read_rows(CACHE / f"{ds}.parquet", P.cols, allr)
    P.FI = None
    if need_id_rows and RUN_IDENTIFIER:
        try:
            P.FI = X.read_rows(CACHE / f"{ds}.parquet", list(spec.id_features), np.unique(np.concatenate(need_id_rows)))
        except Exception as e:
            warn(ds, f"identifier columns unavailable in the cache ({e}); part D skipped for this dataset", level="note")
    pd.DataFrame([r_ for r_ in LEAK if r_["dataset"] == ds]).to_csv(OUT / "leakage" / f"{ds}.csv", index=False)
    print(f"  prepared {ds}: {len(allr):,} rows x {len(P.cols)} features read in {time.time() - t0:.0f} s | {mem()}")
    return P

def Xof(P, rows, cols=None, with_id=False):
    # rows in the given order (Notebook 03 always passed sorted rows for fitting, and so does this notebook)
    rows = np.asarray(rows)
    A = P.FE.iloc[np.searchsorted(P.FE.index.to_numpy(), rows)]
    if not np.array_equal(A.index.to_numpy(), rows):
        raise KeyError("row not read")
    A = A.to_numpy(dtype="float64", na_value=np.nan)
    if with_id:
        B_ = P.FI.iloc[np.searchsorted(P.FI.index.to_numpy(), rows)]
        if not np.array_equal(B_.index.to_numpy(), rows):
            raise KeyError("identifier row not read")
        A = np.c_[A, B_.to_numpy(dtype="float64", na_value=np.nan)]
    return A

def grp(P, rows):
    return None if P.groups is None else P.groups.reindex(rows).to_numpy()
""")

md(r"""
### Model refits (identical to Notebook 03)

`fit_model` rebuilds a Notebook 03 model: full-data trees on the capped training rows with the inner early-stopping split and the stored hyperparameters; matched-context trees refitted on all N context rows with the stored hyperparameters and number of rounds; foundation models fitted on the same context with the same settings. Part B passes permuted labels or another context; part D adds the identifier columns, and its trees are tuned on the context exactly as Notebook 03 tuned its matched trees (they have no stored hyperparameters for that feature set).
""")
code(r"""
def local_labels(y):
    cls, yl = np.unique(y, return_inverse=True)
    return yl, cls
def to_global(Pl, cls, n_global=2):
    P_ = np.zeros((len(Pl), n_global)); P_[:, cls] = Pl[:, :len(cls)]
    s = P_.sum(1, keepdims=True)
    return P_ / np.where(s > 0, s, 1)

def fit_model(P, setting, seed, model, regime, y_override=None, ctx=None, with_id=False, tune=False):
    rec = json.load(open(OK03[(P.ds, setting, seed, model, regime)].json))
    tr = P.split[(setting, seedkey(setting, seed))][0]
    info = {"device": DEVICE_TREES if model in TREES else ("cuda" if GPU else "cpu")}
    t0 = time.perf_counter()
    if regime == "full":
        rows, capped = P.trees[(setting, seed)]
        itr, iva = L.group_inner_split(len(rows), grp(P, rows), P.fam[rows], VAL_FRAC_FULL, rng_for("inner", P.ds, setting, seed))
        assert np.isin(rows, tr).all()
        pre = ic.TrainOnlyPreprocessor(log1p=False, scale=False, clip_quantiles=None, dtype="float32").fit(Xof(P, rows[itr]))
        ytr, cls = local_labels(P.ybin[rows[itr]])
        yva = np.searchsorted(cls, P.ybin[rows[iva]]); yva[~np.isin(P.ybin[rows[iva]], cls)] = len(cls)
        m, best = L.fit_tree(model, rec["params"], pre.transform(Xof(P, rows[itr])), ytr, len(cls), seed, N_ROUNDS, ES_ROUNDS,
                             pre.transform(Xof(P, rows[iva])), yva, N_JOBS, DEVICE_TREES)
        info.update(n_train=int(len(itr)), best_iteration=int(best), best_iteration_nb03=rec.get("best_iteration"))
    else:
        ctx = P.ctx[(setting, seed)] if ctx is None else ctx
        assert np.isin(ctx, tr).all()
        Xc_raw = Xof(P, ctx, with_id=with_id)
        pre = ic.TrainOnlyPreprocessor(log1p=False, scale=False, clip_quantiles=None, dtype="float32").fit(Xc_raw)
        Xc = pre.transform(Xc_raw)
        yg = P.ybin[ctx] if y_override is None else np.asarray(y_override)
        yc, cls = local_labels(yg)
        if model in TREES:
            if tune:
                itr, iva = L.group_inner_split(len(ctx), grp(P, ctx), P.fam[ctx], VAL_FRAC_MATCHED, rng_for("innerN", P.ds, setting, seed, N_CTX))
                cls_i, ytr_l = np.unique(yc[itr], return_inverse=True)
                yva_l = np.searchsorted(cls_i, yc[iva]); yva_l[~np.isin(yc[iva], cls_i)] = len(cls_i)
                tp = L.tune_tree(model, Xc[itr], ytr_l, Xc[iva], yva_l, len(cls_i), TUNE_TRIALS_MATCHED, seed, N_ROUNDS, ES_ROUNDS,
                                 N_JOBS, DEVICE_TREES)
                params, n_it = tp["params"], max(1, tp["best_iteration"])
                info.update(tuned=True, params=params)
            else:
                params, n_it = rec["params"], max(1, int(rec["best_iteration"]))
            m, _ = L.fit_tree(model, params, Xc, yc, len(cls), seed, n_it, None, n_jobs=N_JOBS, device=DEVICE_TREES)
            info.update(best_iteration=int(n_it))
        else:
            m, inf_ = L.fit_tfm(model, Xc, yc, seed, CFG03, log=print)
            info.update(inf_)
        info["n_train"] = int(len(ctx))
    L.cuda_sync(); info["fit_seconds"] = time.perf_counter() - t0
    chunk = TFM_PREDICT_CHUNK if model in TFMS else None
    def f(A):
        return to_global(L.predict_proba_safe(m, A, len(cls), chunk=chunk), cls)[:, 1]
    return f, pre, info, m

def draws_for(prefix, rows, F, B):
    return [X.shap_draws(F, B, SHAP_PAIRS, rng_for(prefix, int(r))) for r in rows]

GRID = {}
def faith(f, Xe, Z, rows, key, phi, fx):
    F = Xe.shape[1]
    if F not in GRID:
        GRID[F] = X.removal_grid(F)
    orders, Zrep = [], []
    for i, r in enumerate(rows):
        rr = rng_for("faith", *key, int(r))
        orders.append({"shap": X.shap_order(phi[i], fx[i] >= 0.5, rr),
                       "random": np.stack([rr.permutation(F) for _ in range(FAITH_RANDOM_ORDERS)])})
        Zrep.append(Z[rr.integers(0, len(Z), FAITH_BG)])
    return X.faithfulness_curves(f, Xe, Zrep, orders, GRID[F])
""")

md(r"""
### Job functions

`job_A` (faithfulness, cross-network explanations), `job_D` (identifier shortcut) and `job_B` (randomisation test). Each writes its results atomically; the JSON is written last, so a job counts as done only when all its files exist.
""")
code(r"""
def summarise_faith(fc, F, y, fbase_pred):
    grid = GRID[F]
    out, curves = [], {}
    pred_p = np.where(fc["pred"] == 1, fc["fx"], 1 - fc["fx"])
    eff = np.abs(pred_p - fbase_pred)
    d_s = X.curve_auc(fc["curves"]["shap"]["del"][:, 0], grid, F)
    d_r = X.curve_auc(fc["curves"]["random"]["del"], grid, F).mean(1)
    i_s = X.curve_auc(fc["curves"]["shap"]["ins"][:, 0], grid, F)
    i_r = X.curve_auc(fc["curves"]["random"]["ins"], grid, F).mean(1)
    per = pd.DataFrame(dict(y=y, del_shap=d_s, del_rand=d_r, ins_shap=i_s, ins_rand=i_r, effect=eff))
    per["ddel"] = per.del_rand - per.del_shap; per["dins"] = per.ins_shap - per.ins_rand
    for gname, m_ in [("attack", per.y == 1), ("benign", per.y == 0), ("all", per.y >= 0)]:
        s = per[m_]
        if not len(s):
            continue
        si = s[s.effect >= MIN_EFFECT]
        met = {"del_auc_shap": s.del_shap.mean(), "del_auc_rand": s.del_rand.mean(), "ddel": s.ddel.mean(),
               "ins_auc_shap": s.ins_shap.mean(), "ins_auc_rand": s.ins_rand.mean(), "dins": s.dins.mean(),
               "beats_random_del": (s.ddel > 0).mean(), "beats_random_ins": (s.dins > 0).mean(),
               "informative_share": (s.effect >= MIN_EFFECT).mean(), "n_flows": len(s),
               "ddel_informative": si.ddel.mean() if len(si) else np.nan, "dins_informative": si.dins.mean() if len(si) else np.nan}
        out += [{"scenario": "within", "group": gname, "metric": k, "value": float(v)} for k, v in met.items()]
        if gname == "attack":
            curves = {"x": (grid / F).tolist(),
                      "del_shap": fc["curves"]["shap"]["del"][m_.to_numpy(), 0].mean(0).tolist(),
                      "del_rand": fc["curves"]["random"]["del"][m_.to_numpy()].mean((0, 1)).tolist(),
                      "ins_shap": fc["curves"]["shap"]["ins"][m_.to_numpy(), 0].mean(0).tolist(),
                      "ins_rand": fc["curves"]["random"]["ins"][m_.to_numpy()].mean((0, 1)).tolist()}
    return out, curves, per

def shap_quality(sh, k=5):
    # efficiency error, and the Monte-Carlo precision of each flow's k largest attributions:
    # median over flows of mean(SE / |phi|) over that flow's top-k features (SE over permutation pairs)
    eff_err = float(np.abs(sh["phi"].sum(1) - (sh["fx"] - sh["fbase"])).max())
    if not np.isfinite(sh["se"]).any():
        return eff_err, float("nan")
    a = np.abs(sh["phi"])
    top = np.argsort(-a, 1)[:, :k]
    ta = np.take_along_axis(a, top, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.take_along_axis(sh["se"], top, 1) / np.where(ta > 0, ta, np.nan)
    r = r[np.isfinite(r).any(1)]      # flows whose top attributions are all exactly 0 (e.g. a tree that is constant there) carry no information
    if not len(r):
        return eff_err, float("nan")
    return eff_err, float(np.median(np.nanmean(r, 1)))

def job_A(P, r):
    ds, setting, seed, model, regime = r.dataset, r.setting, r.seed, r.model, r.regime
    sk = seedkey(setting, seed)
    out = Path(r.out); t0 = time.time()
    f, pre, info, m = fit_model(P, setting, seed, model, regime)
    ex, bgr = P.explain[(setting, sk)], P.bg[(setting, sk)]
    Xe, Z = pre.transform(Xof(P, ex)), pre.transform(Xof(P, bgr))
    lab = pd.DataFrame({"row": P.ev[(setting, sk)]["rows"], "y": P.ev[(setting, sk)]["y"], "fam": P.ev[(setting, sk)]["fam"]}).set_index("row").loc[ex]
    F = Xe.shape[1]
    t1 = time.time()
    sh = X.shap_permutation(f, Xe, Z, draws_for(("shap", ds, setting, sk), ex, F, len(Z)), chunk=None)
    eff_err, rel_se = shap_quality(sh)
    fbase_pred = None
    fc = faith(f, Xe, Z, ex, ("A", ds, setting, sk), sh["phi"], sh["fx"])
    # predicted-class probability at the background (mean over the replacement rows) = end point of the deletion curve
    fbase_pred = fc["curves"]["shap"]["del"][:, 0, -1]
    summ, curves, per = summarise_faith(fc, F, lab.y.to_numpy(), fbase_pred)
    # reproduction of Notebook 03's saved predictions on the explained flows
    pr = pd.read_parquet(OK03[(ds, setting, seed, model, regime)].preds, columns=["evalset", "row", "p_1"])
    p03 = pr[pr.evalset == "test"].set_index("row").loc[ex, "p_1"].to_numpy(dtype="float64")
    dev = np.abs(sh["fx"] - p03)
    agree = float(np.mean((sh["fx"] >= 0.5) == (p03 >= 0.5)))
    g_all, g_att = X.global_importance(sh["phi"]), X.global_importance(sh["phi"][lab.y.to_numpy() == 1])
    summ += [{"scenario": "within", "group": "all", "metric": k, "value": v} for k, v in
             {"repro_max_abs_dp": float(dev.max()), "repro_mean_abs_dp": float(dev.mean()), "repro_label_agree": agree, "efficiency_max_err": eff_err,
              "shap_rel_se": rel_se}.items()]
    if ds in NF_AVAIL:
        tb = testbed_mask(ds, P.cols)
        summ += [{"scenario": "within", "group": g_, "metric": "testbed_share", "value": X.group_share(gv, tb)} for g_, gv in
                 [("all", g_all), ("attack", g_att)]]
        summ.append({"scenario": "within", "group": "all", "metric": "testbed_feature_share", "value": float(tb.mean())})
    arrays = dict(rows=ex, y=lab.y.to_numpy(), phi=sh["phi"].astype("float32"), se=sh["se"].astype("float32"), fx=sh["fx"], fbase=sh["fbase"],
                  del_shap=per.del_shap.to_numpy(), del_rand=per.del_rand.to_numpy(), ins_shap=per.ins_shap.to_numpy(), ins_rand=per.ins_rand.to_numpy())
    gimp = {"within": {"all": g_all.tolist(), "attack": g_att.tolist()}}
    n_ev = sh["n_evals"] + fc["n_evals"]
    for tgt in r.cross:
        if tgt not in CROSS_EX:
            continue
        E = CROSS_EX[tgt]
        Xt = pre.transform(E["FE"].loc[E["rows"], P.cols].to_numpy(dtype="float64", na_value=np.nan))
        shc = X.shap_permutation(f, Xt, Z, draws_for(("shap_cross", tgt), E["rows"], F, len(Z)), chunk=None)
        n_ev += shc["n_evals"]
        gc_ = X.global_importance(shc["phi"]); gca = X.global_importance(shc["phi"][E["y"] == 1]) if (E["y"] == 1).any() else gc_ * np.nan
        tb = testbed_mask(ds, P.cols)
        sc = f"cross:{tgt}"
        summ += [{"scenario": sc, "group": "all", "metric": "testbed_share", "value": X.group_share(gc_, tb)},
                 {"scenario": sc, "group": "attack", "metric": "testbed_share", "value": X.group_share(gca, tb)},
                 {"scenario": sc, "group": "attack", "metric": "mean_p_attack", "value": float(shc["fx"][E["y"] == 1].mean()) if (E["y"] == 1).any() else np.nan},
                 {"scenario": sc, "group": "benign", "metric": "mean_p_attack", "value": float(shc["fx"][E["y"] == 0].mean()) if (E["y"] == 0).any() else np.nan},
                 {"scenario": sc, "group": "all", "metric": "efficiency_max_err", "value": shap_quality(shc)[0]}]
        gimp[sc] = {"all": gc_.tolist(), "attack": gca.tolist()}
        arrays[f"cross_{tgt}_phi"] = shc["phi"].astype("float32"); arrays[f"cross_{tgt}_fx"] = shc["fx"]
    atomic_npz(out.with_suffix(".npz"), **arrays)
    res = dict(part="A", dataset=ds, setting=setting, seed=int(seed), model=model, regime=regime, features=P.cols, summary=summ,
               curves=curves, gimp=gimp, fit=info, n_evals=int(n_ev), seconds_total=time.time() - t0, seconds_explain=time.time() - t1,
               lib=LIB_SHA, lib_version=X.LIB_VERSION, gpu=GPU, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L.atomic_json(res, out)
    del f, m; L.free_gpu()
    return res

def job_D(P, r):
    ds, seed, model, regime = r.dataset, r.seed, r.model, r.regime
    out = Path(r.out); t0 = time.time()
    if P.FI is None:
        raise RuntimeError("identifier columns not available")
    ev = P.ev[("dedup", seed)]
    met03 = json.load(open(OK03[(ds, "dedup", seed, model, regime)].json))["metrics"]["test"]
    # baseline without identifiers refitted here, on this GPU (same context, seed and test sample as Notebook 03),
    # so that the comparison does not mix GPU types; Notebook 03's value is kept for reference
    f0, pre0, _, m0 = fit_model(P, "dedup", seed, model, regime)
    p0 = f0(pre0.transform(Xof(P, ev["rows"])))
    del f0, m0; L.free_gpu()
    met0 = L.binary_metrics(ev["y"], p0, ev["w"])
    pr = pd.read_parquet(OK03[(ds, "dedup", seed, model, regime)].preds, columns=["evalset", "row", "p_1"])
    p03 = pr[pr.evalset == "test"].set_index("row").loc[ev["rows"], "p_1"].to_numpy(dtype="float64")
    f, pre, info, m = fit_model(P, "dedup", seed, model, regime, with_id=True, tune=model in TREES)
    p = f(pre.transform(Xof(P, ev["rows"], with_id=True)))
    met = L.binary_metrics(ev["y"], p, ev["w"])
    ex = P.explain[("dedup", seed)][:N_EXPLAIN_ID]
    Xe = pre.transform(Xof(P, ex, with_id=True)); Z = pre.transform(Xof(P, P.bg[("dedup", seed)], with_id=True))
    F = Xe.shape[1]
    sh = X.shap_permutation(f, Xe, Z, draws_for(("shap_id", ds, seed), ex, F, len(Z)), chunk=None)
    g_ = X.global_importance(sh["phi"])
    is_id = np.array([c in SPECS[ds].id_features for c in P.cols_id])
    top_id = P.cols_id[int(np.flatnonzero(is_id)[np.argmax(g_[is_id])])] if is_id.any() else None
    summ = {"id_share": X.group_share(g_, is_id), "id_feature_share": float(is_id.mean()), "top_id_feature_share": float(g_[is_id].max() / g_.sum()) if g_.sum() > 0 else np.nan,
            "efficiency_max_err": shap_quality(sh)[0]}
    for k in ["macro_f1", "roc_auc", "pr_auc", "mcc", "fpr", "detection_rate"]:
        if k in met:
            summ[f"{k}_with_id"] = float(met[k]); summ[f"{k}_no_id"] = float(met0[k])
            summ[f"{k}_no_id_nb03"] = float(met03.get(k, np.nan))
            summ[f"delta_{k}"] = float(met[k] - met0[k])
    summ["repro_full_max_abs_dp"] = float(np.abs(p0 - p03).max())
    summ["repro_full_label_agree"] = float(np.mean((p0 >= 0.5) == (p03 >= 0.5)))
    atomic_npz(out.with_suffix(".npz"), rows=ex, phi=sh["phi"].astype("float32"), fx=sh["fx"])
    res = dict(part="D", dataset=ds, setting="dedup", seed=int(seed), model=model, regime=regime, features=P.cols_id, summary=summ,
               gimp=g_.tolist(), top_id_feature=top_id, fit=info, n_evals=int(sh["n_evals"] + 2 * len(ev["rows"])), seconds_total=time.time() - t0,
               lib=LIB_SHA, lib_version=X.LIB_VERSION, gpu=GPU, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L.atomic_json(res, out)
    del f, m; L.free_gpu()
    return res

def job_B(P, r):
    ds, seed, model, regime = r.dataset, r.seed, r.model, r.regime
    out = Path(r.out); vdir = out.with_suffix("")
    t0 = time.time()
    ctx = P.ctx[("dedup", seed)]
    ex = P.explain[("dedup", seed)][:N_EXPLAIN_RAND]
    arows, aw = P.randev[seed]
    ya = P.ybin[arows]
    # label-free comparison score (randomisation diagnostic): distance of each AUC row to its nearest context rows
    lf = X.labelfree_knn_score(Xof(P, ctx), Xof(P, arows), k=LABELFREE_K)
    lf_auc = float(L.binary_metrics(ya, (lf - lf.min()) / max(1e-12, np.ptp(lf)), aw)["roc_auc"])
    variants = [("ref", 0.0, None)] + [(f"p{p_:g}", p_, None) for p_ in RAND_DOSES] + [(f"null{k}", 0.0, k) for k in range(RAND_NULL)]
    V = {}
    for name, p_, k in variants:
        vp = vdir / f"{name}.npz"
        if done(vp) and json.load(open(vp.with_suffix(".json"))).get("lib_version") == X.LIB_VERSION:
            z = np.load(vp); V[name] = dict(phi=z["phi"], meta=json.load(open(vp.with_suffix(".json")))); continue
        tv = time.time()
        c_ = ctx if k is None else P.null[seed][k]
        y_, changed = (P.ybin[c_], 0.0) if p_ == 0 else X.permute_fraction(P.ybin[c_], p_, rng_for("perm", ds, seed, p_))
        f, pre, info, m = fit_model(P, "dedup", seed, model, regime, y_override=y_, ctx=c_)
        Xe, Z = pre.transform(Xof(P, ex)), pre.transform(Xof(P, P.bg[("dedup", seed)]))
        sh = X.shap_permutation(f, Xe, Z, draws_for(("shap", ds, "dedup", seed), ex, Xe.shape[1], len(Z)), chunk=None)
        pa = f(pre.transform(Xof(P, arows)))
        met = L.binary_metrics(ya, pa, aw)
        meta = dict(variant=name, p=p_, null=k, changed_share=changed, roc_auc=float(met["roc_auc"]), macro_f1=float(met["macro_f1"]),
                    pr_auc=float(met.get("pr_auc", np.nan)), mean_p_attack=float(np.average(pa, weights=aw)),
                    sd_p_attack=float(np.sqrt(np.average((pa - np.average(pa, weights=aw)) ** 2, weights=aw))),
                    spearman_labelfree=X.spearman(pa, lf), fit=info,
                    efficiency_max_err=shap_quality(sh)[0], n_evals=int(sh["n_evals"] + len(arows)), seconds=time.time() - tv,
                    lib_version=X.LIB_VERSION)
        atomic_npz(vp, phi=sh["phi"].astype("float32"), fx=sh["fx"])
        L.atomic_json(meta, vp.with_suffix(".json"))
        V[name] = dict(phi=sh["phi"].astype("float32"), meta=meta)
        del f, m; L.free_gpu()
    ref = V["ref"]["phi"]
    comp = []
    for name, p_, k in variants:
        c = X.compare_attributions(ref, V[name]["phi"], TOPK) if name != "ref" else {}
        comp.append(dict(variant=name, p=p_, kind="ref" if name == "ref" else ("null" if k is not None else "dose"), **c,
                         **{kk: V[name]["meta"].get(kk) for kk in ["roc_auc", "macro_f1", "pr_auc", "mean_p_attack", "sd_p_attack", "spearman_labelfree",
                                                     "changed_share", "efficiency_max_err"]}))
    # determinism: part B's reference explanation must equal part A's on the same flows (same model, same draws)
    a_npz = JOBS / "A" / ds / "dedup" / f"seed{seed}" / f"{model}_{regime}.npz"
    ab = None
    if a_npz.exists():
        za = np.load(a_npz)
        if len(za["phi"]) >= len(ref) and np.array_equal(za["rows"][:len(ref)], ex) and za["phi"].shape[1] == ref.shape[1]:
            ab = float(np.abs(za["phi"][:len(ref)] - ref).max())
    n_ev = sum(int(V[nm]["meta"].get("n_evals", 0)) for nm, _, _ in variants)     # all variants, also those of earlier sessions
    res = dict(part="B", dataset=ds, setting="dedup", seed=int(seed), model=model, regime=regime, comparisons=comp, ref_vs_partA_max_abs=ab, labelfree_auc=lf_auc,
               n_explained=int(len(ex)), n_auc_rows=int(len(arows)), n_evals=int(n_ev),
               seconds_total=float(sum(V[nm]["meta"].get("seconds", 0.0) for nm, _, _ in variants)),
               lib=LIB_SHA, lib_version=X.LIB_VERSION, gpu=GPU, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L.atomic_json(res, out)
    return res
""")

# =====================================================================================
md(r"""
## 7. Run every job

Dataset by dataset: part A, then D, then B. Failures are recorded and the loop continues (a leakage error stops everything). After each foundation-model job the remaining GPU time is re-projected from this session's measured speed.
""")
code(r"""
T_START = time.time(); N_NEW = 0; TFM_LOG = []
JOBFN = {"A": job_A, "D": job_D, "B": job_B}
try:
    prepare_cross_targets()
except ic.LeakageError:
    raise
except Exception as e:
    warn("cross-network flows", e, exc=e)
for ds in AVAIL:
    todo = jobs[(jobs.dataset == ds) & [not done_job(p) for p in jobs.out]]
    runnable = todo[CAN_TFM | ~todo.tfm]
    if not len(runnable):
        continue
    try:
        P = prepare(ds)
    except ic.LeakageError:
        raise
    except Exception as e:
        warn(f"prepare {ds}", e, exc=e); continue
    for part in ["A", "D", "B"]:
        for r in runnable[runnable.part == part].itertuples():
            where = f"{part}/{ds}/{r.setting}/seed{r.seed}/{r.model}_{r.regime}"
            t0 = time.time()
            try:
                res = JOBFN[part](P, r)
                N_NEW += 1
                dt = time.time() - t0
                if r.tfm:
                    TFM_LOG.append((r.model, r.evals * r.F, dt))
                print(f"[{time.strftime('%H:%M:%S')}] {where}: {res['n_evals']:,} model evaluations in {dt:.0f} s")
            except ic.LeakageError:
                raise
            except Exception as e:
                warn(where, ("OUT OF MEMORY: " if L.is_oom(e) else "") + str(e), exc=e)
                L.free_gpu()
            if r.tfm and TFM_LOG and len(TFM_LOG) % 5 == 0:
                left = jobs[jobs.tfm & [not Path(p).exists() for p in jobs.out]]
                rate = {m_: sum(c for mm, c, _ in TFM_LOG if mm == m_) / max(1e-9, sum(t for mm, _, t in TFM_LOG if mm == m_)) for m_ in TFMS}
                rem = sum(rr.evals * rr.F / rate[rr.model] for rr in left.itertuples() if rate.get(rr.model))
                print(f"  ... {len(TFM_LOG)} foundation-model jobs this session; about {rem/3600:.1f} h of foundation-model work left (measured)")
    del P; gc.collect(); L.free_gpu()
print(f"Finished this session: {N_NEW} jobs in {(time.time() - T_START)/60:.1f} min")
if LEAK:
    pd.DataFrame([r_ for r_ in LEAK if r_["setting"] == "cross_target"]).to_csv(OUT / "leakage" / "cross_targets.csv", index=False)
LEAKDF = pd.concat([pd.read_csv(f_) for f_ in sorted((OUT / "leakage").glob("*.csv"))], ignore_index=True) if list((OUT / "leakage").glob("*.csv")) else pd.DataFrame()
if len(LEAKDF):
    LEAKDF.to_csv(OUT / "leakage_checks.csv", index=False)
    print(f"leakage checks on record (this and earlier sessions): {int(LEAKDF.passed.sum())} passed, {int((~LEAKDF.passed.astype(bool)).sum())} failed")
    display(LEAKDF.groupby(["dataset", "check"]).passed.agg(["sum", "count"]).rename(columns={"sum": "passed", "count": "checked"}))
""")

# =====================================================================================
md(r"""
## 8. Collect results

Reads every job file into long tables (`results_A_long.csv`, `results_B_long.csv`, `results_D_long.csv`) and summarises over seeds (mean, SD, number of seeds). Cross-model agreement and cross-seed stability are computed from the saved attributions. From here on the notebook uses only these files.
""")
code(r"""
RA, RB, RD, CURV, GIMP, FEATS, REPRO = [], [], [], [], [], {}, []
for f_ in sorted((JOBS / "A").rglob("*.json")):
    j = json.load(open(f_))
    if j.get("lib_version") != X.LIB_VERSION:
        continue
    base = {k: j[k] for k in ["dataset", "setting", "seed", "model", "regime"]}
    RA += [{**base, **s} for s in j["summary"]]
    if j.get("curves"):
        CURV.append({**base, **j["curves"]})
    for sc, d in j["gimp"].items():
        GIMP.append({**base, "scenario": sc, "g": np.array(d["all"]), "g_att": np.array(d["attack"])})
    FEATS[j["dataset"]] = j["features"]
    REPRO.append({**base, "best_iteration": j["fit"].get("best_iteration"), "best_iteration_nb03": j["fit"].get("best_iteration_nb03")})
for f_ in sorted((JOBS / "B").glob("*/*/*/*.json")):
    j = json.load(open(f_))
    if j.get("lib_version") != X.LIB_VERSION or j.get("part") != "B":
        continue
    base = {k: j[k] for k in ["dataset", "seed", "model", "regime"]}
    for c in j["comparisons"]:
        for k, v in c.items():
            if k not in ("variant", "p", "kind") and v is not None:
                RB.append({**base, "variant": c["variant"], "p": c["p"], "kind": c["kind"], "metric": k, "value": v})
    if j.get("ref_vs_partA_max_abs") is not None:
        RB.append({**base, "variant": "ref", "p": 0.0, "kind": "ref", "metric": "ref_vs_partA_max_abs", "value": j["ref_vs_partA_max_abs"]})
    if j.get("labelfree_auc") is not None:
        RB.append({**base, "variant": "ref", "p": 0.0, "kind": "ref", "metric": "labelfree_auc", "value": j["labelfree_auc"]})
TOPID = []
for f_ in sorted((JOBS / "D").rglob("*.json")):
    j = json.load(open(f_))
    if j.get("lib_version") != X.LIB_VERSION:
        continue
    base = {k: j[k] for k in ["dataset", "seed", "model", "regime"]}
    RD += [{**base, "metric": k, "value": v} for k, v in j["summary"].items()]
    TOPID.append({**base, "top_id_feature": j.get("top_id_feature")})
RA, RB, RD, CURV, GIMP = map(pd.DataFrame, (RA, RB, RD, CURV, GIMP))
TOPID = pd.DataFrame(TOPID)
if not len(RA):
    raise RuntimeError("No finished part A jobs found: see the warnings above.")
RA.to_csv(OUT / "results_A_long.csv", index=False)
if len(RB): RB.to_csv(OUT / "results_B_long.csv", index=False)
if len(RD): RD.to_csv(OUT / "results_D_long.csv", index=False)
SA = RA.groupby(["dataset", "setting", "model", "regime", "scenario", "group", "metric"])["value"].agg(mean="mean", sd="std", n="count").reset_index()
SA.to_csv(OUT / "results_A_summary.csv", index=False)
_IA = {k: g.set_index("seed")["value"] for k, g in RA.groupby(["dataset", "setting", "model", "regime", "scenario", "group", "metric"])}
def seedvals(ds, st, m, reg, sc, grp_, met):
    return _IA.get((ds, st, m, reg, sc, grp_, met), pd.Series(dtype=float)).dropna()
def msd(*a):
    v = seedvals(*a)
    return (float(v.mean()), float(v.std()) if len(v) > 1 else np.nan, len(v)) if len(v) else (np.nan, np.nan, 0)
DS_DONE = [d for d in AVAIL if d in set(RA.dataset)]

# ---- cross-model agreement (global importance, same flows) and cross-seed stability
AGREE = []
for (ds, st, seed, sc), g in GIMP[GIMP.scenario == "within"].groupby(["dataset", "setting", "seed", "scenario"]):
    G_ = {(r.model, r.regime): r.g for r in g.itertuples()}
    for a in SER6:
        for b in SER6:
            if a in G_ and b in G_ and a != b:
                AGREE.append(dict(dataset=ds, setting=st, seed=seed, a=a, b=b, spearman=X.spearman(G_[a], G_[b])))
AGREE = pd.DataFrame(AGREE)
STAB = []
for ds in DS_DONE:
    for st in SETTINGS:
        for m, reg in SER6:
            P_ = {}
            for seed in SEEDS:
                p_ = JOBS / "A" / ds / st / f"seed{seed}" / f"{m}_{reg}.npz"
                if p_.exists():
                    z = np.load(p_); P_[seed] = (z["rows"], z["phi"])
            ss = sorted(P_)
            for i in range(len(ss)):
                for k in range(i + 1, len(ss)):
                    (ra, pa), (rb, pb) = P_[ss[i]], P_[ss[k]]
                    same = np.array_equal(ra, rb)
                    STAB.append(dict(dataset=ds, setting=st, model=m, regime=reg, pair=f"{ss[i]}-{ss[k]}", same_flows=same,
                                     local_abs=X.local_rank_similarity(pa, pb) if same else np.nan,
                                     global_spearman=X.spearman(X.global_importance(pa), X.global_importance(pb))))
STAB = pd.DataFrame(STAB)
if len(AGREE): AGREE.assign(a=AGREE.a.astype(str), b=AGREE.b.astype(str)).to_csv(OUT / "agreement_long.csv", index=False)
if len(STAB): STAB.to_csv(OUT / "stability_long.csv", index=False)
print(f"part A: {RA[['dataset','setting','seed','model','regime']].drop_duplicates().shape[0]} jobs | part B: "
      f"{RB[['dataset','seed','model']].drop_duplicates().shape[0] if len(RB) else 0} jobs | part D: "
      f"{RD[['dataset','seed','model']].drop_duplicates().shape[0] if len(RD) else 0} jobs")
""")
md(r"""
### Reproduction of Notebook 03

Every refitted model is compared with Notebook 03's saved test predictions: on the explained flows (part A) and on the whole test sample (part D's baseline without identifiers). The trees should agree to rounding. TabPFN and TabICL can differ slightly when this notebook runs on another GPU type than Notebook 03 (floating-point kernels differ between GPUs); this does not bias the comparisons inside this notebook, because every model compared here was refitted in the same session on the same GPU, and part D's baseline is refitted here too. A row outside the tolerance (|Δp| > REPRO_TOL_DP or label agreement < REPRO_MIN_AGREE) is reported as a note, not as a failure.
""")
code(r"""
GPU03 = man03.get("gpu")
def job_gpus(part, ds, st, m, reg, seeds):
    # the GPU each job actually ran on (recorded in its JSON), not the GPU of this session
    g = set()
    for sd_ in seeds:
        p_ = JOBS / part / ds / st / f"seed{sd_}" / f"{m}_{reg}.json"
        if p_.exists():
            g.add(json.load(open(p_)).get("gpu") or "CPU")
    return ", ".join(sorted(g)) if g else "unknown"
_rc = []
_a = RA[(RA.scenario == "within") & (RA.group == "all") & RA.metric.isin(["repro_max_abs_dp", "repro_label_agree"])]
for (ds, st, m, reg), g in _a.groupby(["dataset", "setting", "model", "regime"]):
    v = g.pivot_table(index="seed", columns="metric", values="value")
    _rc.append(dict(check="explained flows (part A)", dataset=ds, setting=st, model=m, regime=reg, n_seeds=len(v),
                    gpu_jobs=job_gpus("A", ds, st, m, reg, v.index),
                    max_abs_dp=float(v["repro_max_abs_dp"].max()), min_label_agree=float(v.get("repro_label_agree", pd.Series([np.nan])).min())))
if len(RD):
    _d = RD[RD.metric.isin(["repro_full_max_abs_dp", "repro_full_label_agree"])]
    for (ds, m, reg), g in _d.groupby(["dataset", "model", "regime"]):
        v = g.pivot_table(index="seed", columns="metric", values="value")
        _rc.append(dict(check="whole test sample (part D baseline)", dataset=ds, setting="dedup", model=m, regime=reg, n_seeds=len(v),
                        gpu_jobs=job_gpus("D", ds, "dedup", m, reg, v.index),
                        max_abs_dp=float(v["repro_full_max_abs_dp"].max()), min_label_agree=float(v["repro_full_label_agree"].min())))
RCHK = pd.DataFrame(_rc)
RCHK["within_tolerance"] = (RCHK.max_abs_dp <= REPRO_TOL_DP) & (RCHK.min_label_agree.fillna(1) >= REPRO_MIN_AGREE)
RCHK.insert(0, "gpu_nb03", GPU03)
RCHK["same_gpu_type"] = RCHK.gpu_jobs == str(GPU03)
RCHK.to_csv(OUT / "reproduction_check.csv", index=False)
_g = sorted(set(RCHK.gpu_jobs)) if len(RCHK) else []
print(f"Notebook 03 ran on {GPU03}; the jobs of this notebook ran on: {', '.join(_g)} (this session: {GPU or 'CPU'})")
if any(g_ != str(GPU03) for g_ in _g):
    print("  jobs on another GPU type than Notebook 03: small foundation-model differences from Notebook 03 are expected there")
display(RCHK.groupby(["check", "gpu_jobs", "model", "regime"]).agg(max_abs_dp=("max_abs_dp", "max"), min_label_agree=("min_label_agree", "min"),
                                                                   within_tolerance=("within_tolerance", "all")))
for r_ in RCHK[~RCHK.within_tolerance].itertuples():
    warn(f"reproduction {r_.dataset}/{r_.setting}/{r_.model}_{r_.regime}",
         f"{r_.check}: max |Δp| = {r_.max_abs_dp:.3g}, label agreement = {r_.min_label_agree*100:.2f} % vs Notebook 03 "
         f"(tolerance {REPRO_TOL_DP:g} / {REPRO_MIN_AGREE*100:.0f} %; GPU: Notebook 03 {GPU03}, these jobs {r_.gpu_jobs})" +
         ("; a tree outside the tolerance is NOT explained by the GPU type: check the refit" if r_.model in TREES else
          ("; same GPU type as Notebook 03, so this is run-to-run non-determinism of the foundation model" if r_.same_gpu_type else
           "; different GPU type from Notebook 03 (expected)")), level="note")
print(f"{int(RCHK.within_tolerance.sum())}/{len(RCHK)} reproduction rows within tolerance -> {OUT / 'reproduction_check.csv'}")
""")

# =====================================================================================
md(r"""
## 9. Figures (600 dpi PNG + vector PDF + SVG)

Same style rules and automatic QC as Notebooks 03 and 04: journal widths (90 / 140 / 190 mm), text ≥ 7 pt at printed size, pure black opaque text, colour-blind-safe palette with a second cue per series (marker shape; trees on the matched context are hollow and dashed). Error bars are ±1 SD over seeds. Each figure is shown in its own cell (downscaled for the screen; the 600 dpi files are on Drive).
""")
code(r"""
import matplotlib
import matplotlib.pyplot as plt
FONT = L.set_pub_style()
print("font:", FONT)
QC = []
lab = L.model_label
def title_overlaps(fig):
    # axes titles, legends and figure-level labels must not overlap each other (as in Notebook 04)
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
    # neighbouring tick labels must keep a visible gap (labels that only touch read as one, e.g. '0.250.5')
    for ax in fig.axes:
        for which, tl in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            labs = [l for l in tl if l.get_visible() and l.get_text().strip()]
            if which == "x":
                labs = sorted(labs, key=lambda l: l.get_window_extent(rend).x0)
            else:
                labs = sorted(labs, key=lambda l: l.get_window_extent(rend).y0)
            for l1, l2 in zip(labs[:-1], labs[1:]):
                b1, b2 = l1.get_window_extent(rend), l2.get_window_extent(rend)
                gap = (b2.x0 - b1.x1) if which == "x" else (b2.y0 - b1.y1)
                if (which == "x" and abs(l1.get_rotation()) % 180 == 0 or which == "y") and gap < 0.25 * l1.get_fontsize() * fig.dpi / 72:
                    out.append(f"{which} tick labels '{l1.get_text()}' and '{l2.get_text()}' touch in '{ax.get_title()[:25]}'")
                    break
    return out
def save(fig, name):
    extra = title_overlaps(fig)
    rec = L.save_fig(fig, FIG / name, qc_log=QC)
    if extra:
        rec["qc_pass"] = False
        rec["issues"] = "; ".join([x for x in [rec.get("issues", "")] + extra if x])
    return rec
def dot_rows(ax, rowlabels, getter, ser, xlab, ref=None, dodge=0.66):
    dy = np.linspace(-dodge / 2, dodge / 2, len(ser))
    for k, (m, reg) in enumerate(ser):
        vals = [getter(m, reg, i) for i in range(len(rowlabels))]
        mu = np.array([v[0] for v in vals], float)
        if all(len(v) == 3 for v in vals):      # (mean, min, max): asymmetric bar = range over seeds
            lo = np.array([v[1] for v in vals], float); hi = np.array([v[2] for v in vals], float)
            xerr = np.nan_to_num(np.vstack([mu - lo, hi - mu]))
        else:                                    # (mean, SD)
            xerr = np.nan_to_num(np.array([v[1] for v in vals], float))
        st_ = L.series_style(m, reg)
        ax.errorbar(mu, np.arange(len(rowlabels)) + dy[k], xerr=xerr, fmt=st_["marker"], color=st_["color"],
                    markerfacecolor=st_["markerfacecolor"], markeredgecolor=st_["color"], markeredgewidth=1.2, markersize=5.0,
                    elinewidth=1.1, capsize=1.8, label=lab(m, reg))
    if ref is not None:
        ax.axvline(ref, color="black", lw=1.0, ls=(0, (4, 2)))
    ax.set_yticks(range(len(rowlabels))); ax.set_yticklabels(rowlabels)
    ax.set_ylim(len(rowlabels) - 0.5, -0.5); ax.set_xlabel(xlab); ax.grid(axis="y", visible=False)
def legend_below(fig, ser, ncol=3, y=None, handles=None):
    # legend centred below the panels, with exactly the space it needs (tight_layout is applied here)
    hs = handles or L.legend_handles([(m, reg, lab(m, reg)) for m, reg in ser])
    nrow = int(np.ceil(len(hs) / ncol))
    H = fig.get_size_inches()[1]
    lh = 0.19 * nrow + 0.12                     # inches
    fig.tight_layout(rect=(0, (lh + 0.04) / H, 1, 1))
    return fig.legend(handles=hs, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), frameon=True)
def short(ds): return L.DATASET_SHORT.get(ds, ds)
""")

md(r"""
### Figure 1. Faithfulness gain of SHAP over random feature orders (attack flows)

ΔDel = deletion AUC with random orders − deletion AUC in SHAP order; ΔIns = insertion AUC in SHAP order − insertion AUC with random orders; percentage points of the predicted-class probability. Larger is more faithful; 0 (dashed) = no better than random. Mean ± SD over seeds.
""")
code(r"""
def fig1():
    rows = [(ds, st) for st in SETTINGS for ds in DS_DONE]
    if not rows:
        return None
    labels = [f"{short(ds)} · {L.SETTING_SHORT[st]}" for ds, st in rows]
    fig, axes = plt.subplots(1, 2, figsize=(L.WIDTH_2COL, 0.34 * len(rows) + 1.75), sharey=True)
    for ax, met, t in zip(axes, ["ddel", "dins"], ["(a) Deletion gain", "(b) Insertion gain"]):
        def get(m, reg, i, met=met):
            mu, sd, n = msd(rows[i][0], rows[i][1], m, reg, "within", "attack", met)
            return mu * 100, sd * 100
        dot_rows(ax, labels, get, SER6, f"{'ΔDel' if met == 'ddel' else 'ΔIns'} (pp)", ref=0)
        ax.set_title(t, loc="left")
    legend_below(fig, SER6, ncol=3)
    return save(fig, "fig1_faithfulness_gain")
r_ = fig1(); print(r_)
""")

md(r"""
### Figure 2. Deletion curves on the deduplicated split (attack flows)

Predicted-class probability as features are replaced by background values, in SHAP order (solid) and in random order (dotted, same colour); mean over the explained attack flows and seeds. A faithful explanation makes the solid curve fall faster.
""")
code(r"""
def fig2():
    ser = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
    dss = [d for d in DS_DONE if len(CURV) and ((CURV.dataset == d) & (CURV.setting == "dedup")).any()]
    if not dss:
        return None
    ncol = 3; nrow = int(np.ceil((len(dss) + 1) / ncol))   # one spare panel holds the legend
    fig, axes = plt.subplots(nrow, ncol, figsize=(L.WIDTH_2COL, 2.05 * nrow), squeeze=False)
    axes = axes.ravel()
    for i, ds in enumerate(dss):
        ax = axes[i]
        for m, reg in ser:
            s = CURV[(CURV.dataset == ds) & (CURV.setting == "dedup") & (CURV.model == m) & (CURV.regime == reg)]
            if not len(s):
                continue
            x = np.array(s.x.iloc[0]); st_ = L.series_style(m, reg)
            ax.plot(x * 100, np.mean(np.stack(s.del_shap.to_numpy()), 0), color=st_["color"], lw=1.6, ls="-")
            ax.plot(x * 100, np.mean(np.stack(s.del_rand.to_numpy()), 0), color=st_["color"], lw=1.2, ls=(0, (1.2, 1.6)))
        ax.set_title(f"({'abcdefgh'[i]}) {short(ds)}", loc="left")
        ax.set_xlabel("Features removed (%)"); ax.set_ylim(-0.02, 1.02)
        if i % ncol == 0:
            ax.set_ylabel("p(predicted class)")
    for ax in axes[len(dss):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], color=L.MODEL_COLORS[m], lw=1.6, label=lab(m, reg)) for m, reg in ser]
    hs += [Line2D([0], [0], color="black", lw=1.6, label="SHAP order"), Line2D([0], [0], color="black", lw=1.2, ls=(0, (1.2, 1.6)), label="random order")]
    axes[len(dss)].legend(handles=hs, loc="center", frameon=True)
    fig.tight_layout()
    return save(fig, "fig2_deletion_curves")
r_ = fig2(); print(r_)
""")

md(r"""
### Figure 3. Context-label randomisation test (deduplicated split)

Top: similarity of the explanations of the randomised model to those of the original model (mean over flows of the Spearman correlation of |SHAP|), against the fraction of labels permuted. At 0 the point with a bar is the null distribution: contexts resampled from the training part with their true labels (mean, bar = minimum to maximum over resamples and seeds); in the bottom row 0 is the original model. A sanity check passes when the similarity falls below the null range as labels are randomised. Bottom: ROC-AUC of the same models on Notebook 03's test sample, mean over seeds with the range (minimum to maximum) as a bar. The trees are retrained on the same permuted labels. The doses are drawn equally spaced.

At p = 1 the foundation models' output collapses to an almost constant value (see the SD of p(attack) in Table 9), and their ROC-AUC then changes direction between seeds. It reflects which way a near-constant output happens to tilt for one permutation, not any information the model has, and is not interpreted; the collapse itself (output SD, magnitude ratio in Table 3) is the result to report.
""")
code(r"""
def bvals(ds, m, reg, variant_kind, p_, metric):
    if not len(RB):
        return pd.Series(dtype=float)
    s = RB[(RB.dataset == ds) & (RB.model == m) & (RB.regime == reg) & (RB.metric == metric)]
    s = s[s.kind == variant_kind] if variant_kind != "dose" else s[(s.kind == "dose") & np.isclose(s.p, p_)]
    return s.value.astype(float)
def fig3():
    dss = [d for d in DS_DONE if len(RB) and (RB.dataset == d).any()]
    if not dss:
        return None
    fig, axes = plt.subplots(2, len(dss), figsize=(L.WIDTH_2COL, 4.6), squeeze=False, sharex=True)
    xs = [0.0] + list(RAND_DOSES)
    xpos = np.arange(len(xs), dtype=float)            # doses equally spaced, so the tick labels never collide
    off = np.linspace(-0.14, 0.14, len(SER4))
    lo_ = {0: [-0.3], 1: [0.3]}
    for j, ds in enumerate(dss):
        for row, met in enumerate(["local_abs_spearman", "roc_auc"]):
            ax = axes[row, j]
            for k, (m, reg) in enumerate(SER4):
                st_ = L.series_style(m, reg)
                y0 = bvals(ds, m, reg, "null" if met != "roc_auc" else "ref", 0, met)
                vv = [y0] + [bvals(ds, m, reg, "dose", p_, met) for p_ in RAND_DOSES]
                ys = [v.mean() if len(v) else np.nan for v in vv]
                ax.plot(xpos + off[k], ys, color=st_["color"], ls=st_["linestyle"], lw=1.3, marker=st_["marker"], ms=4.5,
                        markerfacecolor=st_["markerfacecolor"], markeredgecolor=st_["color"])
                lo_[row] += [v.min() for v in vv if len(v)]
                if met == "roc_auc":                    # range over seeds at each dose (it can be wide at p = 1)
                    for x_, v in zip(xpos[1:], vv[1:]):
                        if len(v) > 1:
                            ax.errorbar([x_ + off[k]], [v.mean()], yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none",
                                        ecolor=st_["color"], elinewidth=1.0, capsize=1.8)
                if met != "roc_auc" and len(y0):
                    ax.errorbar([off[k]], [y0.mean()], yerr=[[y0.mean() - y0.min()], [y0.max() - y0.mean()]], fmt="none",
                                ecolor=st_["color"], elinewidth=1.1, capsize=2)
            if row == 0:
                ax.set_title(f"({'abcdefgh'[j]}) {short(ds)}", loc="left")
            else:
                ax.set_xlabel("Labels permuted")
            ax.set_xticks(xpos); ax.set_xticklabels([f"{x:g}" for x in xs]); ax.set_xlim(-0.45, xpos[-1] + 0.45)
    for row in (0, 1):                                  # common y range per row, from the data (nothing clipped)
        ymin = np.nanmin(lo_[row])
        for ax in axes[row]:
            ax.set_ylim((min(-0.3, np.floor(ymin * 10) / 10 - 0.05), 1.05) if row == 0 else (max(0.0, min(0.3, np.floor(ymin * 10) / 10 - 0.02)), 1.02))
    axes[0, 0].set_ylabel("|SHAP| rank similarity"); axes[1, 0].set_ylabel("ROC-AUC")
    legend_below(fig, SER4, ncol=4)
    return save(fig, "fig3_label_randomisation")
r_ = fig3(); print(r_)
""")

md(r"""
### Figure 4. Attribution share of the testbed-specific NetFlow fields

Share of the total mean |SHAP| that falls on TTL, retransmission and ICMP fields, within the training network (deduplicated and temporal splits) and when the deduplicated-split model is applied to another network (→ target). The dashed line is their share of the features. Mean over seeds; the bar is the range (minimum to maximum) over seeds, because a share is bounded by 0 and 100.
""")
code(r"""
def fig4():
    rows = []
    for ds in [d for d in DS_DONE if d in NETFLOW]:
        rows += [(ds, "dedup", "within"), (ds, "temporal_forward", "within")]
        rows += [(ds, "dedup", f"cross:{t}") for t in NF_AVAIL if t != ds and len(seedvals(ds, "dedup", "xgboost", "full", f"cross:{t}", "all", "testbed_share"))]
    if not rows:
        return None
    labels = [f"{short(ds)} · {L.SETTING_SHORT[st]}" if sc == "within" else f"{short(ds)} → {short(sc[6:])}" for ds, st, sc in rows]
    fig, ax = plt.subplots(figsize=(L.WIDTH_15COL, 0.30 * len(rows) + 1.75))
    def get(m, reg, i):
        ds, st, sc = rows[i]
        v = seedvals(ds, st, m, reg, sc, "all", "testbed_share") * 100
        return (v.mean(), v.min(), v.max()) if len(v) else (np.nan, np.nan, np.nan)
    ref = msd(rows[0][0], "dedup", "xgboost", "full", "within", "all", "testbed_feature_share")[0]
    dot_rows(ax, labels, get, SER6, "Share of total |SHAP| (%)", ref=ref * 100 if np.isfinite(ref) else None)
    legend_below(fig, SER6, ncol=2)
    return save(fig, "fig4_testbed_share")
r_ = fig4(); print(r_)
""")

md(r"""
### Figure 5. Identifier shortcut (deduplicated split, matched context)

(a) Share of the total mean |SHAP| that falls on identifiers (IP addresses, ports, timestamps) when they are allowed as features; the dashed line is their share of the features (approximately; it differs slightly by dataset). (b) Change in Macro-F1 from adding them (with − without, same context and test sample). Mean over seeds; the bar is the range (minimum to maximum) over seeds.
""")
code(r"""
def dvals(ds, m, reg, metric):
    if not len(RD):
        return pd.Series(dtype=float)
    return RD[(RD.dataset == ds) & (RD.model == m) & (RD.regime == reg) & (RD.metric == metric)].value.astype(float)
def dmsd(ds, m, reg, metric, scale=100):
    v = dvals(ds, m, reg, metric).dropna()
    return (v.mean() * scale, v.std() * scale if len(v) > 1 else np.nan) if len(v) else (np.nan, np.nan)
def drange(ds, m, reg, metric, scale=100):
    v = dvals(ds, m, reg, metric).dropna() * scale
    return (v.mean(), v.min(), v.max()) if len(v) else (np.nan, np.nan, np.nan)
def fig5():
    dss = [d for d in DS_DONE if len(RD) and (RD.dataset == d).any()]
    if not dss:
        return None
    labels = [short(d) for d in dss]
    fig, axes = plt.subplots(1, 2, figsize=(L.WIDTH_2COL, 0.42 * len(dss) + 1.6), sharey=True)
    dot_rows(axes[0], labels, lambda m, reg, i: drange(dss[i], m, reg, "id_share"), SER4, "Identifier share of |SHAP| (%)",
             ref=float(np.nanmean([dvals(d, "xgboost", MAIN_N, "id_feature_share").mean() for d in dss])) * 100)
    dot_rows(axes[1], labels, lambda m, reg, i: drange(dss[i], m, reg, "delta_macro_f1"), SER4, "ΔMacro-F1 with identifiers (pp)", ref=0)
    axes[0].set_title("(a) Reliance on identifiers", loc="left"); axes[1].set_title("(b) Accuracy change", loc="left")
    legend_below(fig, SER4, ncol=4)
    return save(fig, "fig5_identifier_shortcut")
r_ = fig5(); print(r_)
""")

md(r"""
### Figure 6. Do the models rely on the same features, and are explanations stable across seeds?

(a) Spearman correlation between the global importances (mean |SHAP|) of two models on the same flows, deduplicated split, mean over datasets and seeds. (b) Cross-seed stability on the temporal split, where every seed explains the same flows: mean over flows and seed pairs of the Spearman correlation of |SHAP|. For the foundation models a new seed means a new context sample; for the trees, new subsampling (and, for full-data trees, a new capped training sample).
""")
code(r"""
def fig6():
    if not len(AGREE):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(L.WIDTH_2COL, 3.5), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    A_ = AGREE[AGREE.setting == "dedup"]
    Mx = np.full((len(SER6), len(SER6)), np.nan)
    for i, a in enumerate(SER6):
        for k, b in enumerate(SER6):
            if i == k:
                Mx[i, k] = 1.0
            else:
                v = A_[(A_.a == a) & (A_.b == b)].spearman
                Mx[i, k] = v.mean() if len(v) else np.nan
    cmap = plt.get_cmap("Blues"); norm = matplotlib.colors.Normalize(0, 1)
    ax.imshow(Mx, cmap=cmap, norm=norm)
    short_l = ["XGB full", "LGBM full", f"XGB {L._fmt_n(N_CTX)}", f"LGBM {L._fmt_n(N_CTX)}", "TabPFN", "TabICL"]
    ax.set_xticks(range(len(SER6))); ax.set_xticklabels(short_l, rotation=45, ha="right")
    ax.set_yticks(range(len(SER6))); ax.set_yticklabels(short_l); ax.grid(False)
    for i in range(len(SER6)):
        for k in range(len(SER6)):
            if np.isfinite(Mx[i, k]):
                ax.text(k, i, f"{Mx[i, k]:.2f}", ha="center", va="center", fontsize=7.5, color=L.text_color_on(cmap, norm, Mx[i, k]))
    ax.set_title("(a) Agreement (dedup.)", loc="left")
    S_ = STAB[(STAB.setting == "temporal_forward") & STAB.same_flows] if len(STAB) else pd.DataFrame()
    dss = [d for d in DS_DONE if len(S_) and (S_.dataset == d).any()]
    if dss:
        def get(m, reg, i):
            v = S_[(S_.dataset == dss[i]) & (S_.model == m) & (S_.regime == reg)].local_abs.dropna()
            return (v.mean(), v.std() if len(v) > 1 else np.nan) if len(v) else (np.nan, np.nan)
        dot_rows(axes[1], [short(d) for d in dss], get, SER6, "Cross-seed |SHAP| rank similarity")
        axes[1].set_xlim(right=1.02)
    else:
        axes[1].axis("off")
    axes[1].set_title("(b) Stability (temporal)", loc="left")
    legend_below(fig, SER6, ncol=3)
    return save(fig, "fig6_agreement_stability")
r_ = fig6(); print(r_)
""")

# =====================================================================================
md(r"""
## 10. Tables (CSV, LaTeX booktabs, Word)

Each table is written as `.csv` (UTF-8 with BOM), `.tex` (booktabs) and `.docx` (journal style), appended to `nb05_all_tables.docx`, and shown in its own cell. Values are mean ± SD over seeds unless stated. Bold = best in the block (same dataset and setting), decided on unrounded means, only where "best" is meaningful.
""")
code(r"""
DOC_T = L.new_docx("Notebook 05 tables" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""), landscape=True)
TABS = []
def widen_last_table(doc, max_scale=1.5):
    # nb03_lib sizes columns from a character-count estimate, which is too tight for upper-case names such as
    # 'UNSW-NB15'. A table narrower than the page is widened proportionally (at most 1.5x), so such names do not wrap.
    from docx.shared import Emu
    if not doc.tables:
        return
    t, sec = doc.tables[-1], doc.sections[-1]
    avail = sec.page_width - sec.left_margin - sec.right_margin
    ws = [c.width or 0 for c in t.columns]
    tot = sum(ws)
    if not tot or tot >= avail:
        return
    k = min(max_scale, avail / tot)
    for j, col in enumerate(t.columns):
        nw = Emu(int(ws[j] * k)); col.width = nw
        for cell in col.cells:
            cell.width = nw
def emit(df, bold, stem, caption, note=None, landscape=True, group_col="Dataset"):
    if df is None or not len(df):
        print(f"{stem}: no data"); return
    if SMOKE_TEST:
        caption = "[SMOKE TEST, not results] " + caption
    L.export_table(df, TAB / stem, caption, bold=bold, note=note, group_col=group_col if group_col in df.columns else None,
                   docs=[DOC_T], landscape=landscape)
    widen_last_table(DOC_T)
    import docx as _docx
    d1 = _docx.Document(str(TAB / f"{stem}.docx")); widen_last_table(d1); d1.save(str(TAB / f"{stem}.docx"))
    tex = TAB / f"{stem}.tex"
    if tex.exists():
        t_ = tex.read_text(encoding="utf-8")
        for a_, b_ in [("→", r"$\rightarrow$"), ("|", r"$|$"), ("ρ", r"$\rho$")]:
            t_ = t_.replace(a_, b_)
        tex.write_text(t_, encoding="utf-8")
    TABS.append(stem)
    L.show_table(df, caption, bold, note)
    DOC_T.save(TAB / "nb05_all_tables.docx")
fmt = L.fmt_pm
def bold_best(df, cols, keys=("Dataset", "Setting"), higher=True, raw=None):
    # raw: dict col -> list of unrounded means aligned with df rows
    b = pd.DataFrame(False, index=df.index, columns=df.columns)
    if raw is None:
        return b
    for c in cols:
        v = pd.Series(raw[c], index=df.index, dtype=float)
        for _, idx in df.groupby(list(keys)).groups.items():
            vv = v.loc[idx]
            if vv.notna().any():
                b.loc[(vv.idxmax() if higher else vv.idxmin()), c] = True
    return b
""")
code(r"""
# Table 1: faithfulness (attack flows)
def table1():
    out, raw = [], {"ΔDel (pp)": [], "ΔIns (pp)": []}
    for st in SETTINGS:
        for ds in DS_DONE:
            for m, reg in SER6:
                g = lambda met: msd(ds, st, m, reg, "within", "attack", met)
                if not g("ddel")[2]:
                    continue
                out.append({"Dataset": short(ds), "Setting": L.SETTING_NAMES[st], "Model": lab(m, reg),
                            "Del. AUC, SHAP": fmt(*g("del_auc_shap")[:2]), "Del. AUC, random": fmt(*g("del_auc_rand")[:2]),
                            "ΔDel (pp)": fmt(*g("ddel")[:2]), "Ins. AUC, SHAP": fmt(*g("ins_auc_shap")[:2]),
                            "Ins. AUC, random": fmt(*g("ins_auc_rand")[:2]), "ΔIns (pp)": fmt(*g("dins")[:2]),
                            "SHAP beats random (%)": fmt(*g("beats_random_del")[:2], 100, 0),
                            "Informative (%)": fmt(*g("informative_share")[:2], 100, 0)})
                raw["ΔDel (pp)"].append(g("ddel")[0]); raw["ΔIns (pp)"].append(g("dins")[0])
    df = pd.DataFrame(out)
    return df, (bold_best(df, ["ΔDel (pp)", "ΔIns (pp)"], raw=raw) if len(df) else None)
df, b = table1()
emit(df, b, "table1_faithfulness", "Table 1. Deletion and insertion faithfulness of SHAP attributions (binary task, explained attack flows).",
     f"AUCs of the predicted-class probability (%) over the fraction of features removed or inserted. ΔDel = AUC(random) − AUC(SHAP) for deletion, "
     f"ΔIns = AUC(SHAP) − AUC(random) for insertion; larger = more faithful. 'SHAP beats random' = flows with ΔDel > 0. 'Informative' = flows whose "
     f"predicted-class probability differs from that at the background by at least {MIN_EFFECT:g} (on the others, no ordering can matter). "
     f"{N_EXPLAIN // 2} attack flows per seed, equal per family; {len(SEEDS)} seeds; the same flows, permutations and background rows for every model.")
""")
code(r"""
# Table 2: paired differences foundation model - best tree (faithfulness gains), inference over explained flows
def flow_gains(ds, st, m, reg, seed):
    p_ = JOBS / "A" / ds / st / f"seed{seed}" / f"{m}_{reg}.npz"
    if not p_.exists():
        return None
    z = np.load(p_)
    att = z["y"] == 1
    return pd.DataFrame({"ddel": (z["del_rand"] - z["del_shap"])[att], "dins": (z["ins_shap"] - z["ins_rand"])[att]}, index=z["rows"][att])
def table2():
    out, pv = [], []
    for st in SETTINGS:
        for ds in DS_DONE:
            for tfm in TFMS:
                for treg in ["full", MAIN_N]:
                    for met in ["ddel", "dins"]:
                        a = seedvals(ds, st, tfm, MAIN_N, "within", "attack", met)
                        bt, bmu = None, -np.inf
                        for t in TREES:
                            v = seedvals(ds, st, t, treg, "within", "attack", met)
                            if len(v) and v.mean() > bmu:
                                bt, bmu = t, v.mean()
                        if bt is None or not len(a):
                            continue
                        groups, wins, nseed = [], 0, 0
                        for seed in SEEDS:
                            fa, fb = flow_gains(ds, st, tfm, MAIN_N, seed), flow_gains(ds, st, bt, treg, seed)
                            if fa is None or fb is None:
                                continue
                            if not fa.index.equals(fb.index):
                                raise RuntimeError(f"Table 2: {ds}/{st}/seed{seed}: {tfm} and {bt} explained different flows")
                            d = (fa[met] - fb[met]).to_numpy()
                            groups.append(d); nseed += 1; wins += int(np.nanmean(d) > 0)
                        if not groups:
                            continue
                        key = zlib.crc32(f"t2|{ds}|{st}|{tfm}|{treg}|{met}".encode())
                        mu = X.stratified_mean(groups)
                        lo, hi = X.stratified_bootstrap_ci(groups, TABLE2_BOOT, rng=np.random.default_rng(key))
                        p_ = X.signflip_p(groups, TABLE2_PERM, rng=np.random.default_rng(key + 1))
                        pv.append(p_)
                        out.append({"Dataset": short(ds), "Setting": L.SETTING_NAMES[st], "Foundation model": L.MODEL_NAMES[tfm],
                                    "Reference": f"best tree ({'full data' if treg == 'full' else L._fmt_n(N_CTX) + ' rows'})",
                                    "Gain": "ΔDel" if met == "ddel" else "ΔIns", "Best tree": L.MODEL_NAMES[bt],
                                    "Δ (pp)": f"{mu*100:+.2f}" if np.isfinite(mu) else "–",
                                    "95% CI (pp)": f"[{lo*100:+.2f}, {hi*100:+.2f}]" if np.isfinite(lo) else "–",
                                    "Flows": int(sum(len(g_) for g_ in groups)), "Seeds won": f"{wins}/{nseed}",
                                    "p": ("–" if not np.isfinite(p_) else (f"{p_:.3f}" if p_ >= 0.001 else "<0.001"))})
    df = pd.DataFrame(out)
    if len(df):
        df["Holm p"] = [("–" if not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")) for p in X.holm(pv)]
    return df, None
df, b = table2()
emit(df, b, "table2_faithfulness_paired", "Table 2. Faithfulness gain of each foundation model minus that of the best tree ensemble (attack flows).",
     "Δ = foundation model − best tree on the same explained attack flow (same permutations and background rows); mean of the per-seed means. "
     f"95% CI: bootstrap over flows, resampled within each seed ({TABLE2_BOOT} resamples). p: two-sided paired sign-flip randomisation test "
     f"within seeds ({TABLE2_PERM} permutations); Holm adjustment over all rows of the table. The inference is over explained flows and is "
     f"conditional on the fitted models: variation between training seeds is not part of the interval; 'Seeds won' shows it ({len(SEEDS)} seeds). "
     "The best tree is chosen per row by its mean gain, which favours the trees. Faithfulness depends on the model's response surface as well as "
     "on the explainer, so a difference is a property of the (model, explainer) pair.")
""")
code(r"""
# Table 3: context-label randomisation test
def table3():
    if not len(RB):
        return None, None
    out = []
    for ds in DS_DONE:
        for m, reg in SER4:
            s = RB[(RB.dataset == ds) & (RB.model == m) & (RB.regime == reg)]
            if not len(s):
                continue
            nul = bvals(ds, m, reg, "null", 0, "local_abs_spearman")
            row = {"Dataset": short(ds), "Model": lab(m, reg),
                   "Null similarity [min–max]": f"{nul.mean():.2f} [{nul.min():.2f}–{nul.max():.2f}]" if len(nul) else "–"}
            for p_ in RAND_DOSES:
                v = bvals(ds, m, reg, "dose", p_, "local_abs_spearman")
                row[f"Similarity, p = {p_:g}"] = f"{v.mean():.2f}" if len(v) else "–"
            r0 = bvals(ds, m, reg, "ref", 0, "roc_auc")
            row["ROC-AUC, original"] = f"{r0.mean()*100:.1f}" if len(r0) else "–"
            for p_ in RAND_DOSES:
                v = bvals(ds, m, reg, "dose", p_, "roc_auc")
                rng_ = f" [{v.min()*100:.0f}–{v.max()*100:.0f}]" if len(v) > 1 and p_ == max(RAND_DOSES) else ""
                row[f"ROC-AUC, p = {p_:g}"] = (f"{v.mean()*100:.1f}" + rng_) if len(v) else "–"
            pmax = max(RAND_DOSES)
            v1 = bvals(ds, m, reg, "dose", pmax, "local_abs_spearman")
            mr = bvals(ds, m, reg, "dose", pmax, "magnitude_ratio")
            row[f"Magnitude ratio, p = {pmax:g}"] = f"{mr.mean():.2f}" if len(mr) else "–"
            row["Passes"] = ("yes" if (len(v1) and len(nul) and v1.max() < nul.min()) else "no") if len(v1) else "–"
            out.append(row)
    return pd.DataFrame(out), None
df, b = table3()
emit(df, b, "table3_label_randomisation", "Table 3. Context-label randomisation test (data-randomisation test of Adebayo et al., 2018), deduplicated split.",
     f"Similarity = mean over {N_EXPLAIN_RAND} explained flows of the Spearman correlation between |SHAP| of the original model and of the model "
     f"fitted on labels of which a fraction p was permuted (class counts kept). Null = the same similarity for {RAND_NULL} contexts per seed resampled "
     f"from the training part with true labels. ROC-AUC (%) on a stratified part of Notebook 03's test sample. Magnitude ratio = total |SHAP| relative "
     f"to the original. ROC-AUC at the largest p: mean [min–max over seeds]. For the foundation models it changes direction between seeds while their output is almost constant (Table 9), so it is not interpreted. 'Passes' (provisional criterion, DECISION) = at p = {max(RAND_DOSES):g} the similarity is below the minimum of the null in every seed. "
     f"Means over {len(RAND_SEEDS)} seed(s); trees retrained on the same permuted labels with Notebook 03's hyperparameters.")
""")
code(r"""
# Table 4: testbed-feature attribution share (NetFlow)
def table4():
    out = []
    for ds in [d for d in DS_DONE if d in NETFLOW]:
        scen = [("dedup", "within"), ("temporal_forward", "within")] + [("dedup", f"cross:{t}") for t in NF_AVAIL if t != ds]
        ref = msd(ds, "dedup", "xgboost", "full", "within", "all", "testbed_feature_share")[0]
        for st, sc in scen:
            row = {"Dataset": short(ds), "Applied to": (L.SETTING_NAMES[st] if sc == "within" else f"→ {short(sc[6:])}"),
                   "Feature share (%)": f"{ref*100:.1f}" if np.isfinite(ref) else "–"}
            anyv = False
            for m, reg in SER6:
                mu, sd, n = msd(ds, st, m, reg, sc, "all", "testbed_share")
                row[lab(m, reg)] = fmt(mu, sd, 100, 1) if n else "–"; anyv |= bool(n)
            if anyv:
                out.append(row)
    return pd.DataFrame(out), None
df, b = table4()
emit(df, b, "table4_testbed_share", "Table 4. Share (%) of the total mean |SHAP| carried by the testbed-specific NetFlow fields (TTL, retransmission, ICMP).",
     "Within = the training network's own test flows; → target = the deduplicated-split model applied to another network's flows "
     f"(cross-network explanations for {len(CROSS_SEEDS)} seed(s), {N_EXPLAIN_CROSS} flows). Feature share = the fields' share of the features. "
     "Background rows are always from the training network.")
""")
code(r"""
# Table 5: identifier shortcut
def table5():
    if not len(RD):
        return None, None
    out = []
    for ds in DS_DONE:
        for m, reg in SER4:
            if not len(dvals(ds, m, reg, "id_share")):
                continue
            t_ = TOPID[(TOPID.dataset == ds) & (TOPID.model == m)].top_id_feature
            out.append({"Dataset": short(ds), "Model": lab(m, reg),
                        "Macro-F1 without identifiers": fmt(*dmsd(ds, m, reg, "macro_f1_no_id", 1), 100, 2),
                        "Same, Notebook 03": fmt(*dmsd(ds, m, reg, "macro_f1_no_id_nb03", 1), 100, 2),
                        "Macro-F1 with identifiers": fmt(*dmsd(ds, m, reg, "macro_f1_with_id", 1), 100, 2),
                        "Δ (pp)": fmt(*dmsd(ds, m, reg, "delta_macro_f1", 1), 100, 2),
                        "Identifier share of |SHAP| (%)": fmt(*dmsd(ds, m, reg, "id_share", 1), 100, 1),
                        "Identifier feature share (%)": f"{dvals(ds, m, reg, 'id_feature_share').mean()*100:.1f}",
                        "Top identifier": (t_.mode().iloc[0] if len(t_.dropna()) else "–")})
    return pd.DataFrame(out), None
df, b = table5()
emit(df, b, "table5_identifier_shortcut", "Table 5. Identifier shortcut: matched-context models with identifiers (IPs, ports, timestamps) added as features, deduplicated split.",
     "Without identifiers = refitted here on this GPU with Notebook 03's context, seed, hyperparameters and test sample (Notebook 03's own value "
     "alongside, for reference); with identifiers = refitted here (trees re-tuned on the context as in Notebook 03); Δ = with − without, both from this run. Identifier share = share of the total mean |SHAP| over {N_EXPLAIN_ID} flows. Top identifier = most frequent across seeds. "
     f"{len(ID_SEEDS)} seed(s). On the deduplicated split identifiers can still encode the capture schedule, so a gain is not evidence of generalisation.")
""")
code(r"""
# Table 6: top features
def table6():
    out = []
    for ds in DS_DONE:
        feats = FEATS.get(ds, [])
        for m, reg in SER6:
            g = GIMP[(GIMP.dataset == ds) & (GIMP.setting == "dedup") & (GIMP.scenario == "within") & (GIMP.model == m) & (GIMP.regime == reg)]
            if not len(g):
                continue
            G_ = np.mean([v / v.sum() if v.sum() > 0 else v for v in g.g], 0)
            top = np.argsort(-G_)[:TOPK]
            row = {"Dataset": short(ds), "Model": lab(m, reg)}
            for k_, i in enumerate(top):
                row[f"Rank {k_ + 1}"] = f"{feats[i]} ({G_[i]*100:.0f})"
            out.append(row)
    return pd.DataFrame(out), None
df, b = table6()
emit(df, b, "table6_top_features", f"Table 6. The {TOPK} features with the largest mean |SHAP| (deduplicated split, all explained flows).",
     "In brackets: share (%) of the total mean |SHAP|, averaged over seeds after normalising each seed's importances to sum to 1.")
""")
code(r"""
# Table 7: agreement, stability, estimator precision and reproduction of Notebook 03
def table7():
    out = []
    for st in SETTINGS:
        for ds in DS_DONE:
            for m, reg in SER6:
                if not msd(ds, st, m, reg, "within", "all", "repro_max_abs_dp")[2]:
                    continue
                ag = AGREE[(AGREE.dataset == ds) & (AGREE.setting == st) & (AGREE.a == (m, reg))].spearman if len(AGREE) else pd.Series(dtype=float)
                sb = STAB[(STAB.dataset == ds) & (STAB.setting == st) & (STAB.model == m) & (STAB.regime == reg)] if len(STAB) else pd.DataFrame()
                rp = seedvals(ds, st, m, reg, "within", "all", "repro_max_abs_dp")
                la = seedvals(ds, st, m, reg, "within", "all", "repro_label_agree")
                ef = seedvals(ds, st, m, reg, "within", "all", "efficiency_max_err")
                out.append({"Dataset": short(ds), "Setting": L.SETTING_NAMES[st], "Model": lab(m, reg),
                            "Agreement with the other models (ρ)": f"{ag.mean():.2f}" if len(ag) else "–",
                            "Cross-seed stability, same flows (ρ)": (f"{sb.local_abs.mean():.2f}" if len(sb) and sb.local_abs.notna().any() else "–"),
                            "Cross-seed global ρ": (f"{sb.global_spearman.mean():.2f}" if len(sb) and sb.global_spearman.notna().any() else "–"),
                            "Top-5 SHAP relative SE (%)": fmt(*msd(ds, st, m, reg, "within", "all", "shap_rel_se")[:2], 100, 1),
                            "Max |Δp| vs Notebook 03": f"{rp.max():.1e}",
                            "Label agreement vs Notebook 03 (%)": f"{la.min()*100:.1f}" if len(la) else "–",
                            "Efficiency error": f"{ef.max():.1e}"})
    return pd.DataFrame(out), None
df, b = table7()
emit(df, b, "table7_agreement_stability", "Table 7. Agreement between models, stability across seeds, estimator precision, and reproduction of Notebook 03.",
     "Agreement = mean Spearman ρ between this model's global importance and each other model's, same flows and seed. Cross-seed stability = mean over "
     "flows and seed pairs of the Spearman ρ of |SHAP| (temporal split only, where every seed explains the same flows); global ρ compares the global "
     "importances (on the deduplicated split each seed explains different flows). Top-5 SHAP relative SE = Monte-Carlo standard error (over "
     f"the {SHAP_PAIRS} permutation pairs, each with its own background row) of a flow's 5 largest attributions relative to their size; median over flows. Max |Δp| = largest difference between the refitted model's attack probability and Notebook 03's "
     f"saved prediction on the explained flows; label agreement = smallest share over seeds of flows with the same predicted label (threshold 0.5). "
     f"Notebook 03 ran on {man03.get('gpu')}; this notebook's jobs ran on {', '.join(sorted(set(RCHK.gpu_jobs))) if len(RCHK) else GPU or 'CPU'} "
     "(the GPU of each job is in reproduction_check.csv); foundation models can differ slightly between GPU types "
     "(see reproduction_check.csv). Efficiency error = max |Σφ − (f(x) − f(background))|.")
""")
code(r"""
# Table 8: explanation budget and cost
def table8():
    out = []
    for part, g in jobs.groupby("part", sort=False):
        fin = []
        for p_ in g.out:
            if Path(p_).exists():
                j = json.load(open(p_)); fin.append((j.get("n_evals", 0), j.get("seconds_total", np.nan), j.get("model")))
        fin = pd.DataFrame(fin, columns=["evals", "sec", "model"])
        desc = {"A": f"{N_EXPLAIN} flows, {SHAP_PAIRS} pairs, deletion/insertion ({FAITH_BG} background rows, {FAITH_RANDOM_ORDERS} random orders)",
                "B": f"{1 + len(RAND_DOSES) + RAND_NULL} fits per job, {N_EXPLAIN_RAND} flows",
                "D": f"{N_EXPLAIN_ID} flows + full test sample (with and without identifiers)"}[part]
        out.append({"Part": part, "Design": desc, "Jobs done/planned": f"{len(fin)}/{len(g)}",
                    "Model evaluations (millions)": f"{fin.evals.sum()/1e6:.2f}" if len(fin) else "–",
                    "Foundation-model time (min)": f"{fin[fin.model.isin(TFMS)].sec.sum()/60:.1f}" if len(fin) else "–",
                    "Tree time (min)": f"{fin[fin.model.isin(TREES)].sec.sum()/60:.1f}" if len(fin) else "–"})
    return pd.DataFrame(out), None
df, b = table8()
emit(df, b, "table8_budget", "Table 8. Explanation budget and measured cost.",
     f"Background: {N_BACKGROUND} rows drawn uniformly from the training part. Times are wall-clock on this machine ({GPU or 'CPU'}), including refits; "
     "jobs finished in an earlier session keep their own times.", group_col=None)
""")
code(r"""
# Table 9: diagnostic of ROC-AUC under fully permuted labels
def table9():
    if not len(RB):
        return None, None
    pmax = max(RAND_DOSES); out = []
    for ds in DS_DONE:
        lf = next((v for v in (bvals(ds, m_, r_, "ref", 0, "labelfree_auc") for m_, r_ in SER4) if len(v)), pd.Series(dtype=float))
        for m, reg in SER4:
            a1 = bvals(ds, m, reg, "dose", pmax, "roc_auc")
            if not len(a1):
                continue
            rho = bvals(ds, m, reg, "dose", pmax, "spearman_labelfree")
            sd0, sd1 = bvals(ds, m, reg, "ref", 0, "sd_p_attack"), bvals(ds, m, reg, "dose", pmax, "sd_p_attack")
            out.append({"Dataset": short(ds), "Model": lab(m, reg),
                        f"ROC-AUC, p = {pmax:g}, per seed": ", ".join(f"{v*100:.1f}" for v in a1),
                        "SD of p(attack), original": f"{sd0.mean():.3f}" if len(sd0) else "–",
                        f"SD of p(attack), p = {pmax:g}": f"{sd1.mean():.3f}" if len(sd1) else "–",
                        "Label-free score ROC-AUC": f"{lf.mean()*100:.1f}" if len(lf) else "–",
                        f"ρ(output at p = {pmax:g}, label-free score)": f"{rho.mean():+.2f}" if len(rho) else "–"})
    return pd.DataFrame(out), None
df, b = table9()
emit(df, b, "table9_randomisation_diagnostic", f"Table 9. Diagnostic: why can the ROC-AUC differ from 50 when all labels are permuted?",
     f"With fully permuted labels a model's output carries no label information, so a ROC-AUC far from 50 must come from structure of the inputs. "
     f"Label-free score = mean distance of a flow to its {LABELFREE_K} nearest context rows (signed log1p, standardised with the context; no labels used); "
     "its ROC-AUC shows how well input structure alone separates attacks from benign flows. ρ = Spearman correlation between the randomised model's "
     "output and that score, mean over seeds: a large |ρ| means the output tracks distance from the context. SD of p(attack) = spread of the output "
     "(weighted), showing how far the output has collapsed towards a constant. Same rows as the ROC-AUC in Table 3. When the output is almost constant "
     "and its ROC-AUC changes direction between seeds, the ROC-AUC carries no information and is not interpreted; the collapse is the finding.")
""")
code(r"""
emit(ST.assign(pass_=ST["pass"].map({True: "yes", False: "no"})).drop(columns=["pass"]).rename(columns={"pass_": "Pass", "test": "Self-test", "value": "Value", "expected": "Expected"}),
     None, "table10_selftests", "Table 10. Method self-tests on synthetic problems with known answers.", None, landscape=True, group_col=None)
DOC_T.save(TAB / "nb05_all_tables.docx")
print("all tables ->", TAB / "nb05_all_tables.docx")
""")

# =====================================================================================
md(r"""
## 11. Word preview of every figure, and quality-control report

`nb05_figures_preview.docx` places each figure at its journal width on an A4 page. The QC table lists the automatic checks of every figure (text ≥ 7 pt at printed size, black opaque text, line and marker widths, overlapping tick labels, overlapping titles and legends, 600 dpi).
""")
code(r"""
CAPTIONS = {
    "fig1_faithfulness_gain": "Figure 1. Faithfulness gain of SHAP attributions over random feature orders on explained attack flows (deletion and insertion); mean ± SD over seeds.",
    "fig2_deletion_curves": "Figure 2. Deletion curves on the deduplicated split: predicted-class probability as features are replaced by background values, in SHAP order (solid) and random order (dotted).",
    "fig3_label_randomisation": "Figure 3. Context-label randomisation test: similarity of explanations (top) and ROC-AUC (bottom, bar = range over seeds) as a growing fraction of the training labels is permuted; null = resampled true-label contexts. At p = 1 the foundation models' output is almost constant and their ROC-AUC, which changes direction between seeds, is not interpreted.",
    "fig4_testbed_share": "Figure 4. Share of the total |SHAP| carried by testbed-specific NetFlow fields within and across networks; mean, bar = range over seeds; dashed = their share of the features.",
    "fig5_identifier_shortcut": "Figure 5. Identifier shortcut on the deduplicated split: share of |SHAP| on identifiers and change in Macro-F1 when they are allowed as features; mean, bar = range over seeds.",
    "fig6_agreement_stability": "Figure 6. (a) Agreement of global feature importances between models; (b) cross-seed stability of local explanations on the temporal split.",
}
DOC_F = L.new_docx("Notebook 05 figures, inserted at journal width" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""))
for rec in QC:
    png = FIG / f"{rec['figure']}.png"
    w = min(rec.get("width_in_at_600dpi", L.WIDTH_2COL), L.WIDTH_2COL)
    L.docx_add_figure(DOC_F, png, CAPTIONS.get(rec["figure"], rec["figure"]), w)
DOC_F.save(FIG / "nb05_figures_preview.docx")
qc = pd.DataFrame(QC)
qc.to_csv(OUT / "figure_qc.csv", index=False)
display(qc)
for rec in QC:
    if not rec["qc_pass"]:
        warn(f"figure {rec['figure']}", f"figure QC: {rec['issues']}", level="note")
missing_figs = sorted(set(CAPTIONS) - {r["figure"] for r in QC})
if missing_figs:
    warn("figures", f"not produced (no data): {missing_figs}", level="note" if SMOKE_TEST else "error")
print(f"{int(qc.qc_pass.sum()) if len(qc) else 0}/{len(qc)} figures pass QC | {len(TABS)} tables | preview ->", FIG / "nb05_figures_preview.docx")
""")

# =====================================================================================
md(r"""
## Run status

Writes the manifest (versions, configuration, library hashes, inputs) and lists every warning of this session. Ends with an error if any step failed or any job is still pending, so an incomplete run never looks complete.
""")
code(r"""
def pkg(p):
    try: return md_.version(p)
    except Exception: return None
jobs["done"] = [done_job(p) for p in jobs.out]
n_done, n_all = int(jobs.done.sum()), len(jobs)
pending_tfm = int((~jobs.done & jobs.tfm).sum())
manifest = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "platform": platform.platform(),
            "gpu": GPU, "lib_sha": LIB_SHA, "lib_version": X.LIB_VERSION, "packages": {p: pkg(p) for p in PINS}, "config": CFG,
            "nb03_manifest": {k: man03.get(k) for k in ["finished_utc", "lib_sha", "lib_version", "runs_ok", "gpu"]},
            "refit_settings": dict(CFG03, N_CTX=N_CTX, TREE_TRAIN_CAP=TREE_TRAIN_CAP, N_ROUNDS=N_ROUNDS, ES_ROUNDS=ES_ROUNDS),
            "jobs_done": n_done, "jobs_planned": n_all, "preflight": PREFLIGHT, "figures": [r["figure"] for r in QC], "tables": TABS,
            "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()}
L.atomic_json(manifest, OUT / "manifest.json")
errs = [w for w in WARNINGS if w["level"] == "error"]
for w in WARNINGS:
    print(f"  {w['level']:5s} [{w['where']}] {w['message'][:300]}")
print(f"\nMode: {'SMOKE TEST' if SMOKE_TEST else 'FULL RUN'} | {n_done} of {n_all} jobs done | {len(QC)} figures | {len(TABS)} tables | outputs in {OUT}")
if errs:
    raise RuntimeError(f"{len(errs)} step(s) failed (details in {OUT / 'run_warnings.json'}). Finished jobs are saved; "
                       f"Run all again to retry the failed ones, or send run_warnings.json.")
if n_done < n_all:
    msg = f"{n_all - n_done} jobs are not done yet"
    if pending_tfm and not CAN_TFM:
        msg += f" ({pending_tfm} foundation-model jobs need a GPU runtime: switch to a GPU and Run all)"
    raise RuntimeError(msg + ". Run all again to continue; finished jobs are kept.")
print("No step failed." + (" Smoke test passed: set SMOKE_TEST = False and Run all for the full run." if SMOKE_TEST else ""))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"machine_shape": "hm", "gpuType": "A100"},
                                   "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"nb05-{i:03d}"
    c["source"] = [l for l in c["source"].splitlines(keepends=True)]
OUTP.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUTP, len(cells), "cells")
