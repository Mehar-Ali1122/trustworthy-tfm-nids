"""Builds 03_model_comparison.ipynb. Usage: python _build_03.py <nb03_lib.py> <out.ipynb>"""
import json, sys
from pathlib import Path

LIB = Path(sys.argv[1]).read_text()
OUTP = Path(sys.argv[2])
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# =====================================================================================
md(r"""
# Notebook 03: Model comparison under leakage-controlled, temporal and cross-network evaluation

**Project:** Trustworthy tabular foundation models for network intrusion detection (target: *Computers & Security*).

This notebook trains and evaluates **XGBoost, LightGBM, TabPFN and TabICL** on the final split files written by Notebook 01. It saves every prediction (test and calibration samples) so that Notebook 04 (calibration and conformal prediction) and Notebook 05 (explanations) reuse exactly the same models' outputs. All figures and tables are built only from the result files this notebook writes.

**Evaluation settings**

| Setting | Role in the paper | Tasks |
|---|---|---|
| `dedup` | **main**: exact duplicates removed, near duplicates never straddle train and test | binary (benign vs attack), attack family |
| `temporal_forward` | **main**: train on earlier traffic, test on later traffic (drift and, except UNSW, unseen families) | binary |
| `random` | reference: the usual random split, shown only to measure duplicate inflation | binary |
| cross-network (NetFlow v3) | **stress test only**: train on one network, test on another (Notebook 01 found domain AUC ≈ 1.0) | binary |
| ablation `no_testbed` | NetFlow only: TTL, retransmission and ICMP fields removed (the features that separate the testbeds in Notebook 01) | binary, on `dedup`, `temporal_forward` and cross-network |

**Training regimes** (the comparison is fair in two different senses, and both are reported)

| Regime | XGBoost / LightGBM | TabPFN / TabICL |
|---|---|---|
| *full data* | tuned, trained on the training part (uniformly capped at `TREE_TRAIN_CAP` rows; rare classes kept whole) | not possible (context limit) |
| *matched N* | tuned and trained on **the same N context rows** the foundation models see | the N rows are the in-context training set |

**Protocol details**
- Identifiers (IPs, ports, timestamps, flow ids, DNS query id) are never features. Conflicting-label flows are dropped (Notebook 01, confirmed). Missing and infinite values (UNSW per-second byte rates, CIC Flow Bytes/s) are median-imputed with statistics from each model's own training rows only.
- Trees are tuned by random search (trial 0 = library defaults) with early stopping on a validation part carved out of the training part, keeping near-duplicate groups on one side. The calibration and test parts are never used for tuning.
- Every metric is computed on an **evaluation sample** of the test part: per attack family at most `EVAL_PER_CLASS` rows (Benign at most `EVAL_BENIGN`), with Horvitz–Thompson weights so the weighted metrics estimate the metrics on the full test part. All models see exactly the same evaluation rows (paired comparison).
- Per-class scores are reported only for classes with at least 30 rows in the full test part; smaller classes are pooled as "rare (pooled)" (decision D2 of the Notebook 01 review).
- Budget ("fast" protocol, 2026-11-28): 5 seeds for the main settings, 3 seeds for the random-split reference and the testbed ablation; evaluation and calibration samples of at most 1,000 rows per family and 5,000 benign rows; calibration predictions only for the main settings; trees capped at 500k training rows with 6 tuning trials. Both foundation models build their context key-value cache once and predict in large batches, which gives the same predictions faster.
- Seeds: for `random` and `dedup`, seed *s* selects Notebook 01's split *s* and the model seed; for `temporal_forward` (one deterministic split) the seed changes only context sampling and model randomness, so its spread is model variance only.
- Decision threshold 0.5 (argmax). Threshold tuning, recalibration and conformal prediction belong to Notebook 04.

**Markers.** `GUESS:` a default I chose without a source. `DECISION:` a protocol choice that is yours.

**How to run (Colab, A100, High-RAM)**
1. Run Notebook 01 first (done: its full-run split files are final).
2. Add the Colab secrets `TABPFN_TOKEN` and `HF_TOKEN` (see section 0) unless you set `TABPFN_VERSION = "v2"`.
3. **Smoke test:** set `SMOKE_TEST = True` and choose *Run all*. It runs every step on tiny samples of the real split files in about 20–40 minutes and ends with "No step failed". (Done on Colab on 2026-11-28; this copy is set to `SMOKE_TEST = False`.)
4. **Full run:** `SMOKE_TEST = False` and *Run all*. Every figure and table is also shown in its cell (figures downscaled for the screen; the 600 dpi files are on Drive). The full run is long (the projection printed in section 6 is computed from your own timings). If Colab disconnects, just *Run all* again: finished runs are skipped.
""")

# =====================================================================================
md(r"""
## 0. Environment (pinned versions)

Same pins as Notebook 01 for the shared packages, plus the model packages pinned in the Notebook 02 pilot. PyTorch is **not** pinned, so Colab keeps its CUDA build; its version is recorded in the manifest. These pins were installed together and tested on Python 3.13 on 28 Nov 2026.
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

TabPFN 2.5 and later download only after you log in at ux.priorlabs.ai and accept the licence (non-commercial; academic use is fine). Add two **Colab secrets** (key icon in the left bar) and allow this notebook to use them:
- `TABPFN_TOKEN`: the API key shown at ux.priorlabs.ai after accepting the licence.
- `HF_TOKEN`: a Hugging Face read token. You may also need to accept the licence on the Hugging Face model page of the version you use (for TabPFN-3.5: `Prior-Labs/tabpfn_3_5`).

TabICL and TabPFN v2 need neither. The preflight cell (section 4) fits every model once on a tiny problem and stops with a clear message if a download fails, before any long computation.
""")
code(r"""
import os
os.environ["TABPFN_NO_BROWSER"] = "1"          # fail with a message instead of waiting for a browser login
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

SMOKE_TEST = False    # False: FULL run (outputs in nb03/). The smoke test passed on Colab on 2026-11-28.
                      # True: every step on tiny samples of the REAL split files (outputs in nb03_smoke/).
FORCE = False         # True: recompute runs whose results already exist (normally keep False)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/IDS_FM_trust")
else:
    ROOT = Path(os.environ.get("IDS_ROOT", "./IDS_FM_trust"))
NB01 = ROOT / "nb01"     # final split files of Notebook 01's FULL run (the smoke test also reads these)
CACHE = ROOT / "cache"   # Notebook 01's parquet copies of the datasets
CODE = ROOT / "code"     # ids_common.py (Notebook 01) and nb03_lib.py (this notebook)
OUT = ROOT / ("nb03_smoke" if SMOKE_TEST else "nb03_fast")   # "fast" protocol (2026-11-28); the older partial nb03/ is left untouched
RUNS, FIG, TAB = OUT / "runs", OUT / "figures", OUT / "tables"
for p in (OUT, RUNS, FIG, TAB, CODE):
    p.mkdir(parents=True, exist_ok=True)

DATASETS = ["cic2017_original", "cic2017_corrected", "nf_unsw", "nf_ton", "nf_cse2018"]
NETFLOW = ["nf_unsw", "nf_ton", "nf_cse2018"]
SETTINGS = ["dedup", "temporal_forward", "random"]        # run order = priority (main settings first)
TASKS = {"dedup": ["binary", "family"], "temporal_forward": ["binary"], "random": ["binary"]}   # random = reference only
SEEDS = [0, 1, 2, 3, 4]               # main settings (dedup, temporal_forward) with all features
SEEDS_SECONDARY = [0, 1, 2]           # DECISION (budget): random-split reference and the testbed ablation use 3 seeds
CAL_SETTINGS = ["dedup", "temporal_forward"]   # calibration-set predictions (for Notebook 04) only for the main settings, all features
MODELS = ["xgboost", "lightgbm", "tabpfn", "tabicl"]
TREES, TFMS = ["xgboost", "lightgbm"], ["tabpfn", "tabicl"]

# Foundation models. DECISION: TabPFN version. "v3.5" = current package default (gated weights);
# "v2" = older Apache-2.0 weights, no token needed. Recorded with every result.
TABPFN_VERSION = "v3.5"
TABICL_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
TFM_N_ESTIMATORS = 8                  # ensemble members for both foundation models (fixed, not "auto")
TABPFN_FIT_MODE = "fit_with_cache"    # context key-value cache built once at fit; predictions identical, ~3x faster
TFM_KV_CACHE = True                   # same for TabICL (kv_cache=True); automatic fallback without cache on out-of-memory
TFM_PREDICT_CHUNK = 50_000            # test rows per predict call; halves automatically on out-of-memory
CONTEXT_SIZES = [10_000]              # DECISION: matched context size(s) N. GUESS: 10k is inside every model's
                                      # documented range; add 50_000 after checking the runtime projection.
MIN_PER_CLASS_IN_CONTEXT = 10         # every family present in the context with at least this many rows
TFM_SKIP_AFTER_SECONDS = 3600         # a TFM run slower than this skips larger N for that model and dataset

# Trees
TREE_TRAIN_CAP = 500_000              # GUESS (budget): full-data regime trains on at most this many rows (50x the TFM context; small classes whole)
TUNE_TRIALS = 6                       # random-search trials incl. library defaults, full-data regime (once per dataset/setting/task/features, seed SEEDS[0])
TUNE_TRIALS_MATCHED = 6               # random-search trials inside each matched context (same budget as full data)
TUNE_CAP, TUNE_VAL_CAP = 100_000, 50_000    # rows used while tuning (full-data regime)
VAL_FRAC_FULL, VAL_FRAC_MATCHED = 0.10, 0.20
N_ROUNDS, ES_ROUNDS = 2000, 50        # maximum boosting rounds, early-stopping patience

# Evaluation samples (Horvitz-Thompson weighted; identical rows for every model, task and feature set of a seed)
EVAL_PER_CLASS, EVAL_BENIGN = 1_000, 5_000    # DECISION (budget): recall SE <= 1.6 pp per family, FPR SE ~0.05 pp at 0.1 %
CAL_PER_CLASS, CAL_BENIGN = 1_000, 5_000
MIN_TEST_ROWS_PER_CLASS = 30          # per-class scores only above this; smaller classes pooled as "rare (pooled)"

# Ablation and cross-network stress test
RUN_ABLATION = True
ABLATION_SETTINGS = ["dedup", "temporal_forward"]
TESTBED_FEATURES = ["MIN_TTL", "MAX_TTL", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
                    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "ICMP_TYPE", "ICMP_IPV4_TYPE"]
RUN_CROSS = True                      # NetFlow models trained on dedup (binary) are also tested on the other networks

PRIMARY_METRIC = "macro_f1"           # used in the figures; every table reports all metrics
N_JOBS = -1

if SMOKE_TEST:
    SEEDS = [0, 1]                    # two seeds exercise the mean ± SD and paired-difference code
    SEEDS_SECONDARY = [0, 1]
    CONTEXT_SIZES = [1_000]
    TREE_TRAIN_CAP = 5_000
    TUNE_TRIALS, TUNE_TRIALS_MATCHED = 2, 2
    TFM_PREDICT_CHUNK = 500           # exercises the chunked predict path
    TUNE_CAP, TUNE_VAL_CAP = 3_000, 1_000
    N_ROUNDS, ES_ROUNDS = 150, 20
    EVAL_PER_CLASS, EVAL_BENIGN = 100, 400
    CAL_PER_CLASS, CAL_BENIGN = 50, 200
    TFM_N_ESTIMATORS = 2

CFG = {k: v for k, v in dict(
    SMOKE_TEST=SMOKE_TEST, DATASETS=DATASETS, SETTINGS=SETTINGS, TASKS=TASKS, SEEDS=SEEDS, SEEDS_SECONDARY=SEEDS_SECONDARY,
    CAL_SETTINGS=CAL_SETTINGS, TFM_KV_CACHE=TFM_KV_CACHE, TFM_PREDICT_CHUNK=TFM_PREDICT_CHUNK, MODELS=MODELS,
    TABPFN_VERSION=TABPFN_VERSION, TABICL_CHECKPOINT=TABICL_CHECKPOINT, TFM_N_ESTIMATORS=TFM_N_ESTIMATORS,
    TABPFN_FIT_MODE=TABPFN_FIT_MODE, CONTEXT_SIZES=CONTEXT_SIZES, MIN_PER_CLASS_IN_CONTEXT=MIN_PER_CLASS_IN_CONTEXT,
    TREE_TRAIN_CAP=TREE_TRAIN_CAP, TUNE_TRIALS=TUNE_TRIALS, TUNE_TRIALS_MATCHED=TUNE_TRIALS_MATCHED, TUNE_CAP=TUNE_CAP,
    TUNE_VAL_CAP=TUNE_VAL_CAP, VAL_FRAC_FULL=VAL_FRAC_FULL, VAL_FRAC_MATCHED=VAL_FRAC_MATCHED, N_ROUNDS=N_ROUNDS,
    ES_ROUNDS=ES_ROUNDS, EVAL_PER_CLASS=EVAL_PER_CLASS, EVAL_BENIGN=EVAL_BENIGN, CAL_PER_CLASS=CAL_PER_CLASS,
    CAL_BENIGN=CAL_BENIGN, MIN_TEST_ROWS_PER_CLASS=MIN_TEST_ROWS_PER_CLASS, RUN_ABLATION=RUN_ABLATION,
    ABLATION_SETTINGS=ABLATION_SETTINGS, TESTBED_FEATURES=TESTBED_FEATURES, RUN_CROSS=RUN_CROSS).items()}
print("ROOT =", ROOT, "| SMOKE_TEST =", SMOKE_TEST, "| OUT =", OUT.name)
""")

# =====================================================================================
md(r"""
## 2. Shared library

The next cell writes `nb03_lib.py` to Drive (sampling, models, weighted metrics, figure style and QC, table export) so that Notebooks 04 and 05 import exactly the same code. Edit it here, not in the copy.
""")
code("%%writefile {CODE}/nb03_lib.py\n" + LIB)
code(r"""
import importlib, hashlib, traceback, gc, warnings
sys.path.insert(0, str(CODE))
import ids_common as ic
import nb03_lib as L
importlib.reload(ic); importlib.reload(L)
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in ["ids_common.py", "nb03_lib.py"]}
print("library hashes:", LIB_SHA)

def done(p):
    return Path(p).exists() and not FORCE

WARNINGS = []
def warn(where, msg, level="error", exc=None):
    # level 'error': a run failed (the notebook continues; the last cell then raises). 'note': for information.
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
""")

# =====================================================================================
md(r"""
## 3. Inputs from Notebook 01

Reads the manifest and feature sets of Notebook 01's full run and checks that every required file exists. A dataset whose cache or split files are missing is skipped with a warning; nothing is recomputed here.
""")
code(r"""
man01 = json.load(open(NB01 / "manifest.json"))
NEAR_SIGFIG = int(man01["config"]["NEAR_DUP_SIGFIG"])
print("Notebook 01 config:", {k: man01["config"][k] for k in ["SEEDS", "FRACS", "NEAR_DUP_SIGFIG", "CONFLICT_POLICY"]})
missing_seeds = [s for s in SEEDS if s not in man01["config"]["SEEDS"]]
assert not missing_seeds, f"Notebook 01 has no split files for seeds {missing_seeds}"

SPECS, AVAIL = {}, []
for ds in DATASETS:
    sj, pq = CACHE / f"{ds}.spec.json", CACHE / f"{ds}.parquet"
    need = [sj, pq] + [NB01 / "splits" / ds / st / (f"seed{s}.parquet" if st != "temporal_forward" else "seed_all.parquet")
                       for st in SETTINGS for s in SEEDS]
    miss = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if miss:
        warn(ds, f"skipped: {len(miss)} input file(s) missing, e.g. {miss[:3]}", level="error")
        continue
    SPECS[ds] = ic.DatasetSpec(**json.load(open(sj)))
    assert not any(c.startswith("id_") for c in SPECS[ds].features_noid), f"{ds}: identifier in the no_id feature set"
    AVAIL.append(ds)
print("datasets available:", AVAIL)

def feature_cols(ds, featset):
    f = list(SPECS[ds].features_noid)
    if featset == "no_testbed":
        f = [c for c in f if c not in TESTBED_FEATURES]
    return f

for ds in [d for d in AVAIL if d in NETFLOW]:
    found = [c for c in TESTBED_FEATURES if c in SPECS[ds].features_noid]
    print(f"{ds}: ablation removes {len(found)} of {len(TESTBED_FEATURES)} listed features: {found}")
    if len(found) < len(TESTBED_FEATURES):
        warn(ds, f"testbed features not found: {sorted(set(TESTBED_FEATURES) - set(found))}", level="note")
""")

# =====================================================================================
md(r"""
## 4. Preflight: every model once on a tiny problem

Fits each model on 300 synthetic rows (binary and 12 classes) and predicts. This catches missing credentials, failed weight downloads, GPU problems and the many-class path **before** the long run. It stops the notebook with an explanation if anything fails.
""")
code(r"""
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("GPU:", GPU, "| torch", torch.__version__)
if not GPU:
    warn("preflight", "no GPU: TabPFN/TabICL will be very slow. In Colab choose Runtime > Change runtime type > A100.",
         level="error" if IN_COLAB else "note")
from sklearn.datasets import make_classification
PREFLIGHT = {}
for K in (2, 12):
    Xp, yp = make_classification(400, 20, n_informative=10, n_classes=K, n_clusters_per_class=1, random_state=0)
    for mname in MODELS:
        t0 = time.time()
        try:
            if mname in TREES:
                m, _ = L.fit_tree(mname, L.TREE_DEFAULTS[mname], Xp[:300], yp[:300], K, 0, 20,
                                  device="cuda" if GPU else "cpu")
                info = {}
            else:
                m, info = L.fit_tfm(mname, Xp[:300].astype("float32"), yp[:300], 0, CFG, log=print)
            P = L.predict_proba_safe(m, Xp[300:].astype("float32"), K)
            assert P.shape == (100, K) and np.allclose(P.sum(1), 1, atol=1e-3), f"bad probabilities {P.shape}"
            PREFLIGHT[f"{mname}|K={K}"] = {"status": "ok", "seconds": round(time.time() - t0, 1), **info}
        except Exception as e:
            PREFLIGHT[f"{mname}|K={K}"] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:600]}"}
        L.free_gpu()
for k, v in PREFLIGHT.items():
    print(f"  {k:16s} {v}")
L.atomic_json(PREFLIGHT, OUT / "preflight.json")
bad = {k: v for k, v in PREFLIGHT.items() if v["status"] != "ok"}
if bad:
    msg = "\n".join(f"{k}: {v['error']}" for k, v in bad.items())
    hint = ""
    if any(k.startswith("tabpfn") for k in bad):
        hint = ("\nTabPFN: check the TABPFN_TOKEN / HF_TOKEN secrets and that you accepted the licence (section 0), "
                "or set TABPFN_VERSION = 'v2' (no token) in section 1.")
    raise RuntimeError("PREFLIGHT FAILED, nothing long has run yet:\n" + msg + hint)
print("Preflight passed.")
""")

# =====================================================================================
md(r"""
## 5. Run plan

One *unit* = (dataset, setting, feature set, task, seed). Each unit trains up to `2 + 4 × len(CONTEXT_SIZES)` model runs. Each run writes one JSON (metrics, timings, settings) and one parquet file (weighted evaluation-sample predictions), so a re-run skips everything already finished.
""")
code(r"""
def featsets(ds, setting, task):
    fs = ["no_id"]
    if RUN_ABLATION and ds in NETFLOW and setting in ABLATION_SETTINGS and task == "binary":
        fs.append("no_testbed")
    return fs

def model_runs():
    return [(m, "full") for m in TREES] + [(m, f"N{n}") for n in CONTEXT_SIZES for m in MODELS]

def seeds_for(setting, fs):
    # main settings with all features: SEEDS; random-split reference and testbed ablation: SEEDS_SECONDARY
    return SEEDS if (fs == "no_id" and setting in ("dedup", "temporal_forward")) else [s for s in SEEDS_SECONDARY if s in SEEDS]

def unit_dir(ds, setting, fs, task, seed):
    return RUNS / ds / setting / fs / task / f"seed{seed}"

PLAN = []
for phase, fs_wanted in enumerate(["no_id", "no_testbed"]):
    for setting in SETTINGS:
        for ds in AVAIL:
            for task in TASKS[setting]:
                if fs_wanted not in featsets(ds, setting, task):
                    continue
                for seed in seeds_for(setting, fs_wanted):
                    for (m, reg) in model_runs():
                        PLAN.append(dict(phase=phase, dataset=ds, setting=setting, featset=fs_wanted, task=task, seed=seed,
                                         model=m, regime=reg, path=str(unit_dir(ds, setting, fs_wanted, task, seed) / f"{m}_{reg}.json")))
plan = pd.DataFrame(PLAN)
plan["done"] = [Path(p).exists() and not FORCE for p in plan.path]
print(f"{len(plan)} model runs planned, {int(plan.done.sum())} already done")
display(plan.groupby(["featset", "setting", "dataset"]).done.agg(["sum", "count"]).rename(columns={"sum": "done", "count": "planned"}))
""")

# =====================================================================================
md(r"""
## 6. Cross-network evaluation samples (NetFlow v3)

For every NetFlow target the evaluation sample is drawn once from all of its deduplicated rows (`cross_target` split of Notebook 01), stratified by attack family with the same weights as above. Models trained on another network's `dedup` training part (binary task, all seeds) are evaluated on it. The diagonal of the cross-network matrix is the target's own `dedup` test result.
""")
code(r"""
CROSS_EVAL = {}
def prepare_cross():
    for tgt in [d for d in AVAIL if d in NETFLOW]:
        p = OUT / "cross_eval" / f"{tgt}.parquet"
        if not done(p):
            sp = ic.load_split(NB01 / "splits" / tgt / "cross_target" / "seed_all.parquet")
            cols = SPECS[tgt].features_noid
            d = pd.read_parquet(CACHE / f"{tgt}.parquet", columns=cols + ["__y_bin", "__y_family"])
            rows = sp["row"].to_numpy()
            fam = d["__y_family"].astype(str).to_numpy()
            r, w = L.stratified_eval_sample(rows, fam[rows], EVAL_PER_CLASS, rng_for("cross", tgt), EVAL_BENIGN, "Benign")
            e = d.iloc[r].reset_index(drop=True)
            e.insert(0, "__w", w); e.insert(0, "__rowid", r)
            e["__y_family"] = e["__y_family"].astype(str)
            L.atomic_parquet(e, p)
            del d; gc.collect()
        CROSS_EVAL[tgt] = pd.read_parquet(p)
        print(f"  {tgt}: cross-network evaluation sample {len(CROSS_EVAL[tgt]):,} rows")
if RUN_CROSS and len([d for d in AVAIL if d in NETFLOW]) >= 2:
    try:
        prepare_cross()
    except Exception as e:
        warn("cross_eval", e, exc=e)
""")

# =====================================================================================
md(r"""
## 7. Training and evaluation

The loop below processes the plan in priority order (main settings first, ablation last), loads each dataset once per block, and records failures without stopping, except a leakage check failure, which stops everything.

Safety checks on every unit (they raise `LeakageError`): evaluation rows come only from the test part, contexts and tree training rows only from the training part, train and test rows are disjoint, and no identifier is a feature.
""")
code(r"""
DATA = {"key": None}
def get_data(ds):
    if DATA["key"] == ds:
        return DATA
    DATA.clear(); gc.collect()
    t0 = time.time()
    cols = SPECS[ds].features_noid
    df = pd.read_parquet(CACHE / f"{ds}.parquet", columns=cols + ["__y_bin", "__y_family"])
    fam = df["__y_family"].astype(str).to_numpy()
    benign = pd.Series(fam[df["__y_bin"].to_numpy() == 0]).value_counts().index[0]
    hp = CACHE / f"{ds}.hashes.parquet"
    groups = None
    try:
        groups = pd.read_parquet(hp, columns=[f"near{NEAR_SIGFIG}_noid"]).iloc[:, 0].to_numpy()
    except Exception as e:
        warn(ds, f"near-duplicate groups unavailable ({e}); inner validation splits are plain random", level="note")
    DATA.update(key=ds, df=df, fam=fam, ybin=df["__y_bin"].to_numpy().astype(int), benign=benign, groups=groups,
                fams=sorted(pd.unique(fam)))
    print(f"  loaded {ds}: {len(df):,} rows, {len(cols)} features, benign label '{benign}' in {time.time()-t0:.0f} s | {mem()}")
    return DATA

class Unit:
    # Everything one (dataset, setting, feature set, task, seed) needs: rows, labels, samples, contexts.
    def __init__(self, ds, setting, fs, task, seed):
        self.ds, self.setting, self.fs, self.task, self.seed = ds, setting, fs, task, seed
        D = get_data(ds)
        self.D = D
        f = NB01 / "splits" / ds / setting / ("seed_all.parquet" if setting == "temporal_forward" else f"seed{seed}.parquet")
        sp = ic.load_split(f)
        pos, part = sp["row"].to_numpy(), sp["part"].to_numpy()
        self.tr, self.ca, self.te = pos[part == ic.TRAIN], pos[part == ic.CAL], pos[part == ic.TEST]
        if len(np.intersect1d(self.tr, self.te)) or len(np.intersect1d(self.tr, self.ca)):
            raise ic.LeakageError(f"{ds}/{setting}/seed{seed}: train rows overlap test or calibration rows")
        self.feats = feature_cols(ds, fs)
        if any(c.startswith("id_") for c in self.feats):
            raise ic.LeakageError("identifier in features")
        if task == "binary":
            self.classes = np.array([0, 1]); self.y = D["ybin"]
        else:
            self.classes = np.array(D["fams"]); self.y = np.searchsorted(self.classes, D["fam"])
        # identical evaluation rows for every task, feature set and model of this dataset/setting/seed
        key = (ds, setting, seed if setting != "temporal_forward" else "all")
        self.ev_rows, self.ev_w = L.stratified_eval_sample(self.te, D["fam"][self.te], EVAL_PER_CLASS,
                                                           rng_for("eval", *key), EVAL_BENIGN, D["benign"])
        self.cal_rows, self.cal_w = L.stratified_eval_sample(self.ca, D["fam"][self.ca], CAL_PER_CLASS,
                                                             rng_for("cal", *key), CAL_BENIGN, D["benign"])
        if not np.isin(self.ev_rows, self.te).all():
            raise ic.LeakageError("evaluation rows outside the test part")
        self.n_test_by_fam = pd.Series(D["fam"][self.te]).value_counts().to_dict()
        self._ctx = {}

    def context(self, n):
        if n not in self._ctx:
            c = L.stratified_context(self.tr, self.D["fam"][self.tr], n, rng_for("ctx", self.ds, self.setting, self.seed, n),
                                     MIN_PER_CLASS_IN_CONTEXT)
            if not np.isin(c, self.tr).all():
                raise ic.LeakageError("context rows outside the training part")
            self._ctx[n] = c
        return self._ctx[n]

    def tree_rows(self):
        r, capped = L.capped_train_rows(self.tr, self.D["fam"][self.tr], TREE_TRAIN_CAP,
                                        rng_for("cap", self.ds, self.setting, self.seed))
        return r, capped

    def X(self, rows):
        return ic.take(self.D["df"], self.feats, rows, dtype="float64")

    def eval_sets(self):
        out = {"test": (self.ev_rows, self.ev_w)}
        if self.fs == "no_id" and self.setting in CAL_SETTINGS:   # calibration predictions only where Notebook 04 uses them
            out["cal"] = (self.cal_rows, self.cal_w)
        return out

def local_labels(y_global_train):
    # contiguous labels for the classes present in training; returns (y_local, global ids of local classes)
    cls, yl = np.unique(y_global_train, return_inverse=True)
    return yl, cls

def to_global(P_local, cls_global, n_global):
    P = np.zeros((len(P_local), n_global))
    P[:, cls_global] = P_local[:, :len(cls_global)]
    s = P.sum(1, keepdims=True)
    return P / np.where(s > 0, s, 1)

def score(U, task, y, P, w, fam_rows, n_test_by_fam):
    if task == "binary":
        met = L.binary_metrics(y, P[:, 1], w)
        correct = ((P[:, 1] >= 0.5).astype(int) == y).astype(float)
    else:
        met = L.multiclass_metrics(y, P, w)
        correct = (P.argmax(1) == y).astype(float)
    pc = L.per_group_recall(fam_rows, correct, w, n_test_by_fam, MIN_TEST_ROWS_PER_CLASS)
    return met, {g: {"recall": r, "n_test": n} for g, (r, n) in pc.items()}
""")
code(r"""
TUNE_DIR = OUT / "tuning"

def tuned_params(U, model):
    # Full-data regime: tune once per (dataset, setting, features, task) on seed SEEDS[0]'s split; reuse for all seeds.
    p = TUNE_DIR / U.ds / U.setting / U.fs / U.task / f"{model}.json"
    if done(p):
        return json.load(open(p))
    U0 = U if U.seed == SEEDS[0] else Unit(U.ds, U.setting, U.fs, U.task, SEEDS[0])
    rows, _ = U0.tree_rows()
    g = U0.D["groups"][rows] if U0.D["groups"] is not None else None
    itr, iva = L.group_inner_split(len(rows), g, U0.D["fam"][rows], VAL_FRAC_FULL, rng_for("inner", U0.ds, U0.setting, U0.seed))
    rng = rng_for("tune", U0.ds, U0.setting, U0.fs, U0.task)
    itr = np.sort(rng.choice(itr, min(TUNE_CAP, len(itr)), replace=False)) if len(itr) > TUNE_CAP else itr
    iva = np.sort(rng.choice(iva, min(TUNE_VAL_CAP, len(iva)), replace=False)) if len(iva) > TUNE_VAL_CAP else iva
    pre = ic.TrainOnlyPreprocessor(log1p=False, scale=False, clip_quantiles=None, dtype="float32").fit(U0.X(rows[itr]))
    ytr, cls = local_labels(U0.y[rows[itr]])
    yva = np.searchsorted(cls, U0.y[rows[iva]]); yva[~np.isin(U0.y[rows[iva]], cls)] = len(cls)
    res = L.tune_tree(model, pre.transform(U0.X(rows[itr])), ytr, pre.transform(U0.X(rows[iva])), yva, len(cls),
                      TUNE_TRIALS, SEEDS[0], N_ROUNDS, ES_ROUNDS, N_JOBS, DEVICE_TREES, log=print)
    res.update(n_tune_train=len(itr), n_tune_val=len(iva), tuned_on_seed=SEEDS[0])
    L.atomic_json(res, p)
    return res

DEVICE_TREES = "cuda" if GPU else "cpu"
SKIP_LARGER = {}   # (dataset, model) -> N above which TFM runs are skipped (time budget / out of memory)

def run_model(U, model, regime):
    d = unit_dir(U.ds, U.setting, U.fs, U.task, U.seed)
    out_json, out_pred = d / f"{model}_{regime}.json", d / f"{model}_{regime}.preds.parquet"
    if done(out_json):
        return "done"
    rec = dict(dataset=U.ds, setting=U.setting, featset=U.fs, task=U.task, seed=U.seed, model=model, regime=regime,
               n_features=len(U.feats), lib=LIB_SHA, smoke=SMOKE_TEST, gpu=GPU, tabpfn_version=TABPFN_VERSION if model == "tabpfn" else None)
    n_ctx = int(regime[1:]) if regime.startswith("N") else None
    if model in TFMS and n_ctx and n_ctx > SKIP_LARGER.get((U.ds, model), float("inf")):
        rec.update(status="skipped", reason=f"a smaller context exceeded the time or memory budget")
        L.atomic_json(rec, out_json); return "skipped"
    t_all = time.perf_counter()
    if regime == "full":
        rows, capped = U.tree_rows()
        tp = tuned_params(U, model)
        g = U.D["groups"][rows] if U.D["groups"] is not None else None
        itr, iva = L.group_inner_split(len(rows), g, U.D["fam"][rows], VAL_FRAC_FULL, rng_for("inner", U.ds, U.setting, U.seed))
        pre = ic.TrainOnlyPreprocessor(log1p=False, scale=False, clip_quantiles=None, dtype="float32").fit(U.X(rows[itr]))
        ytr, cls = local_labels(U.y[rows[itr]])
        yva = np.searchsorted(cls, U.y[rows[iva]]); yva[~np.isin(U.y[rows[iva]], cls)] = len(cls)
        Xtr, Xva = pre.transform(U.X(rows[itr])), pre.transform(U.X(rows[iva]))
        L.cuda_sync(); t0 = time.perf_counter()
        m, best_it = L.fit_tree(model, tp["params"], Xtr, ytr, len(cls), U.seed, N_ROUNDS, ES_ROUNDS, Xva, yva, N_JOBS, DEVICE_TREES)
        L.cuda_sync(); fit_s = time.perf_counter() - t0
        rec.update(n_train=int(len(itr)), n_inner_val=int(len(iva)), train_capped=bool(capped), params=tp["params"],
                   best_iteration=int(best_it))
        del Xtr, Xva
    else:
        ctx = U.context(n_ctx)
        rec["n_train"] = int(len(ctx))
        pre = ic.TrainOnlyPreprocessor(log1p=False, scale=False, clip_quantiles=None, dtype="float32").fit(U.X(ctx))
        Xc = pre.transform(U.X(ctx))
        yc, cls = local_labels(U.y[ctx])
        if model in TREES:
            g = U.D["groups"][ctx] if U.D["groups"] is not None else None
            itr, iva = L.group_inner_split(len(ctx), g, U.D["fam"][ctx], VAL_FRAC_MATCHED, rng_for("innerN", U.ds, U.setting, U.seed, n_ctx))
            # inner labels must be contiguous over the classes present in the inner training part
            cls_i, ytr_l = np.unique(yc[itr], return_inverse=True)
            yva_l = np.searchsorted(cls_i, yc[iva]); yva_l[~np.isin(yc[iva], cls_i)] = len(cls_i)
            tp = L.tune_tree(model, Xc[itr], ytr_l, Xc[iva], yva_l, len(cls_i), TUNE_TRIALS_MATCHED, U.seed,
                             N_ROUNDS, ES_ROUNDS, N_JOBS, DEVICE_TREES)
            L.cuda_sync(); t0 = time.perf_counter()
            m, _ = L.fit_tree(model, tp["params"], Xc, yc, len(cls), U.seed, max(1, tp["best_iteration"]), None,
                              n_jobs=N_JOBS, device=DEVICE_TREES)   # refit on all N rows with the early-stopped length
            L.cuda_sync(); fit_s = time.perf_counter() - t0
            rec.update(params=tp["params"], best_iteration=int(tp["best_iteration"]), tune_val_logloss=tp["val_logloss"])
        else:
            L.cuda_sync(); t0 = time.perf_counter()
            m, info = L.fit_tfm(model, Xc, yc, U.seed, CFG, log=print)
            L.cuda_sync(); fit_s = time.perf_counter() - t0
            rec.update(info)
        del Xc
    rec["fit_seconds"] = fit_s
    rec["classes_in_training"] = [str(U.classes[c]) for c in cls]
    # ---- predict every evaluation set
    preds, metrics, per_class, times = [], {}, {}, {}
    sets = U.eval_sets()
    for name, (rows_e, w_e) in sets.items():
        Xe = pre.transform(U.X(rows_e))
        L.cuda_sync(); t0 = time.perf_counter()
        Pl = L.predict_proba_safe(m, Xe, len(cls), chunk=TFM_PREDICT_CHUNK if model in TFMS else None)
        L.cuda_sync(); times[name] = time.perf_counter() - t0
        P = to_global(Pl, cls, len(U.classes))
        y_e, fam_e = U.y[rows_e], U.D["fam"][rows_e]
        nfam = U.n_test_by_fam if name == "test" else pd.Series(U.D["fam"][U.ca]).value_counts().to_dict()
        metrics[name], per_class[name] = score(U, U.task, y_e, P, w_e, fam_e, nfam)
        preds.append(pd.DataFrame({"evalset": name, "row": rows_e, "w": w_e, "y": y_e, "family": fam_e,
                                   **{f"p_{c}": P[:, j].astype("float32") for j, c in enumerate(U.classes)}}))
    # cross-network targets (binary, dedup, NetFlow source)
    if RUN_CROSS and U.task == "binary" and U.setting == "dedup" and U.ds in NETFLOW:
        for tgt, E in CROSS_EVAL.items():
            if tgt == U.ds or not set(U.feats) <= set(E.columns):
                continue
            Xe = pre.transform(E[U.feats].to_numpy(dtype="float64", na_value=np.nan))
            t0 = time.perf_counter()
            Pl = L.predict_proba_safe(m, Xe, len(cls), chunk=TFM_PREDICT_CHUNK if model in TFMS else None)
            times[f"cross:{tgt}"] = time.perf_counter() - t0
            P = to_global(Pl, cls, 2)
            y_e, w_e, fam_e = E["__y_bin"].to_numpy().astype(int), E["__w"].to_numpy(), E["__y_family"].to_numpy()
            nfam = (E.groupby("__y_family")["__w"].sum().round().astype(int)).to_dict()
            metrics[f"cross:{tgt}"], per_class[f"cross:{tgt}"] = score(U, "binary", y_e, P, w_e, fam_e, nfam)
            preds.append(pd.DataFrame({"evalset": f"cross:{tgt}", "row": E["__rowid"].to_numpy(), "w": w_e, "y": y_e,
                                       "family": fam_e, "p_0": P[:, 0].astype("float32"), "p_1": P[:, 1].astype("float32")}))
    rec.update(status="ok", metrics=metrics, per_class=per_class, predict_seconds=times,
               n_eval={k: int(len(v[0])) for k, v in sets.items()}, total_seconds=time.perf_counter() - t_all,
               finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L.atomic_parquet(pd.concat(preds, ignore_index=True), out_pred)
    L.atomic_json(rec, out_json)     # written last: a run counts as done only when both files exist
    del m
    L.free_gpu()
    if model in TFMS and rec["total_seconds"] > TFM_SKIP_AFTER_SECONDS:
        SKIP_LARGER[(U.ds, model)] = min(SKIP_LARGER.get((U.ds, model), float("inf")), n_ctx)
    return rec
""")
code(r"""
# Run the plan. Safe to re-run: finished runs are skipped. Failures are recorded and the loop continues.
T_START = time.time(); N_NEW = 0; RUN_TIMES = []
todo = plan[~plan.done]
units = todo.groupby(["phase", "setting", "dataset", "featset", "task", "seed"], sort=False)
print(f"{len(todo)} model runs to do in {units.ngroups} units")
for (phase, setting, ds, fs, task, seed), g in units:
    try:
        U = Unit(ds, setting, fs, task, int(seed))
    except ic.LeakageError:
        raise
    except Exception as e:
        warn(f"{ds}/{setting}/{fs}/{task}/seed{seed}", e, exc=e); continue
    print(f"[{time.strftime('%H:%M:%S')}] {ds} | {setting} | {fs} | {task} | seed {seed} | train {len(U.tr):,} "
          f"| eval {len(U.ev_rows):,} | {mem()}")
    for _, r in g.iterrows():
        where = f"{ds}/{setting}/{fs}/{task}/seed{seed}/{r.model}_{r.regime}"
        t0 = time.time()
        try:
            res = run_model(U, r.model, r.regime)
            if isinstance(res, dict):
                N_NEW += 1; RUN_TIMES.append((r.model, r.regime, time.time() - t0))
                m_ = res["metrics"]["test"]
                print(f"    {r.model:9s} {r.regime:7s} {PRIMARY_METRIC}={m_[PRIMARY_METRIC]:.4f}  fit {res['fit_seconds']:.1f}s"
                      f"  predict {res['predict_seconds']['test']:.1f}s")
        except ic.LeakageError:
            raise
        except Exception as e:
            oom = L.is_oom(e)
            warn(where, ("OUT OF MEMORY: " if oom else "") + str(e), exc=e)
            if oom and r.regime.startswith("N"):
                SKIP_LARGER[(ds, r.model)] = min(SKIP_LARGER.get((ds, r.model), float("inf")), int(r.regime[1:]))
            L.free_gpu()
    if N_NEW and N_NEW % 20 < len(g):   # projection of the remaining time from this session's measured run times
        left = int((~pd.Series([Path(p).exists() for p in plan.path])).sum())
        avg = np.mean([t for *_, t in RUN_TIMES])
        print(f"  ... {N_NEW} runs this session, {left} left; at {avg:.0f} s per run about {left*avg/3600:.1f} h remain")
print(f"Finished this session: {N_NEW} new runs in {(time.time()-T_START)/60:.1f} min")
DATA.clear(); gc.collect()
""")

# =====================================================================================
md(r"""
## 8. Collect results

Reads every run JSON into one long table (`results_long.csv`: one row per run, evaluation set and metric) and a per-class table, then summarises over seeds (mean, SD, number of seeds). From here on the notebook uses only these files.
""")
code(r"""
rows_, pcs_, runs_ = [], [], []
for f in sorted(RUNS.rglob("*.json")):
    r = json.load(open(f))
    base = {k: r.get(k) for k in ["dataset", "setting", "featset", "task", "seed", "model", "regime"]}
    runs_.append({**base, "status": r.get("status"), "n_train": r.get("n_train"), "fit_seconds": r.get("fit_seconds"),
                  "predict_seconds_test": (r.get("predict_seconds") or {}).get("test"), "total_seconds": r.get("total_seconds"),
                  "many_class_wrapper": r.get("many_class_wrapper"), "hierarchical": r.get("hierarchical"),
                  "n_eval_test": (r.get("n_eval") or {}).get("test"), "tabpfn_version": r.get("tabpfn_version")})
    if r.get("status") != "ok":
        continue
    for ev, met in r["metrics"].items():
        for k, v in met.items():
            rows_.append({**base, "evalset": ev, "metric": k, "value": v})
    for ev, pc in r["per_class"].items():
        for cl, d in pc.items():
            pcs_.append({**base, "evalset": ev, "class": cl, "recall": d["recall"], "n_test": d["n_test"]})
R = pd.DataFrame(rows_); PC = pd.DataFrame(pcs_); RUNINFO = pd.DataFrame(runs_)
if not len(R):
    raise RuntimeError("No finished runs found: see the warnings above.")
R.to_csv(OUT / "results_long.csv", index=False); PC.to_csv(OUT / "per_class_long.csv", index=False)
RUNINFO.to_csv(OUT / "runs_info.csv", index=False)
KEYS = ["dataset", "setting", "featset", "task", "model", "regime", "evalset", "metric"]
S = R.groupby(KEYS)["value"].agg(mean="mean", sd="std", n="count").reset_index()
S.to_csv(OUT / "results_summary.csv", index=False)
MAIN_N = f"N{CONTEXT_SIZES[0]}"
print(f"{len(RUNINFO)} runs read ({(RUNINFO.status == 'ok').sum()} ok, {(RUNINFO.status != 'ok').sum()} not ok)")
cov = RUNINFO.groupby(["featset", "setting", "dataset", "task"]).status.apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}")
display(cov.unstack("task"))
""")

# =====================================================================================
md(r"""
## 9. Figures (600 dpi PNG + vector PDF + SVG)

**Style rules applied to every figure** (checked automatically by `L.qc_figure`; the QC table is printed at the end):
- Sized for the journal: single column 90 mm, double column 190 mm wide. Text is at least 7 pt **at that printed size** (8.5–9.5 pt for labels and legends), pure black, never transparent; axis lines 1 pt, data lines 1.6 pt, markers 6.5 pt.
- Colour-blind-safe palette (Okabe–Ito based, validated for deuteranopia, protanopia and tritanopia) and a second cue for every series: each model has its own marker shape; trees trained on the matched context use hollow markers and dashed lines.
- Error bars are ±1 SD across seeds (or the 95% t-interval for paired differences), clipped at the feasible range (0–100 %, ±100 pp); the tables give the unclipped values. PDF/SVG keep text as text (TrueType embedded), so the figures stay sharp when scaled in Word.

Insert the PNG (or PDF) into Word at 100 % of its saved width; the preview document in section 11 shows exactly that.
""")
code(r"""
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
FONT = L.set_pub_style()
print("font:", FONT)
QC = []
SER_MAIN = [("xgboost", "full"), ("lightgbm", "full"), ("xgboost", MAIN_N), ("lightgbm", MAIN_N), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
def lab(m, reg):
    return L.model_label(m, reg)
def get(ds, setting, fs, task, m, reg, ev, metric):
    s = S[(S.dataset == ds) & (S.setting == setting) & (S.featset == fs) & (S.task == task) & (S.model == m) &
          (S.regime == reg) & (S.evalset == ev) & (S.metric == metric)]
    return (float(s["mean"].iloc[0]), float(s["sd"].iloc[0]) if s["n"].iloc[0] > 1 else np.nan, int(s["n"].iloc[0])) if len(s) else (np.nan, np.nan, 0)
def panel_grid(n, ncols, w, h_per):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h_per * nrows), squeeze=False)
    return fig, axes.ravel()
MNAME = L.METRIC_NAMES[PRIMARY_METRIC]
def letter(i):
    return f"({'abcdefghijklmnopqrstuvwxyz'[i]}) "
DS_DONE = [d for d in AVAIL if d in set(S.dataset)]
""")
md(r"""
### Figure 1. The split ladder: how much of each model's score survives honest evaluation

Binary task (benign vs attack). One panel per dataset; x = evaluation setting, y = primary metric (×100). *Random* vs *Deduplicated* is not a clean measure of duplicate inflation (the random split also keeps conflicting-label vectors and classes that deduplication removes); Table 3b measures inflation within the random split. The drop to *Temporal* adds drift (and unseen attack families, except on UNSW-NB15).
""")
code(r"""
def fig_ladder(metric=PRIMARY_METRIC, task="binary", name="fig1_split_ladder"):
    sets_ = [s for s in ["random", "dedup", "temporal_forward"] if s in SETTINGS]
    fig, axes = panel_grid(len(DS_DONE) + 1, 3, L.WIDTH_2COL, 2.35)
    dx = np.linspace(-0.25, 0.25, len(SER_MAIN))
    for i_, (ax, ds) in enumerate(zip(axes, DS_DONE)):
        for k, (m, reg) in enumerate(SER_MAIN):
            vals = [get(ds, st, "no_id", task, m, reg, "test", metric) for st in sets_]
            x = np.arange(len(sets_)) + dx[k]
            mu = np.array([v[0] for v in vals]) * 100; sd = np.array([v[1] for v in vals]) * 100
            st_ = L.series_style(m, reg)
            ax.errorbar(x, mu, yerr=L.clipped_err(mu, sd, 0, 100), capsize=2.5, elinewidth=1.2, label=lab(m, reg), **st_)
        ax.set_xticks(range(len(sets_))); ax.set_xticklabels([L.SETTING_SHORT[s] for s in sets_])
        ax.set_title(letter(i_) + L.DATASET_NAMES.get(ds, ds)); ax.set_ylabel(f"{L.METRIC_NAMES[metric]} (%)")
        ax.set_xlim(-0.5, len(sets_) - 0.5); ax.grid(axis="x", visible=False)
    for ax in axes[len(DS_DONE):]:
        ax.axis("off")
    axes[len(DS_DONE)].legend(handles=L.legend_handles([(m, r, lab(m, r)) for m, r in SER_MAIN]), loc="center",
                              title="Model (training rows)", frameon=True)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_ladder())
""")
md(r"""
### Figure 2. Foundation models versus the best tree ensemble (paired differences)

For each dataset and main setting: difference in the primary metric between TabPFN or TabICL and the **better** of XGBoost and LightGBM (chosen per row by its mean score, which favours the trees), computed per seed and shown as mean with a 95 % t-interval. Left: trees trained on the full training data. Right: trees trained on the same N rows as the foundation models. Points right of zero favour the foundation model.
""")
code(r"""
def paired_delta(ds, setting, fs, task, tfm, tree_regime, metric=PRIMARY_METRIC, ev="test"):
    sub = R[(R.dataset == ds) & (R.setting == setting) & (R.featset == fs) & (R.task == task) & (R.evalset == ev) & (R.metric == metric)]
    a = sub[(sub.model == tfm) & (sub.regime == MAIN_N)].set_index("seed")["value"]
    best, best_mu, bt = None, -np.inf, None
    for t in TREES:
        b = sub[(sub.model == t) & (sub.regime == tree_regime)].set_index("seed")["value"]
        mu = b.mean() * (-1 if metric in L.LOWER_IS_BETTER else 1)
        if len(b) and mu > best_mu:
            best, best_mu, bt = b, mu, t
    if best is None or not len(a):
        return None
    d = (a - best).dropna()
    m_, h, n = L.t_interval(d.to_numpy())
    return dict(dataset=ds, setting=setting, featset=fs, task=task, tfm=tfm, tree_regime=tree_regime, best_tree=bt, delta=m_,
                ci_half=h, n_seeds=n, wins=int((d > 0).sum()) if metric not in L.LOWER_IS_BETTER else int((d < 0).sum()))

def fig_forest(task="binary", name="fig2_paired_difference", metric=PRIMARY_METRIC):
    main_sets = [s for s in ["dedup", "temporal_forward"] if s in SETTINGS and s in TASKS and task in TASKS[s]]
    rowsf = [(ds, st) for ds in DS_DONE for st in main_sets]
    D_ = [paired_delta(ds, st, "no_id", task, tfm, treg, metric) for ds, st in rowsf for tfm in TFMS for treg in ["full", MAIN_N]]
    D_ = pd.DataFrame([d for d in D_ if d])
    if not len(D_):
        print("no data"); return None
    fig, axes = plt.subplots(1, 2, figsize=(L.WIDTH_2COL, 0.42 * len(rowsf) + 1.25), sharey=True)
    ylab = [f"{L.DATASET_SHORT.get(ds, ds)} · {L.SETTING_SHORT[st]}" for ds, st in rowsf]
    for ax, treg, ttl in zip(axes, ["full", MAIN_N], ["(a) vs best tree, full training data", f"(b) vs best tree, same {L._fmt_n(CONTEXT_SIZES[0])} rows"]):
        for k, tfm in enumerate(TFMS):
            sub = D_[(D_.tfm == tfm) & (D_.tree_regime == treg)]
            y = np.array([rowsf.index((a, b)) for a, b in zip(sub.dataset, sub.setting)]) + (k - 0.5) * 0.28
            ax.errorbar(sub.delta * 100, y, xerr=L.clipped_err(sub.delta * 100, sub.ci_half * 100, -100, 100), fmt=L.MODEL_MARKERS[tfm], color=L.MODEL_COLORS[tfm],
                        markersize=6.5, elinewidth=1.4, capsize=2.5, label=L.MODEL_NAMES[tfm], markeredgewidth=1.2)
        ax.axvline(0, color="black", lw=1.1)
        ax.set_title(ttl); ax.set_xlabel(f"Δ {L.METRIC_NAMES[metric]} (percentage points)")
        ax.set_yticks(range(len(rowsf))); ax.set_yticklabels(ylab)
        ax.grid(axis="y", visible=False)
        for yb in np.arange(len(main_sets), len(rowsf), len(main_sets)) - 0.5:   # thin separators between datasets
            ax.axhline(yb, color="#7F7F7F", lw=0.8)
    axes[0].set_ylim(len(rowsf) - 0.5, -0.5)   # shared y axis: first row at the top (set once)
    axes[1].legend(loc="best", title="Foundation model")
    fig.tight_layout(w_pad=1.5)
    D_.to_csv(TAB / f"{name}_data.csv", index=False)
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_forest())
""")
md(r"""
### Figure 3. Per-family recall (deduplicated split, attack-family task)

Rows: models; columns: attack families with at least 30 test rows, plus all smaller families pooled. Values are recall (%) averaged over seeds. Single-hue scale; the annotation colour switches to white on dark cells for contrast.
""")
code(r"""
def fig_family_heatmap(setting="dedup", name="fig3_family_recall"):
    from matplotlib.colors import Normalize
    sub = PC[(PC.setting == setting) & (PC.featset == "no_id") & (PC.task == "family") & (PC.evalset == "test")]
    dss = [d for d in DS_DONE if d in set(sub.dataset)]
    if not dss:
        print("no data"); return None
    cmap = plt.get_cmap("Blues"); norm = Normalize(0, 100)
    short_n = L._fmt_n(CONTEXT_SIZES[0])
    col_lab = {"xgboost": "XGB", "lightgbm": "LGBM", "tabpfn": "TabPFN", "tabicl": "TabICL"}
    cols = [f"{col_lab[m]}\n{'full' if r == 'full' else short_n}" for m, r in SER_MAIN]
    mats = {}
    for ds in dss:
        s = sub[sub.dataset == ds].groupby(["model", "regime", "class"]).recall.mean().reset_index()
        classes = sorted(s["class"].unique(), key=lambda c: (c.startswith("rare"), c.lower() != "benign", c.lower()))
        M = np.full((len(classes), len(SER_MAIN)), np.nan)
        for j, (m, reg) in enumerate(SER_MAIN):
            for i, c in enumerate(classes):
                v = s[(s.model == m) & (s.regime == reg) & (s["class"] == c)].recall
                if len(v): M[i, j] = v.iloc[0] * 100
        mats[ds] = (classes, M)
    ncol = 2 if len(dss) > 1 else 1
    nrow = int(np.ceil(len(dss) / ncol))
    grid = [dss[i * ncol:(i + 1) * ncol] for i in range(nrow)]
    heights = [max(len(mats[d][0]) for d in row) * 0.24 + 0.75 for row in grid]
    fig = plt.figure(figsize=(L.WIDTH_2COL, sum(heights) + 0.2), layout="constrained")
    gs = fig.add_gridspec(nrow, ncol, height_ratios=heights)
    im = None
    for k, ds in enumerate(dss):
        ax = fig.add_subplot(gs[k // ncol, k % ncol])
        classes, M = mats[ds]
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                            color=L.text_color_on(cmap, norm, M[i, j]))
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7.5)
        ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=2)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels([c.replace("_", " ") for c in classes], fontsize=8)
        ax.set_title(letter(k) + L.DATASET_NAMES.get(ds, ds), fontsize=9)
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(True); sp_.set_linewidth(1.0)
    if len(dss) % ncol:   # empty grid cell: horizontal colour bar there
        cax = fig.add_subplot(gs[nrow - 1, ncol - 1]); cax.axis("off")
        cb = fig.colorbar(im, ax=cax, orientation="horizontal", fraction=0.25, aspect=18, location="bottom")
    else:
        cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", fraction=0.04, aspect=40, location="bottom")
    cb.set_label("Recall (%)"); cb.outline.set_linewidth(1.0)
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_family_heatmap())
""")
md(r"""
### Figure 4. Detection rate per attack family on the temporal split

Binary task, `temporal_forward`. Families marked † never occur in the training period (novel at test time). Benign and benign-labelled families (Attempted in the corrected CIC-IDS2017) are not attacks and are not shown; their false-positive rate is in Table 1.
""")
code(r"""
def fig_temporal_families(name="fig4_temporal_detection"):
    if "temporal_forward" not in SETTINGS:
        return None
    sub = PC[(PC.setting == "temporal_forward") & (PC.featset == "no_id") & (PC.task == "binary") & (PC.evalset == "test")]
    dss = [d for d in DS_DONE if d in set(sub.dataset)]
    if not dss:
        print("no data"); return None
    nov = pd.read_csv(NB01 / "temporal_forward_novelty.csv") if (NB01 / "temporal_forward_novelty.csv").exists() else pd.DataFrame()
    fig, axes = plt.subplots(len(dss), 1, figsize=(L.WIDTH_2COL, 1.9 * len(dss) + 0.5), squeeze=False)
    ser = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
    for ax, ds in zip(axes[:, 0], dss):
        s = sub[sub.dataset == ds]
        not_attack = get_benign_like(ds)   # Benign and benign-labelled families (e.g. Attempted): not detections
        classes = sorted([c for c in s["class"].unique() if c not in not_attack], key=lambda c: (c.startswith("rare"), c))
        unseen = set(nov[(nov.dataset == ds) & (~nov.seen_in_train.astype(bool))].test_family) if len(nov) else set()
        dx = np.linspace(-0.27, 0.27, len(ser))
        for k, (m, reg) in enumerate(ser):
            g = s[(s.model == m) & (s.regime == reg)].groupby("class").recall.agg(["mean", "std"])
            mu = np.array([g["mean"].get(c, np.nan) for c in classes]) * 100
            sd = np.array([g["std"].get(c, np.nan) for c in classes]) * 100
            st_ = L.series_style(m, reg); st_["linestyle"] = "none"
            ax.errorbar(np.arange(len(classes)) + dx[k], mu, yerr=L.clipped_err(mu, sd, 0, 100), capsize=2, elinewidth=1.1,
                        label=lab(m, reg), **st_)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([(c.replace("_", " ") + (" †" if c in unseen else "")) for c in classes], rotation=25, ha="right",
                           rotation_mode="anchor", fontsize=8)
        ax.set_ylim(-5, 105); ax.set_ylabel("Detection rate (%)"); ax.set_title(letter(dss.index(ds)) + L.DATASET_NAMES.get(ds, ds))
        ax.set_xlim(-0.6, len(classes) - 0.4); ax.grid(axis="x", visible=False)
        for xb in np.arange(len(classes) - 1) + 0.5:
            ax.axvline(xb, color="#BDBDBD", lw=0.6, zorder=0, gid="guide")
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=4, frameon=True)
    fig.tight_layout(h_pad=0.8)
    return L.save_fig(fig, FIG / name, qc_log=QC)
_BENIGN = {}
def get_benign(ds):
    if ds not in _BENIGN:
        d = pd.read_parquet(CACHE / f"{ds}.parquet", columns=["__y_bin", "__y_family"])
        _BENIGN[ds] = d.loc[d["__y_bin"] == 0, "__y_family"].astype(str).value_counts().index[0]
    return _BENIGN[ds]
_BENIGN_LIKE = {}
def get_benign_like(ds):
    # Families whose rows are all labelled 0 in the binary task (Benign; 'Attempted' in the corrected CIC-IDS2017).
    # For them a 'correct' binary prediction means 'kept benign', so they are not shown as detection rates.
    if ds not in _BENIGN_LIKE:
        d = pd.read_parquet(CACHE / f"{ds}.parquet", columns=["__y_bin", "__y_family"])
        mx = d.groupby(d["__y_family"].astype(str))["__y_bin"].max()
        _BENIGN_LIKE[ds] = set(mx[mx == 0].index)
    return _BENIGN_LIKE[ds]
print(fig_temporal_families())
""")
md(r"""
### Figure 5. Cross-network stress test (NetFlow v3, binary task)

Each matrix: rows = training network, columns = test network; diagonal = within-network `dedup` test. Top row: all features; bottom row: testbed features (TTL, retransmission, ICMP) removed. Values: primary metric (%) averaged over seeds. Notebook 01 found the three networks almost perfectly separable (domain AUC ≈ 1.0), so off-diagonal cells measure behaviour far outside the training support. This is a stress test, not a main result.
""")
code(r"""
def cross_matrix(m, reg, fs, metric=PRIMARY_METRIC):
    nf = [d for d in NETFLOW if d in DS_DONE]
    M = np.full((len(nf), len(nf)), np.nan)
    for i, a in enumerate(nf):
        for j, b in enumerate(nf):
            ev = "test" if a == b else f"cross:{b}"
            M[i, j] = get(a, "dedup", fs, "binary", m, reg, ev, metric)[0] * 100
    return nf, M

def fig_cross(name="fig5_cross_network", metric=PRIMARY_METRIC):
    from matplotlib.colors import Normalize
    nf = [d for d in NETFLOW if d in DS_DONE]
    if len(nf) < 2 or not S.evalset.str.startswith("cross:").any():
        print("no cross-network results"); return None
    fss = ["no_id"] + (["no_testbed"] if RUN_ABLATION and (S.featset == "no_testbed").any() else [])
    ser = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
    cmap = plt.get_cmap("Blues"); norm = Normalize(0, 100)
    fig, axes = plt.subplots(len(fss), len(ser), figsize=(L.WIDTH_2COL, 2.05 * len(fss) + 0.55), squeeze=False)
    for r_, fs in enumerate(fss):
        for c_, (m, reg) in enumerate(ser):
            ax = axes[r_, c_]
            _, M = cross_matrix(m, reg, fs, metric)
            im = ax.imshow(M, cmap=cmap, norm=norm)
            for i in range(len(nf)):
                for j in range(len(nf)):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                                color=L.text_color_on(cmap, norm, M[i, j]), fontweight="bold" if i == j else "normal")
            short = [L.DATASET_SHORT[d] for d in nf]
            ax.set_xticks(range(len(nf)))
            ax.set_xticklabels(short if r_ == len(fss) - 1 else [""] * len(nf), rotation=30, ha="right", rotation_mode="anchor", fontsize=8)
            for sp_ in ax.spines.values():
                sp_.set_visible(True); sp_.set_linewidth(1.0)
            ax.set_yticks(range(len(nf))); ax.set_yticklabels(short if c_ == 0 else [""] * len(nf), fontsize=8)
            ax.grid(False)
            if r_ == 0:
                ax.set_title(lab(m, reg), fontsize=8.5)
            if c_ == 0:
                ax.set_ylabel(("All features" if fs == "no_id" else "No testbed features") + "\nTrained on", fontsize=8.5)
    fig.supxlabel("Tested on", fontsize=9, y=0.0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.015)
    cb.set_label(f"{L.METRIC_NAMES[metric]} (%)"); cb.outline.set_linewidth(1.0)
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_cross())
""")
md(r"""
### Figure 6. Effect of removing testbed-specific features (NetFlow v3)

Paired difference (no testbed features − all features) in the primary metric, per seed, mean with 95 % t-interval. Negative values mean the model relied on TTL, retransmission or ICMP fields. Cross-network values average the two foreign test networks.
""")
code(r"""
def ablation_deltas(metric=PRIMARY_METRIC):
    out = []
    ser = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
    sub = R[(R.task == "binary") & (R.metric == metric)]
    for ds in [d for d in NETFLOW if d in DS_DONE]:
        for st in ABLATION_SETTINGS + ["cross"]:
            for m, reg in ser:
                setting = "dedup" if st == "cross" else st
                s = sub[(sub.dataset == ds) & (sub.setting == setting) & (sub.model == m) & (sub.regime == reg)]
                s = s[s.evalset.str.startswith("cross:")] if st == "cross" else s[s.evalset == "test"]
                if not len(s):
                    continue
                piv = s.groupby(["featset", "seed"]).value.mean().unstack("featset")
                if not {"no_id", "no_testbed"} <= set(piv.columns):
                    continue
                d = (piv["no_testbed"] - piv["no_id"]).dropna()
                mu, h, n = L.t_interval(d.to_numpy())
                out.append(dict(dataset=ds, setting=st, model=m, regime=reg, delta=mu, ci_half=h, n_seeds=n,
                                with_testbed=piv["no_id"].mean(), without_testbed=piv["no_testbed"].mean()))
    return pd.DataFrame(out)

def fig_ablation(name="fig6_testbed_ablation", metric=PRIMARY_METRIC):
    A = ablation_deltas(metric)
    if not len(A):
        print("no ablation results"); return None
    A.to_csv(TAB / f"{name}_data.csv", index=False)
    sts = [s for s in ABLATION_SETTINGS + ["cross"] if s in set(A.setting)]
    stn = {**L.SETTING_SHORT, "cross": "Cross-network"}
    ser = [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]
    dss = [d for d in NETFLOW if d in set(A.dataset)]
    fig, axes = plt.subplots(1, len(sts), figsize=(L.WIDTH_2COL, 0.55 * len(dss) + 1.55), sharey=True, squeeze=False)
    for ax, st in zip(axes[0], sts):
        for k, (m, reg) in enumerate(ser):
            s = A[(A.setting == st) & (A.model == m) & (A.regime == reg)]
            y = np.array([dss.index(d) for d in s.dataset]) + (k - 1.5) * 0.18
            st_ = L.series_style(m, reg)
            ax.errorbar(s.delta * 100, y, xerr=L.clipped_err(s.delta * 100, s.ci_half * 100, -100, 100), fmt=st_["marker"], color=st_["color"],
                        markerfacecolor=st_["markerfacecolor"], markeredgecolor=st_["color"], markeredgewidth=1.3,
                        markersize=6, elinewidth=1.3, capsize=2, label=lab(m, reg))
        ax.axvline(0, color="black", lw=1.1)
        ax.set_yticks(range(len(dss))); ax.set_yticklabels([L.DATASET_SHORT[d] for d in dss])
        ax.set_title(letter(sts.index(st)) + stn[st]); ax.set_xlabel(f"Δ {L.METRIC_NAMES[metric]} (pp)"); ax.grid(axis="y", visible=False)
    axes[0, 0].set_ylim(len(dss) - 0.5, -0.5)
    handles = L.legend_handles([(m, r, lab(m, r)) for m, r in ser])
    for h in handles: h.set_linestyle("none")
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0), frameon=True)
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_ablation())
""")
md(r"""
### Figure 7. Computational cost

Median wall-clock time per run (fit + prediction of the test evaluation sample) over all runs of the main settings, log scale. Trees: training on the full-data or matched context (tuning time excluded). Foundation models: in-context fit plus prediction. Measured on this machine (GPU recorded in the manifest).
""")
code(r"""
def fig_cost(name="fig7_cost"):
    ok = RUNINFO[(RUNINFO.status == "ok") & (RUNINFO.featset == "no_id")].copy()
    if not len(ok):
        return None
    ok["seconds"] = ok.fit_seconds + ok.predict_seconds_test
    ser = [s for s in SER_MAIN if ((ok.model == s[0]) & (ok.regime == s[1])).any()]
    dss = [d for d in DS_DONE if d in set(ok.dataset)]
    fig, ax = plt.subplots(figsize=(L.WIDTH_15COL, 0.42 * len(dss) * 1.0 + 1.6))
    dy = np.linspace(-0.3, 0.3, len(ser))
    for k, (m, reg) in enumerate(ser):
        med = [ok[(ok.dataset == d) & (ok.model == m) & (ok.regime == reg)].seconds.median() for d in dss]
        st_ = L.series_style(m, reg); st_["linestyle"] = "none"
        ax.plot(med, np.arange(len(dss)) + dy[k], label=lab(m, reg), **st_)
    ax.set_xscale("log"); ax.set_xlabel("Seconds per run (median, log scale)")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(dss))); ax.set_yticklabels([L.DATASET_SHORT[d] for d in dss]); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
    fig.tight_layout()
    return L.save_fig(fig, FIG / name, qc_log=QC)
print(fig_cost())
""")

# =====================================================================================
md(r"""
## 10. Tables (CSV, LaTeX booktabs, Word)

Each table is written as `.csv` (UTF-8 with BOM so Excel shows ±), `.tex` (booktabs, `\textbf` marks the best value per block) and `.docx` (journal style: three horizontal rules, black 8.5 pt text, bold header). Scores are percentages, mean ± SD over seeds; Brier and NLL are on their natural scale. "Best" is decided on the unrounded means and only among rows of the same dataset and setting.
""")
code(r"""
DOC_T = L.new_docx("Notebook 03 tables" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""), landscape=True)
TABS = []
PCT = {"macro_f1", "mcc", "pr_auc", "roc_auc", "balanced_accuracy", "detection_rate", "fpr", "ece", "weighted_f1", "accuracy", "attack_f1"}
def cell(mean, sd, metric):
    if metric in PCT:
        return L.fmt_pm(mean, sd, 100, 2)
    return L.fmt_pm(mean, sd, 1, 4)

def results_table(task, metrics, settings, fs="no_id", ev="test", series=None):
    series = series or SER_MAIN
    rows, bold = [], []
    for ds in DS_DONE:
        for st in settings:
            block = []
            for m, reg in series:
                vals = {k: get(ds, st, fs, task, m, reg, ev, k) for k in metrics}
                if all(v[2] == 0 for v in vals.values()):
                    continue
                block.append((m, reg, vals))
            if not block:
                continue
            best = {}
            for k in metrics:
                mus = [b[2][k][0] for b in block]
                if np.all(np.isnan(mus)):
                    best[k] = None; continue
                best[k] = np.nanargmin(mus) if k in L.LOWER_IS_BETTER else np.nanargmax(mus)
            for i, (m, reg, vals) in enumerate(block):
                rows.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Setting": L.SETTING_NAMES[st], "Model": lab(m, reg),
                             **{L.METRIC_NAMES[k] + (" (%)" if k in PCT else ""): cell(*vals[k][:2], k) for k in metrics},
                             "Seeds": max(v[2] for v in vals.values())})
                bold.append([False, False, False] + [best[k] == i for k in metrics] + [False])
    df = pd.DataFrame(rows)
    return df, pd.DataFrame(bold, columns=df.columns) if len(df) else None

def emit(df, bold, stem, caption, note=None, landscape=True, group_col="Dataset"):
    if df is None or not len(df):
        print(f"{stem}: no data"); return
    if SMOKE_TEST:
        caption = "[SMOKE TEST, not results] " + caption
    L.export_table(df, TAB / stem, caption, bold=bold, note=note, group_col=group_col, docs=[DOC_T], landscape=landscape)
    TABS.append(stem)
    L.show_table(df, caption, bold, note)

NOTE_W = (f"Metrics are Horvitz–Thompson-weighted estimates for the full test part, computed on a class-stratified evaluation sample "
          f"(≤{EVAL_PER_CLASS:,} rows per attack family, ≤{EVAL_BENIGN:,} benign rows). Mean ± SD over seeds; bold = best in the "
          f"block (unrounded means). Full-data trees use at most {TREE_TRAIN_CAP:,} training rows; '{L._fmt_n(CONTEXT_SIZES[0])} rows' "
          f"models share the same stratified context. DR = detection rate (attack recall); FPR = false-positive rate on benign flows.")
BIN_M = ["macro_f1", "mcc", "pr_auc", "roc_auc", "detection_rate", "fpr", "brier", "ece"]
FAM_M = ["macro_f1", "balanced_accuracy", "mcc", "weighted_f1", "nll", "brier", "ece"]
df, b = results_table("binary", BIN_M, [s for s in ["dedup", "temporal_forward"] if s in SETTINGS])
emit(df, b, "table1_binary_main", "Table 1. Binary detection (benign vs attack) on the deduplicated and temporal splits.", NOTE_W)
df, b = results_table("family", FAM_M, [s for s in ["dedup"] if s in SETTINGS])
emit(df, b, "table2_family_dedup", "Table 2. Attack-family classification on the deduplicated split.",
     NOTE_W + " Macro scores average over the families present in the test part.")
""")
code(r"""
# Table 3: duplicate inflation (random minus deduplicated, paired by seed: seed s of both splits)
def inflation_table(task="binary", metrics=("macro_f1", "mcc", "pr_auc")):
    if "random" not in SETTINGS:
        return None, None
    out = []
    for ds in DS_DONE:
        for m, reg in SER_MAIN:
            row = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Model": lab(m, reg)}
            any_ = False
            for k in metrics:
                s = R[(R.dataset == ds) & (R.featset == "no_id") & (R.task == task) & (R.model == m) & (R.regime == reg) &
                      (R.evalset == "test") & (R.metric == k)]
                piv = s.pivot_table(index="seed", columns="setting", values="value")
                if not {"random", "dedup"} <= set(piv.columns):
                    row[f"Random (%) {L.METRIC_NAMES[k]}"] = "–"; row[f"Δ {L.METRIC_NAMES[k]} (pp)"] = "–"; continue
                any_ = True
                d = (piv["random"] - piv["dedup"]).dropna()
                row[f"Random (%) {L.METRIC_NAMES[k]}"] = L.fmt_pm(piv["random"].mean(), piv["random"].std(), 100, 2)
                row[f"Δ {L.METRIC_NAMES[k]} (pp)"] = L.fmt_pm(d.mean(), d.std(), 100, 2)
            if any_:
                out.append(row)
    return pd.DataFrame(out), None
df, b = inflation_table()
emit(df, b, "table3_duplicate_inflation",
     "Table 3. Score on the random split and its difference from the deduplicated split (random − dedup, binary task).",
     "Δ in percentage points, mean ± SD of the per-seed paired difference (seed s of both splits). Not a pure duplicate effect: the random split also keeps "
     "conflicting-label vectors and classes removed by deduplication. Table 3b isolates duplicate inflation.")

# Table 4: paired differences TFM - best tree
def delta_table(task="binary"):
    out = []
    for st in [s for s in ["dedup", "temporal_forward"] if s in SETTINGS and task in TASKS[s]]:
        for ds in DS_DONE:
            for tfm in TFMS:
                for treg in ["full", MAIN_N]:
                    for k in ["macro_f1", "mcc", "pr_auc"]:
                        d = paired_delta(ds, st, "no_id", task, tfm, treg, k)
                        if d:
                            out.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Setting": L.SETTING_NAMES[st],
                                        "Foundation model": L.MODEL_NAMES[tfm],
                                        "Reference": f"best tree ({'full data' if treg == 'full' else L._fmt_n(CONTEXT_SIZES[0]) + ' rows'})",
                                        "Metric": L.METRIC_NAMES[k], "Best tree": L.MODEL_NAMES[d["best_tree"]],
                                        "Δ (pp)": f"{d['delta']*100:+.2f}" if np.isfinite(d["delta"]) else "–",
                                        "95% CI (pp)": (f"[{(d['delta']-d['ci_half'])*100:+.2f}, {(d['delta']+d['ci_half'])*100:+.2f}]"
                                                        if np.isfinite(d["ci_half"]) else "–"),
                                        "Wins/seeds": f"{d['wins']}/{d['n_seeds']}"})
    return pd.DataFrame(out), None
df, b = delta_table()
emit(df, b, "table4_paired_differences", "Table 4. Paired differences between each foundation model and the best tree ensemble (binary task).",
     "Δ = foundation model − best tree, per seed; mean and two-sided 95% t-interval over seeds (with 5 seeds the interval is wide by "
     "construction). The best tree is chosen per row by its mean score, which favours the trees. Wins = seeds on which the foundation model scored higher.")
""")
code(r"""
# Table 5: per-family recall (dedup, family task) in wide form; Table 6: temporal per-family detection
def per_class_table(setting, task, series=None):
    series = series or SER_MAIN
    sub = PC[(PC.setting == setting) & (PC.featset == "no_id") & (PC.task == task) & (PC.evalset == "test")]
    out = []
    for ds in [d for d in DS_DONE if d in set(sub.dataset)]:
        s = sub[sub.dataset == ds]
        not_attack = get_benign_like(ds)
        for c in sorted(s["class"].unique(), key=lambda c: (c.startswith("rare"), c)):
            if task == "binary" and c in not_attack:
                continue
            row = {"Dataset": L.DATASET_SHORT.get(ds, ds), "Class": c.replace("_", " "),
                   "Test rows": f"{int(s[s['class'] == c].n_test.max()):,}"}
            for m, reg in series:
                v = s[(s["class"] == c) & (s.model == m) & (s.regime == reg)].recall
                row[lab(m, reg)] = L.fmt_pm(v.mean(), v.std() if len(v) > 1 else np.nan, 100, 1) if len(v) else "–"
            out.append(row)
    return pd.DataFrame(out)
emit(per_class_table("dedup", "family"), None, "table5_family_recall_dedup",
     "Table 5. Per-family recall (%) on the deduplicated split (attack-family task).",
     f"Families with fewer than {MIN_TEST_ROWS_PER_CLASS} rows in the full test part are pooled as 'rare (pooled)'. Mean ± SD over seeds.")
if "temporal_forward" in SETTINGS:
    nov = pd.read_csv(NB01 / "temporal_forward_novelty.csv") if (NB01 / "temporal_forward_novelty.csv").exists() else pd.DataFrame()
    t6 = per_class_table("temporal_forward", "binary", [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)])
    if len(t6) and len(nov):
        seen = {(L.DATASET_SHORT.get(r.dataset, r.dataset), r.test_family.replace("_", " ")): bool(r.seen_in_train) for r in nov.itertuples()}
        t6.insert(2, "Seen in training", [("yes" if seen.get((a, b)) else ("no †" if (a, b) in seen else "–")) for a, b in zip(t6.Dataset, t6.Class)])
    emit(t6, None, "table6_temporal_family_detection",
         "Table 6. Detection rate (%) per attack family on the temporal split (binary task).",
         "† = family absent from the training period (novel at test time). Benign and benign-labelled families (Attempted in the corrected "
         "CIC-IDS2017) are not attacks and are excluded; their errors are part of the FPR in Table 1. Mean ± SD over seeds (model and context randomness only; one split).")
""")
code(r"""
# Table 7: cross-network; Table 8: testbed ablation; Table 9: cost; Table 10: evaluation design
def cross_table():
    nf = [d for d in NETFLOW if d in DS_DONE]
    out = []
    for fs in ["no_id", "no_testbed"]:
        for a in nf:
            for b in nf:
                ev = "test" if a == b else f"cross:{b}"
                row = {"Features": "all" if fs == "no_id" else "no testbed", "Trained on": L.DATASET_SHORT[a], "Tested on": L.DATASET_SHORT[b]}
                hit = False
                for m, reg in [("xgboost", "full"), ("lightgbm", "full"), ("tabpfn", MAIN_N), ("tabicl", MAIN_N)]:
                    mu, sd, n = get(a, "dedup", fs, "binary", m, reg, ev, PRIMARY_METRIC)
                    hit |= n > 0
                    row[lab(m, reg)] = L.fmt_pm(mu, sd, 100, 2)
                if hit:
                    out.append(row)
    return pd.DataFrame(out)
emit(cross_table(), None, "table7_cross_network", f"Table 7. Cross-network stress test, {MNAME} (%) on NetFlow v3 (binary task).",
     "Train = deduplicated training part of the source network; test = stratified weighted sample of all deduplicated rows of the target "
     "(own deduplicated test part on the diagonal). Domain AUC between these networks is ≈ 1.0 (Notebook 01).", group_col="Features")
A = ablation_deltas()
if len(A):
    t8 = pd.DataFrame({"Dataset": [L.DATASET_SHORT[d] for d in A.dataset],
                       "Setting": [{**L.SETTING_NAMES, "cross": "Cross-network"}[s] for s in A.setting],
                       "Model": [lab(m, r) for m, r in zip(A.model, A.regime)],
                       f"All features (%)": [f"{v*100:.2f}" for v in A.with_testbed],
                       f"No testbed features (%)": [f"{v*100:.2f}" for v in A.without_testbed],
                       "Δ (pp)": [f"{v*100:+.2f}" for v in A.delta],
                       "95% CI (pp)": [f"[{(d-h)*100:+.2f}, {(d+h)*100:+.2f}]" if np.isfinite(h) else "–" for d, h in zip(A.delta, A.ci_half)]})
    emit(t8, None, "table8_testbed_ablation", f"Table 8. Removing testbed-specific features ({', '.join(TESTBED_FEATURES)}): {MNAME}.",
         "Δ = without − with testbed features, per seed; mean and 95% t-interval. Cross-network rows average the two foreign test networks.")
ok = RUNINFO[RUNINFO.status == "ok"].copy()
if len(ok):
    ok["seconds"] = ok.fit_seconds + ok.predict_seconds_test
    t9 = ok[ok.featset == "no_id"].groupby(["dataset", "model", "regime"]).agg(
        runs=("seconds", "size"), train_rows=("n_train", "median"), fit_s=("fit_seconds", "median"),
        predict_s=("predict_seconds_test", "median"), eval_rows=("n_eval_test", "median")).reset_index()
    t9 = pd.DataFrame({"Dataset": [L.DATASET_SHORT.get(d, d) for d in t9.dataset], "Model": [lab(m, r) for m, r in zip(t9.model, t9.regime)],
                       "Runs": t9.runs, "Training rows (median)": [f"{int(v):,}" for v in t9.train_rows],
                       "Fit (s)": [f"{v:.1f}" for v in t9.fit_s], "Predict (s)": [f"{v:.1f}" for v in t9.predict_s],
                       "Test rows predicted": [f"{int(v):,}" for v in t9.eval_rows]})
    emit(t9, None, "table9_cost", f"Table 9. Median wall-clock cost per run on {GPU or 'CPU'}.",
         "Fit excludes hyperparameter tuning (trees). Foundation-model fit is the in-context set-up; most of their cost is at prediction time.", landscape=False)
# evaluation design table: sizes per dataset and setting (seed SEEDS[0])
des = []
for ds in DS_DONE:
    for st in SETTINGS:
        f = NB01 / "splits" / ds / st / ("seed_all.parquet" if st == "temporal_forward" else f"seed{SEEDS[0]}.parquet")
        if not f.exists():
            continue
        sp = ic.load_split(f)
        cnt = sp.part.value_counts()
        d = RUNINFO[(RUNINFO.dataset == ds) & (RUNINFO.setting == st) & (RUNINFO.featset == "no_id") & (RUNINFO.status == "ok")]
        des.append({"Dataset": L.DATASET_SHORT.get(ds, ds), "Setting": L.SETTING_NAMES[st], "Train": f"{cnt.get(ic.TRAIN, 0):,}",
                    "Calibration": f"{cnt.get(ic.CAL, 0):,}", "Test": f"{cnt.get(ic.TEST, 0):,}",
                    "Evaluation sample": f"{int(d.n_eval_test.median()):,}" if len(d) else "–",
                    "Seeds": int(d.seed.nunique()) if len(d) else 0})
emit(pd.DataFrame(des), None, "table10_evaluation_design", "Table 10. Split sizes (Notebook 01, seed 0) and evaluation-sample sizes.",
     "Train/calibration/test row counts after deduplication where applicable.", landscape=False)
DOC_T.save(TAB / "nb03_all_tables.docx")
print("tables:", TABS, "->", TAB / "nb03_all_tables.docx")
""")

md(r"""
### 10b. Duplicate inflation within the random split (Table 3b, corrects Table 3)

Table 3 compares the random split with the deduplicated split, but Notebook 01's random split also keeps conflicting-label vectors and classes that deduplication removes, so that difference mixes duplicate inflation with label noise and class mix. Table 3b measures inflation inside the random split: each run's saved predictions are scored on test rows with and without an exact copy in its training part. No model is retrained.
""")
code(r"""
# Table 3b. Duplicate inflation measured WITHIN the random split (corrects Table 3).
# The same saved predictions of each random-split run are scored on subsets of its evaluation sample:
#   all rows | rows whose feature vector carries one binary label in the whole dataset ("clean") |
#   clean rows with an exact copy in that seed's training part ("seen") | clean rows without one ("unseen").
# Inflation = score(clean) - score(clean & unseen): what exact train-test duplicates add.
# Label-noise penalty = score(all) - score(clean): what conflicting-label vectors take away.
# No model is retrained. Horvitz-Thompson weights stay valid on row subsets. Reads only Drive files.
import gc, time
import numpy as np, pandas as pd

def _vec_hash(df):
    # exact hash of each row's no-identifier feature vector (NaN-safe, order-sensitive)
    return pd.util.hash_pandas_object(df, index=False).to_numpy()

T3B_METRICS = ["macro_f1", "mcc", "pr_auc"]
t3b_rows, t3b_share = [], []
t0_ = time.time()
for ds in AVAIL:
    run_dirs = sorted((RUNS / ds / "random" / "no_id" / "binary").glob("seed*"))
    if not run_dirs:
        continue
    cols = list(SPECS[ds].features_noid)
    df_ = pd.read_parquet(CACHE / f"{ds}.parquet", columns=cols + ["__y_bin"])
    h = _vec_hash(df_[cols]); yb = df_["__y_bin"].to_numpy().astype(np.int8)
    del df_; gc.collect()
    # vectors that carry both binary labels anywhere in the dataset (irreducible error for the binary task)
    hy = pd.DataFrame({"h": h, "y": yb}).groupby("h")["y"].nunique()
    conflict_h = hy.index[hy.to_numpy() > 1].to_numpy()
    for sd in run_dirs:
        seed = int(sd.name.replace("seed", ""))
        sp = ic.load_split(NB01 / "splits" / ds / "random" / f"seed{seed}.parquet")
        train_h = np.unique(h[sp["row"].to_numpy()[sp["part"].to_numpy() == ic.TRAIN]])
        for pf in sorted(sd.glob("*.preds.parquet")):
            model, regime = pf.name.replace(".preds.parquet", "").split("_", 1)
            pr = pd.read_parquet(pf)
            pr = pr[pr.evalset == "test"]
            rows = pr["row"].to_numpy(); w = pr["w"].to_numpy(); y = pr["y"].to_numpy().astype(int); p1 = pr["p_1"].to_numpy()
            seen = np.isin(h[rows], train_h); clean = ~np.isin(h[rows], conflict_h)
            subsets = {"all": np.ones(len(rows), bool), "clean": clean, "seen": clean & seen, "unseen": clean & ~seen}
            rec = dict(dataset=ds, seed=seed, model=model, regime=regime)
            for name, m in subsets.items():
                met = L.binary_metrics(y[m], p1[m], w[m]) if m.sum() and len(np.unique(y[m])) == 2 else {}
                for k in T3B_METRICS:
                    rec[f"{name}:{k}"] = met.get(k, np.nan)
            t3b_rows.append(rec)
            if model == "xgboost" and regime == "full":   # shares are a property of the sample, not of the model
                t3b_share.append(dict(dataset=ds, seed=seed, seen_share=float(w[seen].sum() / w.sum()),
                                      conflict_share=float(w[~clean].sum() / w.sum()),
                                      seen_share_clean=float(w[clean & seen].sum() / max(w[clean].sum(), 1e-12))))
    del h, yb, hy, conflict_h; gc.collect()
    print(f"  {ds}: {len(run_dirs)} seeds scored | {time.time() - t0_:.0f} s")

T3B = pd.DataFrame(t3b_rows); T3B_SHARE = pd.DataFrame(t3b_share)
T3B.to_csv(OUT / "duplicate_inflation_within_random.csv", index=False)
T3B_SHARE.to_csv(OUT / "duplicate_inflation_shares.csv", index=False)

def _pm(v, digits=2):
    v = pd.Series(v).dropna()
    return L.fmt_pm(v.mean(), v.std() if len(v) > 1 else np.nan, 100, digits) if len(v) else "–"

t3b_out = []
for ds in [d for d in AVAIL if d in set(T3B.dataset)]:
    sh = T3B_SHARE[T3B_SHARE.dataset == ds]
    for m, reg in SER_MAIN:
        s = T3B[(T3B.dataset == ds) & (T3B.model == m) & (T3B.regime == reg)]
        if not len(s):
            continue
        t3b_out.append({
            "Dataset": L.DATASET_SHORT.get(ds, ds), "Model": lab(m, reg),
            "Test rows with train copy (%)": _pm(sh.seen_share_clean, 1),
            "Conflicting-label rows (%)": _pm(sh.conflict_share, 2),
            "Macro-F1 all (%)": _pm(s["all:macro_f1"]),
            "Macro-F1 unseen (%)": _pm(s["unseen:macro_f1"]),
            "Inflation Macro-F1 (pp)": _pm(s["clean:macro_f1"] - s["unseen:macro_f1"]),
            "Label-noise penalty (pp)": _pm(s["all:macro_f1"] - s["clean:macro_f1"]),
            "Inflation MCC (pp)": _pm(s["clean:mcc"] - s["unseen:mcc"]),
        })
t3b = pd.DataFrame(t3b_out)
emit(t3b, None, "table3b_duplicate_inflation_within_random",
     "Table 3b. Duplicate inflation measured within the random split (binary task).",
     "Every model is scored on subsets of its own random-split test sample. 'Unseen' = rows whose exact no-identifier feature vector "
     "does not occur in that seed's training part, excluding vectors that carry both labels in the dataset. Inflation = score on "
     "non-conflicting rows minus score on unseen non-conflicting rows; label-noise penalty = score on all rows minus score on "
     "non-conflicting rows. Shares are Horvitz–Thompson-weighted estimates for the full test part. Mean ± SD over seeds.")
DOC_T.save(TAB / "nb03_all_tables.docx")
print(f"Table 3b done in {time.time() - t0_:.0f} s -> {TAB / 'table3b_duplicate_inflation_within_random.csv'}")
""")

# =====================================================================================
md(r"""
## 11. Word preview of every figure, and quality-control report

`nb03_figures_preview.docx` places each figure at its journal width (90 or 190 mm) on an A4 page, exactly as it will appear when you insert it in Word. Open it and zoom to 100 % to judge readability. The QC table lists the automatic checks of every figure (minimum text size 7 pt at printed size, black and opaque text, line and marker widths, overlapping tick labels, 600 dpi).
""")
code(r"""
CAPTIONS = {
    "fig1_split_ladder": f"Figure 1. {MNAME} (%) of each model on the random, deduplicated and temporal splits (binary task). Error bars: ±1 SD over seeds.",
    "fig2_paired_difference": f"Figure 2. Paired difference in {MNAME} between each foundation model and the best tree ensemble; mean and 95% t-interval over seeds.",
    "fig3_family_recall": (f"Figure 3. Per-family recall (%) on the deduplicated split, attack-family task (mean over seeds). XGB = XGBoost, "
                           f"LGBM = LightGBM; 'full' = full training data, '{L._fmt_n(CONTEXT_SIZES[0])}' = the shared context of that many rows."),
    "fig4_temporal_detection": "Figure 4. Detection rate per attack family on the temporal split; † = family not seen in training; benign-labelled families (Attempted) excluded. Error bars: ±1 SD.",
    "fig5_cross_network": f"Figure 5. Cross-network stress test on NetFlow v3, {MNAME} (%); diagonal = within-network deduplicated test.",
    "fig6_testbed_ablation": f"Figure 6. Change in {MNAME} when TTL, retransmission and ICMP fields are removed; mean and 95% t-interval over seeds.",
    "fig7_cost": "Figure 7. Median wall-clock time per run (fit + prediction), log scale.",
}
DOC_F = L.new_docx("Notebook 03 figures, inserted at journal width" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""))
for rec in QC:
    png = FIG / f"{rec['figure']}.png"
    w = min(rec.get("width_in_at_600dpi", L.WIDTH_2COL), L.WIDTH_2COL)
    L.docx_add_figure(DOC_F, png, CAPTIONS.get(rec["figure"], rec["figure"]), w)
DOC_F.save(FIG / "nb03_figures_preview.docx")
qc = pd.DataFrame(QC)
qc.to_csv(OUT / "figure_qc.csv", index=False)
display(qc)
for rec in QC:
    if not rec["qc_pass"]:
        warn(f"figure {rec['figure']}", f"figure QC: {rec['issues']}", level="note")
print("figure preview ->", FIG / "nb03_figures_preview.docx")
""")

# =====================================================================================
md(r"""
## Run status

Writes the manifest (versions, GPU, configuration, library hashes) and lists every warning of this session. Ends with an error if any run failed, so an incomplete run never looks complete.
""")
code(r"""
import subprocess
def pkg(p):
    try: return md_.version(p)
    except Exception: return None
manifest = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "platform": platform.platform(),
            "gpu": GPU, "torch": torch.__version__, "cuda": torch.version.cuda, "lib_sha": LIB_SHA, "lib_version": L.LIB_VERSION,
            "packages": {p: pkg(p) for p in PINS}, "config": CFG, "nb01_manifest_ids_common": man01.get("ids_common_sha256"),
            "runs_ok": int((RUNINFO.status == "ok").sum()), "runs_planned": int(len(plan)),
            "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()}
L.atomic_json(manifest, OUT / "manifest.json")
errs = [w for w in WARNINGS if w["level"] == "error"]
for w in WARNINGS:
    print(f"  {w['level']:5s} [{w['where']}] {w['message'][:300]}")
left = int((~pd.Series([Path(p).exists() for p in plan.path])).sum())
print(f"\nMode: {'SMOKE TEST' if SMOKE_TEST else 'FULL RUN'} | {manifest['runs_ok']} runs ok of {len(plan)} planned | {left} not done | outputs in {OUT}")
if errs:
    raise RuntimeError(f"{len(errs)} step(s) failed (details in {OUT / 'run_warnings.json'}). Finished runs are saved; "
                       f"Run all again to retry the failed ones, or send run_warnings.json.")
if left:
    print(f"{left} planned runs are not finished yet (e.g. the session ended). Run all again to continue.")
else:
    print("No step failed." + (" Smoke test passed: set SMOKE_TEST = False and Run all for the full run." if SMOKE_TEST else ""))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU",
                                   "colab": {"machine_shape": "hm", "gpuType": "A100"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"nb03-{i:03d}"
    src = c["source"]
    c["source"] = [l for l in src.splitlines(keepends=True)]
OUTP.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUTP, len(cells), "cells")
