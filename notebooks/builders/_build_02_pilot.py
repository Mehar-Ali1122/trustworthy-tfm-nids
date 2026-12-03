"""Builds 02_pilot_tfm_limits.ipynb. Run: python build_nb.py <out_path>"""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# ---------------------------------------------------------------- header
md(r"""
# Notebook 02: Pilot of TabPFN and TabICL limits, cost and sanity checks (Colab A100)

**Purpose.** This notebook is a *pilot*, not an experiment for the paper. It answers five feasibility questions before the full protocol is pre-registered:

| Section | Question | Output (saved to Drive) |
|---|---|---|
| A | What class, row and feature limits do the installed checkpoints actually enforce? | `limits_probe.json` |
| B | What do fit, predict and peak memory cost as a function of context size *N*? | `runtime_grid.jsonl` |
| C | What does one SHAP explanation cost per model, and what will the full SHAP budget cost? | `shap_cost.jsonl` |
| D | Matched context-size learning curve (TabPFN, TabICL vs XGBoost, LightGBM on the *same* N rows) | `learning_curve.jsonl` |
| E | Context-label randomisation test (Adebayo et al. 2018 data-randomisation test, applied to in-context models) | `label_randomisation.jsonl` |
| F | Projected GPU-hours for the full design, computed only from the measured numbers above | `budget_projection.csv` |

**Rules.** Every number used later must come from the files this notebook writes. Accuracy numbers from Sections D and E are pilot numbers on a random split: they are for sizing the study (variance, seeds, feasible N), **not** for the paper.

**Markers used below.**
- `GUESS:` a value or assumption I could not verify from documentation and that you should check on first run.
- `DECISION:` a protocol choice that is yours to make; the default is a proposal.

**Verified limits (checked 2026-11-25 from package source and official docs; Section A re-checks them on your installed versions).**

| Model / checkpoint | Classes (native) | Training rows | Features | Source |
|---|---|---|---|---|
| TabPFN v2 | 10 (hard error above) | 10,000 (soft; `ignore_pretraining_limits=True` overrides) | 500 (soft) | `tabpfn==10.2.0` `inference_config.py`; docs.priorlabs.ai/models |
| TabPFN v2.5 / v2.6 | 10 | 100,000 (docs) / 50,000 (code docstring) | 2,000 | same |
| TabPFN-3 | 160 | 1,000,000 | 2,000 | docs.priorlabs.ai/models; TabPFN-3 report (arXiv 2605.13986) |
| TabPFN-3.5 (package default) | not stated in docs; 160 is the extension threshold the docs give; read from checkpoint in Section A | 1,000,000 | 20,000 (6,000 recommended) | docs.priorlabs.ai/models |
| TabICL v2 (`tabicl==2.2.0`, ckpt `tabicl-classifier-v2-20260212`) | `max_classes` from checkpoint (constructor default 10); above it, built-in hierarchical many-class mode, **no KV cache** | strong results reported for 300 to 100,000; up to ~500K with CPU/disk offload, "accuracy may degrade" | up to 2,000 | TabICL README and `classifier.py` |

Licences: TabPFN-2.5 and later weights are **non-commercial** and gated (login plus licence acceptance; academic use is fine). TabPFN v2 weights are Apache-2.0 with attribution. TabICL is BSD-3.

**Consequence for CIC-IDS2017.** The 15-label (or more, with Engelen's `- Attempted` labels) problem only breaks **TabPFN v2/v2.5/v2.6** and TabICL above its native `max_classes`. The proposed handling (Section 2, `DECISION`) is: (1) binary benign vs attack as the primary task, as the brief already frames the temporal split; (2) a fixed attack-family grouping (at most 10 classes) as the multiclass task for *every* model, so all models solve the same problem; (3) the fine-grained labels only as a secondary analysis with TabPFN-3.5 (native) and TabICL (hierarchical), and TabPFN v2 through `ManyClassClassifier` (ECOC, tabpfn-extensions) if v2 is kept at all.
""")

# ---------------------------------------------------------------- setup
md(r"""
## 0. Setup

Runtime: **GPU, A100**, High-RAM. Run all cells top to bottom. Every experiment cell is *resumable*: it skips any configuration whose result is already in the Drive JSONL file, so after a disconnection you just rerun.

`GUESS:` the pins below resolve together on Python 3.13 (checked with `pip install --dry-run` on 2026-11-25), but I could not test against Colab's preinstalled packages. Torch, NumPy and pandas are deliberately **not** pinned so Colab keeps its CUDA build; their versions are written to the environment manifest instead. If pip reports a conflict, paste it in the thread.
""")
code(r"""
%%capture pip_log
!pip install -q \
    "tabpfn==10.2.0" \
    "tabicl==2.2.0" \
    "tabpfn-extensions[many_class]==0.6.3" \
    "xgboost==3.4.1" \
    "lightgbm==4.7.0" \
    "shap==0.54.1" \
    "scikit-learn==1.9.1" \
    "skrub==0.10.1" \
    "nvidia-ml-py==13.615.71" \
    "psutil==7.2.2"
""")
code(r"""
print(pip_log.stdout[-3000:]); print(pip_log.stderr[-3000:])
# If this shows a dependency conflict: Runtime > Restart session, then rerun from the next cell.
""")
md(r"""
### Credentials for gated TabPFN weights

TabPFN-2.5 and later download only after you log in at ux.priorlabs.ai and accept the licence. Colab has no browser callback, so add two **Colab secrets** (key icon in the left bar) and give this notebook access:

- `TABPFN_TOKEN`: the API key shown at ux.priorlabs.ai after accepting the licence (the package reads this environment variable; verified in `tabpfn/browser_auth.py`).
- `HF_TOKEN`: a Hugging Face read token. `GUESS:` you may also need to accept the licence on the Hugging Face model page `Prior-Labs/tabpfn_3_5`; if the download fails with a gated-repo error, do that.

TabPFN v2 and TabICL need neither.
""")
code(r"""
import os
os.environ["TABPFN_NO_BROWSER"] = "1"          # fail loudly instead of hanging on a browser login
try:
    from google.colab import userdata
    for k in ("TABPFN_TOKEN", "HF_TOKEN"):
        try:
            v = userdata.get(k)
            if v: os.environ[k] = v
        except Exception as e:
            print(f"secret {k} not available: {type(e).__name__}")
except ImportError:
    print("Not on Colab: set TABPFN_TOKEN / HF_TOKEN in the environment yourself.")
print({k: ("set" if os.environ.get(k) else "MISSING") for k in ("TABPFN_TOKEN", "HF_TOKEN")})
""")
code(r"""
from google.colab import drive
drive.mount("/content/drive")
""")
code(r"""
# ============================ CONFIG ============================
from pathlib import Path

DRIVE_ROOT  = Path("/content/drive/MyDrive/IDS_FM_trust")   # same root as Notebook 01
RUN_NAME    = "pilot_02"                                     # bump to start a fresh results folder
OUT         = DRIVE_ROOT / "results" / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)

# Dataset key as cached by Notebook 01: cic2017_corrected (Engelen et al. 2021) or nf_unsw (NetFlow v3 UNSW-NB15)
DATASET     = "cic2017_corrected"
PILOT_SPLIT = "dedup"             # Notebook 01 split: random split after exact-duplicate removal
SPLIT_SEED  = 0                   # which Notebook 01 split file to use for the pilot
FEATURE_SET = "no_id"             # identifiers excluded ("with_id" is the leakage ablation, not used here)

SEEDS       = [0, 1, 2]           # pilot only; the paper uses >= 5 (brief section 6)
TEST_POOL   = 10_000              # fixed held-out rows used for all timing/accuracy in this pilot
CONTEXT_GRID = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
TIME_BUDGET_S = 900               # skip larger N for a model once one fit+predict exceeds this
MIN_PER_CLASS_IN_CONTEXT = 10     # DECISION: floor so rare families appear in every sampled context

# Fixed (untuned) tree configurations for the pilot. Tuning cost is projected in Section F.
XGB_PARAMS  = dict(n_estimators=500, learning_rate=0.1, max_depth=8, subsample=0.8,
                   colsample_bytree=0.8, tree_method="hist", device="cuda")
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, verbose=-1)

# Foundation-model ensemble sizes are fixed (not "auto") so cost is comparable across N.
TABPFN_N_EST = 8                  # DECISION
TABICL_N_EST = 8                  # TabICL default
print(OUT)
""")
code(r"""
import json, platform, shutil, subprocess, sys, time, random, gc, threading, warnings
from importlib.metadata import version, PackageNotFoundError
import numpy as np, pandas as pd, torch

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def pkg(v):
    try: return version(v)
    except PackageNotFoundError: return None

manifest = {
    "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "python": sys.version, "platform": platform.platform(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cuda": torch.version.cuda,
    "packages": {p: pkg(p) for p in ["torch","numpy","pandas","scikit-learn","tabpfn","tabicl",
                                     "tabpfn-extensions","xgboost","lightgbm","shap","skrub","pyarrow"]},
    "nvidia_smi": (subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
                   if shutil.which("nvidia-smi") else None),
    "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in dict(
        DATASET=DATASET, SEEDS=SEEDS, TEST_POOL=TEST_POOL, CONTEXT_GRID=CONTEXT_GRID,
        PILOT_SPLIT=PILOT_SPLIT, SPLIT_SEED=SPLIT_SEED, FEATURE_SET=FEATURE_SET, MIN_PER_CLASS_IN_CONTEXT=MIN_PER_CLASS_IN_CONTEXT,
        XGB_PARAMS=XGB_PARAMS, LGBM_PARAMS=LGBM_PARAMS,
        TABPFN_N_EST=TABPFN_N_EST, TABICL_N_EST=TABICL_N_EST).items()},
}
(OUT / "env_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
assert torch.cuda.is_available(), "No GPU: switch the runtime to A100."
print(json.dumps(manifest["packages"], indent=1)); print(manifest["nvidia_smi"])
""")

# ---------------------------------------------------------------- utilities
md(r"""
### Utilities: resumable result logging and memory measurement

GPU memory is measured two ways, because XGBoost allocates outside PyTorch:
- `torch_peak_gb`: `torch.cuda.max_memory_allocated` (exact for TabPFN/TabICL tensors; excludes the CUDA context).
- `nvml_peak_gb`: device-wide used memory sampled every 50 ms with NVML, minus the idle baseline (covers XGBoost; may miss spikes shorter than 50 ms).

Host memory: process RSS peak, sampled the same way (relevant for TabICL CPU offload and LightGBM).
""")
code(r"""
import psutil, pynvml
pynvml.nvmlInit(); _H = pynvml.nvmlDeviceGetHandleByIndex(0)

def _nvml_used_gb(): return pynvml.nvmlDeviceGetMemoryInfo(_H).used / 1e9

class MemSampler:
    def __init__(self, dt=0.05): self.dt, self.gpu, self.rss, self._stop = dt, 0.0, 0.0, threading.Event()
    def _run(self):
        p = psutil.Process()
        while not self._stop.is_set():
            self.gpu = max(self.gpu, _nvml_used_gb()); self.rss = max(self.rss, p.memory_info().rss / 1e9)
            time.sleep(self.dt)
    def __enter__(self):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        self.base = _nvml_used_gb(); self.t = threading.Thread(target=self._run, daemon=True); self.t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self.t.join()
        self.torch_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        self.nvml_peak_gb = max(0.0, self.gpu - self.base); self.rss_peak_gb = self.rss

def done_keys(path, keys):
    if not Path(path).exists(): return set()
    out = set()
    with open(path) as f:
        for line in f:
            r = json.loads(line); out.add(tuple(r.get(k) for k in keys))
    return out

def log(path, rec):
    rec = {**rec, "logged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(path, "a") as f: f.write(json.dumps(rec, default=float) + "\n")

def sync(): torch.cuda.synchronize()
""")

# ---------------------------------------------------------------- data
md(r"""
## 1. Data (from Notebook 01)

This notebook does **not** reimplement loading, deduplication or label mapping. It reads what Notebook 01 (data and leakage audit) writes to Drive:

- `cache/<key>.parquet`: all rows, no preprocessing fitted; identifiers renamed `id_*`; meta columns `__y_fine`, `__y_family`, `__y_bin` (1 = attack), `__ts`, `__period`.
- `cache/<key>.spec.json` → `ids_common.DatasetSpec(...).feature_set("no_id")`: the feature list without identifiers.
- `nb01/splits/<key>/<split>/seed<k>.parquet`: columns `row` (row position in the cached parquet) and `part` (0 train, 1 calibration, 2 test). The `dedup` split already removes exact duplicates.

Attack families come from Notebook 01's `ic.cic_family`: Benign, DoS, DDoS, PortScan, BruteForce, WebAttack, Bot, Infiltration, Heartbleed, Attempted. That is **10 classes**, exactly at the TabPFN v2 and (probably) TabICL native limit, so the family task runs natively on every model. Engelen's `- Attempted` flows are family `Attempted` and `__y_bin = 0` by Notebook 01's default (`GUESS` there; `DECISION` for you: alternatives are drop, or count as attack).

The pilot uses the train part as the context pool and a fixed stratified 10,000-row sample of the test part as the test pool. That is enough for cost measurement; temporal and cross-dataset splits come in the main notebooks.

Rare families (Heartbleed and Infiltration have tens of flows in CIC-IDS2017) cannot support per-class conformal coverage or stable per-class recall at any N; this is a statistical limit of the data, not only a model limit, and a reason the fine labels are a secondary analysis at most.
""")
code(r"""
sys.path.insert(0, str(DRIVE_ROOT / "code"))
import ids_common as ic

df = pd.read_parquet(DRIVE_ROOT / "cache" / f"{DATASET}.parquet")
with open(DRIVE_ROOT / "cache" / f"{DATASET}.spec.json") as f:
    spec = ic.DatasetSpec(**json.load(f))
feat_cols = list(spec.feature_set(FEATURE_SET))
assert not any(c.startswith("id_") for c in feat_cols), "identifier leaked into the no_id feature set"
if "__row" in df.columns:   # split files index rows by __row; this notebook indexes by position
    assert (df["__row"].to_numpy() == np.arange(len(df))).all(), "__row is not the row position; remap before use"
for c in ("__y_fine", "__y_family", "__y_bin"):
    assert c in df.columns, f"Notebook 01 contract changed: missing {c}"

split = pd.read_parquet(DRIVE_ROOT / "nb01" / "splits" / DATASET / PILOT_SPLIT / f"seed{SPLIT_SEED}.parquet")
train_rows = split.loc[split.part == 0, "row"].to_numpy()
test_rows_all = split.loc[split.part == 2, "row"].to_numpy()
assert len(np.intersect1d(train_rows, test_rows_all)) == 0, "train/test overlap in split file"
print(f"{DATASET}: {len(df):,} cached rows | train {len(train_rows):,} | test {len(test_rows_all):,} | features {len(feat_cols)}")
print(df.iloc[train_rows]["__y_family"].value_counts().to_string())
""")
code(r"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

X_all = df[feat_cols].astype(np.float32).replace([np.inf, -np.inf], np.nan).to_numpy()
TASKS = {"binary": df["__y_bin"].astype(int).to_numpy(),
         "family": df["__y_family"].astype(str).to_numpy(),
         "fine":   df["__y_fine"].astype(str).to_numpy()}
ENC = {t: LabelEncoder().fit(y) for t, y in TASKS.items()}
Y = {t: ENC[t].transform(y) for t, y in TASKS.items()}
print({t: len(e.classes_) for t, e in ENC.items()}, "classes per task")

# Fixed test pool: stratified on family, from the split's test part only.
fam_te = Y["family"][test_rows_all]
keep = np.isin(fam_te, np.where(np.bincount(fam_te) >= 2)[0])     # stratify needs >= 2 per class
te_pool, _ = train_test_split(test_rows_all[keep], train_size=min(TEST_POOL, keep.sum() - 1),
                              stratify=fam_te[keep], random_state=12345)
tr_pool = train_rows
print(f"context pool {len(tr_pool):,} | test pool {len(te_pool):,}")

def sample_context(n, task, seed, pool=None):
    # Stratified-by-order sample of n rows with a per-class floor; nested across n for a fixed seed.
    pool = tr_pool if pool is None else pool
    rng = np.random.default_rng(seed)
    y = Y[task][pool]; perm = rng.permutation(len(pool))
    floor = np.concatenate([perm[y[perm] == c][:MIN_PER_CLASS_IN_CONTEXT] for c in np.unique(y)])
    rest = perm[~np.isin(perm, floor)]
    take = np.concatenate([floor, rest[: max(0, n - len(floor))]])[:n]
    return pool[take]
""")

# ---------------------------------------------------------------- models
md(r"""
## 2. Model factory

All models get the same raw numeric features. Trees handle NaN natively; TabPFN and TabICL do their own internal preprocessing, which is part of the model as distributed and is therefore *not* replaced. Fold-dependent preprocessing outside the models is deliberately absent, so nothing can leak from test to context.

`fit_mode="fit_with_cache"` (TabPFN) and `kv_cache=True` (TabICL) are used wherever SHAP or repeated `predict` calls follow, because otherwise every call re-encodes the whole context. TabICL refuses the KV cache when the number of classes exceeds its native `max_classes` (verified in `tabicl/_sklearn/classifier.py`), so the factory turns it off in that case and the cost shows up in Section C.
""")
code(r"""
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabicl import TabICLClassifier
from tabpfn_extensions.many_class import ManyClassClassifier

MODELS = ["xgboost", "lightgbm", "tabpfn_v2", "tabpfn_v3_5", "tabicl_v2"]

def make_model(name, seed, n_classes, cache=False, n_ctx=None):
    if name == "xgboost":
        obj = "binary:logistic" if n_classes == 2 else "multi:softprob"
        return XGBClassifier(**XGB_PARAMS, objective=obj, random_state=seed)
    if name == "lightgbm":
        return LGBMClassifier(**LGBM_PARAMS, random_state=seed)
    if name in ("tabpfn_v2", "tabpfn_v3_5"):
        ver = ModelVersion.V2 if name == "tabpfn_v2" else ModelVersion.V3_5
        base = TabPFNClassifier.create_default_for_version(
            ver, n_estimators=TABPFN_N_EST, auto_scale_n_estimators=False, device="cuda",
            random_state=seed, fit_mode="fit_with_cache" if cache else "fit_preprocessors",
            ignore_pretraining_limits=True)          # we want to *measure* behaviour beyond soft limits
        if name == "tabpfn_v2" and n_classes > 10:
            return ManyClassClassifier(estimator=base, random_state=seed)   # ECOC wrapper
        return base
    if name == "tabicl_v2":
        native = 10   # GUESS: checkpoint value; Section A reads model_.max_classes and overwrites TABICL_MAX
        use_kv = cache and n_classes <= globals().get("TABICL_MAX", native)
        return TabICLClassifier(n_estimators=TABICL_N_EST, kv_cache=use_kv, random_state=seed,
                                device="cuda", checkpoint_version="tabicl-classifier-v2-20260212.ckpt")
    raise ValueError(name)
""")

# ---------------------------------------------------------------- A
md(r"""
## A. Limit probe (re-verifies the documentation on the installed versions)

Fits each foundation model on a small synthetic problem with K classes and records whether it runs, raises, or switches to a many-class mode, plus the limits the loaded checkpoint declares. Synthetic data is used so the probe does not depend on CIC-IDS2017 class counts.
""")
code(r"""
from sklearn.datasets import make_classification
probe = {}
for K in [2, 10, 11, 15, 25, 161]:
    Xs, ys = make_classification(n_samples=max(2000, 20*K), n_features=20, n_informative=15,
                                 n_classes=K, n_clusters_per_class=1, random_state=0)
    for name in ["tabpfn_v2", "tabpfn_v3_5", "tabicl_v2"]:
        key = f"{name}|K={K}"
        try:
            # raw estimator, no wrapper, to see the native behaviour
            if name.startswith("tabpfn"):
                ver = ModelVersion.V2 if name == "tabpfn_v2" else ModelVersion.V3_5
                m = TabPFNClassifier.create_default_for_version(ver, n_estimators=2, device="cuda")
            else:
                m = TabICLClassifier(n_estimators=2, device="cuda", verbose=False)
            m.fit(Xs[:1500], ys[:1500]); p = m.predict_proba(Xs[1500:1600])
            rec = {"status": "ok", "proba_shape": list(p.shape)}
            if name.startswith("tabpfn"):
                ic = m.inference_config_
                rec.update(MAX_NUMBER_OF_CLASSES=ic.MAX_NUMBER_OF_CLASSES,
                           MAX_NUMBER_OF_SAMPLES=ic.MAX_NUMBER_OF_SAMPLES,
                           MAX_NUMBER_OF_FEATURES=ic.MAX_NUMBER_OF_FEATURES)
            else:
                rec.update(max_classes=int(m.model_.max_classes))
        except Exception as e:
            rec = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        probe[key] = rec; print(key, rec)
        del m; gc.collect(); torch.cuda.empty_cache()

(OUT / "limits_probe.json").write_text(json.dumps(probe, indent=2))
tabicl_recs = [v for k, v in probe.items() if k.startswith("tabicl") and "max_classes" in v]
TABICL_MAX = tabicl_recs[0]["max_classes"] if tabicl_recs else 10
print("TabICL native max_classes =", TABICL_MAX)
""")

# ---------------------------------------------------------------- B
md(r"""
## B. Runtime and memory grid

For each model, task and context size N: fit on N rows, predict the fixed 10,000-row test pool, record wall time (CUDA-synchronised), peak GPU and host memory, and OOM. One untimed warm-up fit per model loads the checkpoint first, so checkpoint download and CUDA initialisation are excluded and reported separately.

Because TabPFN and TabICL do their real work at `predict` time, compare **fit + predict**, not fit alone. TabPFN v2 is run past its 10,000-row soft limit with `ignore_pretraining_limits=True` to measure cost only; whether its accuracy holds there is a separate question (Section D).

Stopping rule: once a configuration OOMs or exceeds `TIME_BUDGET_S`, larger N for that model and task are skipped and logged as `skipped_after_failure`.
""")
code(r"""
RT = OUT / "runtime_grid.jsonl"
done = done_keys(RT, ["model", "task", "n_ctx", "rep"])
REPS = [0, 1]          # two timing repetitions with the same seed: the spread is timing noise, not model variance
Xte = X_all[te_pool]

def run_one(name, task, n, seed, cache=False):
    ids = sample_context(n, task, seed); Xc = X_all[ids]
    cls, yc = np.unique(Y[task][ids], return_inverse=True)   # contiguous labels (XGBoost needs 0..K-1)
    m = make_model(name, seed, len(cls), cache=cache, n_ctx=n)
    m.global_classes_ = cls                                   # global label ids of the model's columns
    with MemSampler() as ms:
        sync(); t0 = time.perf_counter(); m.fit(Xc, yc); sync(); t1 = time.perf_counter()
        p = m.predict_proba(Xte); sync(); t2 = time.perf_counter()
    return m, p, dict(fit_s=t1-t0, predict_s=t2-t1, total_s=t2-t0, torch_peak_gb=ms.torch_peak_gb,
                      nvml_peak_gb=ms.nvml_peak_gb, rss_peak_gb=ms.rss_peak_gb,
                      n_classes_ctx=int(len(cls)), n_features=int(Xc.shape[1]))

for name in MODELS:
    # warm-up (checkpoint load) timed separately
    t0 = time.perf_counter()
    try: run_one(name, "binary", 1000, 0)
    except Exception as e: print("warm-up failed", name, e)
    log(OUT / "warmup.jsonl", {"model": name, "warmup_s": time.perf_counter() - t0})
    for task in ["binary", "family"]:
        failed = False
        for n in CONTEXT_GRID:
            for rep in REPS:
                if (name, task, n, rep) in done: continue
                base = {"model": name, "task": task, "n_ctx": n, "rep": rep, "seed": SEEDS[0], "dataset": DATASET, "split": PILOT_SPLIT}
                if failed:
                    log(RT, {**base, "status": "skipped_after_failure"}); continue
                if n > len(tr_pool):
                    log(RT, {**base, "status": "n_exceeds_pool"}); continue
                try:
                    _, _, rec = run_one(name, task, n, SEEDS[0])
                    log(RT, {**base, "status": "ok", **rec}); print(name, task, n, rep, f"{rec['total_s']:.1f}s", f"{rec['nvml_peak_gb']:.1f}GB")
                    if rec["total_s"] > TIME_BUDGET_S: failed = True
                except torch.cuda.OutOfMemoryError as e:
                    log(RT, {**base, "status": "oom", "error": str(e)[:300]}); failed = True
                except Exception as e:
                    log(RT, {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"})
                    failed = "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower()
                gc.collect(); torch.cuda.empty_cache()
""")
code(r"""
rt = pd.read_json(RT, lines=True)
ok = rt[rt.status == "ok"]
print(ok.groupby(["model","task","n_ctx"])[["fit_s","predict_s","total_s","nvml_peak_gb","torch_peak_gb","rss_peak_gb"]]
        .median().round(2).to_string())
print(rt[rt.status != "ok"][["model","task","n_ctx","status"]].drop_duplicates().to_string())
""")

# ---------------------------------------------------------------- C
md(r"""
## C. SHAP cost

To keep attributions comparable across models, every model is explained with the **same model-agnostic explainer**: `shap.PermutationExplainer` on the attack probability (binary task), with an independent masker over a fixed background of 100 context rows and `max_evals = 2·F + 1` (one antithetic permutation per row, the explainer's minimum). Tree models are additionally explained with exact TreeSHAP as a reference for time and for agreement with the permutation estimate.

The cell measures seconds per explained row at two context sizes, then extrapolates. `GUESS:` that cost is roughly linear in the number of explained rows (true for the permutation explainer, which evaluates each row independently in batches).
""")
code(r"""
import shap
SH = OUT / "shap_cost.jsonl"
done = done_keys(SH, ["model", "n_ctx", "explainer"])
N_EXPLAIN, N_BG = 50, 100

def proba_attack(m):
    return lambda X: m.predict_proba(X)[:, 1]

for name in MODELS:
    for n in [5_000, 20_000]:
        if n > len(tr_pool): continue
        ids = sample_context(n, "binary", SEEDS[0]); Xc, yc = X_all[ids], Y["binary"][ids]
        bg = shap.utils.sample(Xc, N_BG, random_state=0)
        Xe = X_all[te_pool[:N_EXPLAIN]]
        try:
            m = make_model(name, SEEDS[0], 2, cache=True); m.fit(Xc, yc)
        except Exception as e:
            log(SH, {"model": name, "n_ctx": n, "explainer": "permutation", "status": "fit_error", "error": str(e)[:300]}); continue
        F = Xc.shape[1]
        for expl_name in (["permutation", "tree"] if name in ("xgboost", "lightgbm") else ["permutation"]):
            if (name, n, expl_name) in done: continue
            try:
                with MemSampler() as ms:
                    sync(); t0 = time.perf_counter()
                    if expl_name == "tree":
                        sv = shap.TreeExplainer(m)(Xe)
                    else:
                        ex = shap.PermutationExplainer(proba_attack(m), shap.maskers.Independent(bg, max_samples=N_BG))
                        sv = ex(Xe, max_evals=2 * F + 1, silent=True)
                    sync(); dt = time.perf_counter() - t0
                np.save(OUT / f"shap_{name}_{expl_name}_n{n}.npy", np.asarray(sv.values))
                log(SH, {"model": name, "n_ctx": n, "explainer": expl_name, "status": "ok", "n_explain": N_EXPLAIN,
                         "n_features": F, "seconds": dt, "s_per_row": dt / N_EXPLAIN,
                         "nvml_peak_gb": ms.nvml_peak_gb, "model_calls_per_row_approx": (2 * F + 1) * N_BG})
                print(name, n, expl_name, f"{dt / N_EXPLAIN:.2f} s/row")
            except Exception as e:
                log(SH, {"model": name, "n_ctx": n, "explainer": expl_name, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        del m; gc.collect(); torch.cuda.empty_cache()
""")
code(r"""
sh = pd.read_json(SH, lines=True); print(sh[sh.status == "ok"][["model","n_ctx","explainer","s_per_row","nvml_peak_gb"]].to_string())
""")

# ---------------------------------------------------------------- D
md(r"""
## D. Matched context-size learning curve

### Protocol proposal (for the pre-registration)

1. **Matched N.** For each seed s and size N, draw one stratified context `C(s, N)` (with the per-class floor) from the *training side of the split*. Contexts are **nested**: `C(s, N₁) ⊂ C(s, N₂)` for N₁ < N₂, so differences along the curve are not sampling noise. Every model sees exactly the rows in `C(s, N)`: trees are trained on them, TabPFN and TabICL use them as context.
2. **Tree tuning inside N.** In the full study, trees are tuned only on `C(s, N)` (inner 3-fold CV, fixed trial budget, e.g. 50 Optuna trials; DECISION), because tuning on more data than the foundation models see would break the match. This pilot uses fixed tree configs and estimates tuning cost in Section F.
3. **Two curves, both reported.** (a) the matched curve up to the largest N every model can handle; (b) each model at its **best feasible N** (trees on the full training split; TabPFN-3.5 up to its measured feasible N; TabPFN v2 at 10k or with subsampled-context ensembling; TabICL with offload). Curve (a) answers "is the model better per example?"; curve (b) answers the deployment question and is what García et al.-style comparisons implicitly report.
4. **Beyond context.** When the split exceeds a model's feasible N, the default is one stratified random context per seed (DECISION). The alternative, an ensemble of K independent subsampled contexts with averaged probabilities, costs K times more and changes calibration, so it would be a separate named variant.
5. **Same test set** for all N and models within a seed; metrics macro-F1, PR-AUC (attack), ECE (15 equal-mass bins), Brier, NLL; seeds ≥ 5 with paired comparisons.

This pilot runs a reduced version (random split, 3 seeds, N up to 50k) to measure seed variance and where each curve flattens.
""")
code(r"""
from sklearn.metrics import f1_score, average_precision_score, brier_score_loss, log_loss

def ece_equal_mass(y, p, bins=15):
    conf = p.max(1); pred = p.argmax(1); acc = (pred == y).astype(float)
    order = np.argsort(conf); chunks = np.array_split(order, bins)
    return float(sum(len(c) / len(y) * abs(acc[c].mean() - conf[c].mean()) for c in chunks if len(c)))

def metrics(task, y, p, classes_in_ctx):
    full = np.zeros((len(y), len(ENC[task].classes_)), dtype=float)
    full[:, classes_in_ctx] = p                       # map model columns back to the global label space
    full = np.clip(full, 1e-12, 1); full /= full.sum(1, keepdims=True)
    out = {"macro_f1": f1_score(y, full.argmax(1), average="macro"), "ece": ece_equal_mass(y, full),
           "nll": log_loss(y, full, labels=np.arange(full.shape[1]))}
    if task == "binary":
        out["pr_auc_attack"] = average_precision_score(y, full[:, 1]); out["brier"] = brier_score_loss(y, full[:, 1])
    else:
        out["brier"] = float(np.mean(np.sum((full - np.eye(full.shape[1])[y]) ** 2, 1)))
    return out

LC = OUT / "learning_curve.jsonl"
done = done_keys(LC, ["model", "task", "n_ctx", "seed"])
LC_GRID = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
for seed in SEEDS:
    set_seed(seed)
    for task in ["binary", "family"]:
        for n in LC_GRID:
            for name in MODELS:
                if (name, task, n, seed) in done: continue
                base = {"model": name, "task": task, "n_ctx": n, "seed": seed, "dataset": DATASET, "split": PILOT_SPLIT}
                if n > len(tr_pool):
                    log(LC, {**base, "status": "n_exceeds_pool"}); continue
                try:
                    m, p, rec = run_one(name, task, n, seed)
                    cls = m.global_classes_[np.asarray(m.classes_).astype(int)]
                    log(LC, {**base, "status": "ok", **rec, **metrics(task, Y[task][te_pool], p, cls)})
                except Exception as e:
                    log(LC, {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"})
                gc.collect(); torch.cuda.empty_cache()
""")
code(r"""
lc = pd.read_json(LC, lines=True); lc = lc[lc.status == "ok"]
summ = lc.groupby(["task","model","n_ctx"])[["macro_f1","pr_auc_attack","ece","nll","total_s"]].agg(["mean","std"]).round(4)
print(summ.to_string())
summ.to_csv(OUT / "learning_curve_summary.csv")
""")

# ---------------------------------------------------------------- E
md(r"""
## E. Context-label randomisation test

**Framing.** This is the *data-randomisation test* of Adebayo et al. (2018, NeurIPS, "Sanity Checks for Saliency Maps"): permute training labels, retrain, and check that explanations change. For an in-context learner the context *is* the training set, so the test needs no retraining: we permute the labels in the context and recompute attributions. We present it as an instantiation of Adebayo's test for in-context tabular models, not as a new method.

**Design.**
- Permutation fraction p ∈ {0, 0.25, 0.5, 0.75, 1.0}: a random fraction p of context rows have their labels permuted among themselves (class marginals preserved). This gives a dose-response curve rather than one point.
- **Null baseline:** p = 0 with an *independently resampled* true-label context of the same size. Attribution similarity between two true-label contexts is the ceiling against which the randomised similarity is judged (TabPFN/TabICL attributions vary with the sampled context; see the project's novelty note on Demirkiran 2026).
- **Parity reference:** XGBoost retrained on the same permuted labels, explained with TreeSHAP, shows what a model that does learn from labels looks like under the same test.
- Similarity to the p = 0 reference: Spearman rank correlation of per-row attributions (median over explained rows), Spearman of global mean |SHAP|, and top-10 feature overlap. Also report the change in predictions (macro-F1 on the test pool), to confirm the permutation actually destroys label information.
- **Expected pass:** similarity falls towards the level of an unrelated ranking as p → 1, well below the null baseline. **Fail:** attributions at p = 1 remain about as similar as the null baseline, meaning the explanations track the features' marginal structure rather than the learned label relationship.

Thresholds for pass/fail are a pre-registration item (DECISION). This pilot uses N = 5,000, 50 explained rows and 2 seeds to measure cost and noise.
""")
code(r"""
from scipy.stats import spearmanr
LR = OUT / "label_randomisation.jsonl"
done = done_keys(LR, ["model", "seed", "p", "variant"])
P_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
N_LR, N_EXPLAIN_LR = 5_000, 50
Xe = X_all[te_pool[:N_EXPLAIN_LR]]

def permute_fraction(y, p, rng):
    y = y.copy(); k = int(round(p * len(y)))
    if k > 1:
        sel = rng.choice(len(y), size=k, replace=False); y[sel] = y[rng.permutation(sel)]
    return y

def explain(name, Xc, yc, seed):
    m = make_model(name, seed, 2, cache=True); m.fit(Xc, yc)
    if name == "xgboost":
        sv = shap.TreeExplainer(m)(Xe).values
    else:
        bg = shap.utils.sample(Xc, N_BG, random_state=0)
        sv = shap.PermutationExplainer(proba_attack(m), shap.maskers.Independent(bg, max_samples=N_BG))(
            Xe, max_evals=2 * Xc.shape[1] + 1, silent=True).values
    p_te = m.predict_proba(X_all[te_pool])
    f1 = f1_score(Y["binary"][te_pool], np.asarray(m.classes_)[p_te.argmax(1)], average="macro")
    del m; gc.collect(); torch.cuda.empty_cache()
    return np.asarray(sv), f1

def similarity(a, b):
    row = np.nanmedian([spearmanr(a[i], b[i]).statistic for i in range(len(a))])
    ga, gb = np.abs(a).mean(0), np.abs(b).mean(0)
    top = len(set(np.argsort(-ga)[:10]) & set(np.argsort(-gb)[:10])) / 10
    return {"rowwise_spearman_median": float(row), "global_spearman": float(spearmanr(ga, gb).statistic), "top10_overlap": top}

for name in ["xgboost", "tabpfn_v3_5", "tabicl_v2", "tabpfn_v2"]:
    for seed in SEEDS[:2]:
        rng = np.random.default_rng(seed)
        ids = sample_context(N_LR, "binary", seed); Xc, yc = X_all[ids], Y["binary"][ids]
        t0 = time.perf_counter(); ref, f1_ref = explain(name, Xc, yc, seed); t_ref = time.perf_counter() - t0
        np.save(OUT / f"lr_{name}_s{seed}_ref.npy", ref)
        # null baseline: independent true-label context (different sampling seed)
        if (name, seed, 0.0, "null_resample") not in done:
            ids2 = sample_context(N_LR, "binary", 10_000 + seed)
            sv2, f1_2 = explain(name, X_all[ids2], Y["binary"][ids2], seed)
            log(LR, {"model": name, "seed": seed, "p": 0.0, "variant": "null_resample", "macro_f1": f1_2,
                     "macro_f1_ref": f1_ref, "seconds_ref": t_ref, **similarity(ref, sv2)})
        for p in P_GRID[1:]:
            if (name, seed, p, "permuted") in done: continue
            svp, f1p = explain(name, Xc, permute_fraction(yc, p, rng), seed)
            np.save(OUT / f"lr_{name}_s{seed}_p{p}.npy", svp)
            log(LR, {"model": name, "seed": seed, "p": p, "variant": "permuted", "macro_f1": f1p,
                     "macro_f1_ref": f1_ref, **similarity(ref, svp)})
            print(name, seed, p, f"F1 {f1p:.3f}")
""")
code(r"""
lr = pd.read_json(LR, lines=True)
print(lr.groupby(["model","variant","p"])[["macro_f1","rowwise_spearman_median","global_spearman","top10_overlap"]]
        .mean().round(3).to_string())
""")

# ---------------------------------------------------------------- F
md(r"""
## F. Budget projection for the full study

Arithmetic on the measured medians only. Edit the design dictionary to match the pre-registered design; nothing here is an empirical result. Configurations that failed in Section B are reported as infeasible rather than extrapolated.
""")
code(r"""
DESIGN = dict(                               # DECISION: fill in from the agreed scope
    datasets=4,                              # CIC-IDS2017 original + corrected, NetFlow v3 UNSW-NB15, ToN-IoT, CSE-CIC-IDS2018 (scope doc)
    splits=4,                                # random, dedup, temporal, cross-dataset
    seeds=5,
    tasks=2,                                 # binary, family
    n_ctx=[10_000, 50_000],                  # matched points to run in full
    shap_rows=1_000,                         # explained rows per (dataset, split, seed, model)
    tree_tuning_trials=50,
)
rt = pd.read_json(OUT / "runtime_grid.jsonl", lines=True); rt_ok = rt[rt.status == "ok"]
sh = pd.read_json(OUT / "shap_cost.jsonl", lines=True); sh_ok = sh[(sh.status == "ok") & (sh.explainer == "permutation")]
rows = []
for name in MODELS:
    for n in DESIGN["n_ctx"]:
        for task in ["binary", "family"]:
            r = rt_ok[(rt_ok.model == name) & (rt_ok.n_ctx == n) & (rt_ok.task == task)]
            if r.empty: rows.append({"model": name, "n_ctx": n, "task": task, "feasible": False}); continue
            per_run = r.total_s.median()
            runs = DESIGN["datasets"] * DESIGN["splits"] * DESIGN["seeds"]
            tune = DESIGN["tree_tuning_trials"] * 3 if name in ("xgboost", "lightgbm") else 1   # 3-fold inner CV
            rows.append({"model": name, "n_ctx": n, "task": task, "feasible": True, "s_per_run": per_run,
                         "gpu_h_train_eval": per_run * runs * tune / 3600})
    s = sh_ok[sh_ok.model == name]
    if not s.empty:
        rows.append({"model": name, "task": "shap", "feasible": True, "s_per_row": s.s_per_row.max(),
                     "gpu_h_shap": s.s_per_row.max() * DESIGN["shap_rows"] * DESIGN["datasets"] * DESIGN["splits"] * DESIGN["seeds"] / 3600})
proj = pd.DataFrame(rows); proj.to_csv(OUT / "budget_projection.csv", index=False)
print(proj.round(2).to_string())
print("\nTotal projected GPU-hours:", round(proj.filter(like="gpu_h").sum().sum(), 1))
""")
md(r"""
## What to send back after running

Please share (or let the next thread read from Drive): `env_manifest.json`, `limits_probe.json`, `runtime_grid.jsonl`, `shap_cost.jsonl`, `learning_curve_summary.csv`, `label_randomisation.jsonl` and `budget_projection.csv`. From these we fix, in the pre-registration: the TabPFN version(s) to keep, the matched N grid, the number of seeds, the SHAP row budget, and the pass/fail thresholds for Section E.

**References used in this notebook (verified in the project literature notes).** Adebayo et al., "Sanity Checks for Saliency Maps", NeurIPS 2018 (arXiv 1810.03292). Engelen, Rimmer and Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", IEEE S&P Workshops (WTMC) 2021. TabPFN-3 technical report, arXiv 2605.13986 (preprint). TabICLv2, arXiv 2602.11139 (ICML 2026 per the authors' README).
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU",
      "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("cells:", len(cells))
