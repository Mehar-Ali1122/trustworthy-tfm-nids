"""Builds 07_second_training_size.ipynb from Notebook 03's own cells (so the models, samples and seeds are identical),
restricted to the matched regime at additional context sizes, plus a learning-curve analysis with paired bootstrap tests.
Usage: python _build_07_second_training_size.py <_build_03_model_comparison.py> <nb03_lib.py> <nb06_lib.py> <out.ipynb>"""
import json, subprocess, sys, tempfile
from pathlib import Path

B03, LIB03, LIB06, OUTP = map(Path, sys.argv[1:5])
with tempfile.TemporaryDirectory() as td:
    subprocess.check_call([sys.executable, str(B03), str(LIB03), f"{td}/nb03.ipynb"], stdout=subprocess.DEVNULL)
    src = json.load(open(f"{td}/nb03.ipynb"))["cells"]
S = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in src]
T = [c["cell_type"] for c in src]

def find(fragment, start=0):
    hits = [i for i in range(start, len(S)) if fragment in S[i]]
    assert hits, f"cell not found: {fragment!r}"
    return hits[0]

def patch(s, old, new, count=1):
    assert s.count(old) == count, f"expected {count} occurrence(s) of {old!r}, found {s.count(old)}"
    return s.replace(old, new)

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
def take(i, s=None):
    (code if T[i] == "code" else md)(S[i] if s is None else s)

# =====================================================================================
md(r"""
# Notebook 07: Second matched training size (learning curve)

**Project:** Trustworthy tabular foundation models for network intrusion detection (target: *Computers & Security*).

Notebook 03 compared the foundation models with tuned trees at **one** matched training size (10,000 rows). A single size cannot show whether the foundation models' advantage over trees at equal data (or their gap to full-data trees) is a property of the models or of that particular size. This notebook adds **1,000 and 50,000 rows** and builds the learning curve 1k → 10k → 50k, with the full-data trees of Notebook 03 as the ceiling.

**What is identical to Notebook 03.** The cells that load the data, draw the evaluation and calibration samples, draw the contexts, tune and train the models and save the predictions are **copied verbatim from Notebook 03** (this notebook is generated from Notebook 03's builder). Hence, for every dataset and seed, the evaluation rows and weights are the same as in Notebook 03 (checked in section 8), so the new runs are paired with Notebook 03's 10k and full-data runs. `nb03_lib.py` is **not** rewritten; its hash is checked against the version that produced the frozen results.

**What differs.** Deduplicated split, binary task, all features without identifiers, 5 seeds; matched regime only (XGBoost, LightGBM, TabPFN, TabICL on the same N rows); contexts of N = 1,000, 10,000 (identical rows to Notebook 03's, re-run on this GPU) and 50,000 (each drawn with its own seed key, as Notebook 03 would have drawn them). Optional, off by default: the attack-family task (`RUN_FAMILY`) and the cross-network predictions (`RUN_CROSS`). Outputs go to `nb07_sizes/` (Notebook 03's `nb03_fast/` is only read).

**Analysis (section 9, CPU).** Mean ± SD per size; paired two-level bootstrap (seeds and evaluation rows within family, as Notebook 06) for (a) foundation model − best tree at the same N, and (b) foundation model at N − best full-data tree; Holm correction over each family. Figure 1: learning curves.

**How to run (Colab)**
1. **GPU: A100** (the L4 used by Notebook 03 is not available). Foundation-model outputs differ slightly between GPU types, so this notebook **re-runs the 10k size on the A100** as well: the learning curve 1k → 10k → 50k then comes from one GPU, and the comparison of the A100 10k runs with Notebook 03's L4 10k runs (section 8, Table 3) measures the GPU effect directly. Runtime: section 4 prints a projection from Notebook 03's measured L4 times (an A100 is usually faster); the scaling with context size is a guess (linear). If Colab disconnects, *Run all* again: finished runs are skipped.
2. Secrets `TABPFN_TOKEN` and `HF_TOKEN` as in Notebook 03.
3. **Smoke test:** keep `SMOKE_TEST = True` and *Run all* (2 datasets, 2 seeds, contexts of 500 and 2,000 rows, tiny samples; it ends with "No step failed").
4. **Full run:** set `SMOKE_TEST = False` and *Run all*.
""")
# 0. pins + credentials (verbatim)
i_pins = find("PINS = {")
take(i_pins - 1); take(i_pins)
i_cred = find("TABPFN_NO_BROWSER")
take(i_cred - 1); take(i_cred)

# 1. configuration (Notebook 03's cell, patched)
i_cfg = find("SMOKE_TEST = False    # False: FULL run")
cfg = S[i_cfg]
cfg = patch(cfg, 'SMOKE_TEST = False    # False: FULL run (outputs in nb03/). The smoke test passed on Colab on 2026-11-28.\n'
                 '                      # True: every step on tiny samples of the REAL split files (outputs in nb03_smoke/).',
            'SMOKE_TEST = True     # True: 2 datasets, 2 seeds, tiny samples of the REAL split files (outputs in nb07_smoke/).\n'
            '                      # False: FULL run (outputs in nb07_sizes/).')
cfg = patch(cfg, 'OUT = ROOT / ("nb03_smoke" if SMOKE_TEST else "nb03_fast")   # "fast" protocol (2026-11-28); the older partial nb03/ is left untouched',
            'OUT = ROOT / ("nb07_smoke" if SMOKE_TEST else "nb07_sizes")\n'
            'NB03 = ROOT / "nb03_fast"   # Notebook 03 full run: read only (10k and full-data runs, run times, evaluation rows)')
cfg = patch(cfg, 'SETTINGS = ["dedup", "temporal_forward", "random"]        # run order = priority (main settings first)\n'
                 'TASKS = {"dedup": ["binary", "family"], "temporal_forward": ["binary"], "random": ["binary"]}   # random = reference only',
            'RUN_FAMILY = False                    # DECISION (budget): attack-family task at the new sizes (adds as many runs again)\n'
            'SETTINGS = ["dedup"]\n'
            'TASKS = {"dedup": ["binary", "family"] if RUN_FAMILY else ["binary"]}')
cfg = patch(cfg, 'CAL_SETTINGS = ["dedup", "temporal_forward"]', 'CAL_SETTINGS = ["dedup"]')
cfg = patch(cfg, 'CONTEXT_SIZES = [10_000]              # DECISION: matched context size(s) N. GUESS: 10k is inside every model\'s\n'
                 '                                      # documented range; add 50_000 after checking the runtime projection.',
            'CONTEXT_SIZES = [1_000, 10_000, 50_000]   # DECISION (approved 2026-12-02): 1k and 50k added; 10k RE-RUN on this GPU so the\n'
            '                                          # whole curve comes from one GPU type (Notebook 03 ran on an L4; the L4 is unavailable)\n'
            'MAX_GPU_HOURS = 6.0                   # the projection in section 4 warns above this')
cfg = patch(cfg, "RUN_ABLATION = True", "RUN_ABLATION = False                  # the testbed ablation is not repeated at other sizes")
cfg = patch(cfg, "RUN_CROSS = True                      # NetFlow models trained on dedup (binary) are also tested on the other networks",
            "RUN_CROSS = False                     # True: NetFlow models also predict the other networks' samples (as Notebook 03)")
cfg = patch(cfg, '    SEEDS = [0, 1]                    # two seeds exercise the mean ± SD and paired-difference code\n'
                 '    SEEDS_SECONDARY = [0, 1]\n'
                 '    CONTEXT_SIZES = [1_000]',
            '    DATASETS = ["cic2017_original", "nf_unsw"]\n'
            '    SEEDS = [0, 1]                    # two seeds exercise the mean ± SD and paired-difference code\n'
            '    SEEDS_SECONDARY = [0, 1]\n'
            '    CONTEXT_SIZES = [500, 2_000]')
cfg = patch(cfg, "ABLATION_SETTINGS=ABLATION_SETTINGS, TESTBED_FEATURES=TESTBED_FEATURES, RUN_CROSS=RUN_CROSS).items()}",
            "ABLATION_SETTINGS=ABLATION_SETTINGS, TESTBED_FEATURES=TESTBED_FEATURES, RUN_CROSS=RUN_CROSS,\n"
            "    RUN_FAMILY=RUN_FAMILY, NB03=str(NB03), NOTEBOOK=\"07\").items()}")
md(r"""
## 1. Configuration

Notebook 03's configuration with these changes: deduplicated split and binary task only, matched sizes 1,000 and 50,000, no ablation, no cross-network predictions, outputs in `nb07_sizes/`. Every other setting (tuning budget, evaluation sample sizes, foundation-model settings) is Notebook 03's. In the smoke test the evaluation samples are smaller than Notebook 03's, so the row check of section 8 is skipped there.
""")
code(cfg)

# 2. library: do NOT rewrite nb03_lib.py; write nb06_lib.py; check hashes
i_libmd = find("## 2. Shared library")
md(r"""
## 2. Libraries

Unlike Notebook 03, this notebook does **not** rewrite `nb03_lib.py`: it imports the copy on Drive and checks that it is the version that produced Notebook 03's results (hash `b70287691d2b8205`). `nb06_lib.py` (paired bootstrap and Holm correction, identical to Notebook 06's) is written to `code/`.
""")
code("%%writefile {CODE}/nb06_lib.py\n" + LIB06.read_text())
i_imp = find("import ids_common as ic\nimport nb03_lib as L")
imp = S[i_imp]
imp = patch(imp, "import nb03_lib as L\nimportlib.reload(ic); importlib.reload(L)",
            "import nb03_lib as L\nimport nb06_lib as M\nimportlib.reload(ic); importlib.reload(L); importlib.reload(M)")
imp = patch(imp, 'LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in ["ids_common.py", "nb03_lib.py"]}\nprint("library hashes:", LIB_SHA)',
            'LIB_SHA = {f: hashlib.sha256((CODE / f).read_bytes()).hexdigest()[:16] for f in ["ids_common.py", "nb03_lib.py", "nb06_lib.py"]}\n'
            'print("library hashes:", LIB_SHA, "| nb06_lib", M.LIB_VERSION)\n'
            'EXPECTED_LIB_SHA = {"ids_common.py": "99c3fa23028e9877", "nb03_lib.py": "b70287691d2b8205"}\n'
            'LIB_MISMATCH = {f: (LIB_SHA.get(f), h) for f, h in EXPECTED_LIB_SHA.items() if LIB_SHA.get(f) != h}')
code(imp + r"""

if LIB_MISMATCH:
    warn("library", f"code on Drive differs from the version that produced Notebook 03's results: {LIB_MISMATCH}. "
         "The new runs would not be comparable with Notebook 03. Restore the frozen copy of code/ before the full run.",
         level="note" if SMOKE_TEST else "error")
if not SMOKE_TEST and LIB_MISMATCH:
    raise RuntimeError("Library hash mismatch (see the warning above): stopping before any GPU time is spent.")
ST06 = pd.DataFrame(M.self_tests(reps=100))
print(f"nb06_lib self-tests: {int(ST06.passed.sum())}/{len(ST06)} passed")
if not ST06.passed.all():
    raise RuntimeError("nb06_lib self-test failed")
""")

# 3. inputs (verbatim)
i_in = find("man01 = json.load(open(NB01 / \"manifest.json\"))")
take(i_in - 1); take(i_in)

# 4. preflight (verbatim) + projection
i_pf = find("## 4. Preflight")
take(i_pf); take(i_pf + 1)
md(r"""
### Runtime projection from Notebook 03's measured times

Notebook 03 recorded the total time of every 10k run. The projection below scales them to the new sizes **assuming time grows linearly with the context size** (a guess: attention between test rows and context rows is linear in the context size for prediction, but fitting and memory effects can make 50k relatively slower). The loop in section 7 prints a projection from this session's own times after every 20 runs; check it after the first 50k runs.
""")
code(r"""
gpu03 = (json.load(open(NB03 / "manifest.json")).get("gpu") if (NB03 / "manifest.json").exists() else None)
print("Notebook 03 ran on:", gpu03, "| this session:", GPU)
if gpu03 and GPU and gpu03 != GPU:
    warn("preflight", f"this GPU ({GPU}) differs from Notebook 03's ({gpu03}); foundation-model outputs can differ slightly "
         "between GPU types. Record it in the paper, or switch the runtime to match.", level="note")
try:
    ri = pd.read_csv(NB03 / "runs_info.csv")
    ri = ri[(ri.setting == "dedup") & (ri.featset == "no_id") & (ri.regime == "N10000") & (ri.status == "ok") &
            ri.task.isin(TASKS["dedup"]) & ri.dataset.isin(AVAIL) & ri.seed.isin(SEEDS)]
    per = ri.groupby(["dataset", "model", "task"]).total_seconds.mean()
    PROJ = pd.DataFrame([dict(dataset=d, model=m, task=t, N=n, runs=len(SEEDS), est_hours=v * n / 10_000 * len(SEEDS) / 3600)
                         for (d, m, t), v in per.items() for n in CONTEXT_SIZES])
    display(PROJ.pivot_table(index=["dataset", "task"], columns=["N", "model"], values="est_hours", aggfunc="sum").round(2))
    gpu_h = PROJ[PROJ.model.isin(TFMS)].est_hours.sum(); cpu_h = PROJ[PROJ.model.isin(TREES)].est_hours.sum()
    print(f"Projected foundation-model GPU time: {gpu_h:.1f} h; trees: {cpu_h:.1f} h (linear scaling from 10k: an estimate)")
    if gpu_h > MAX_GPU_HOURS:
        warn("preflight", f"projected GPU time {gpu_h:.1f} h exceeds MAX_GPU_HOURS = {MAX_GPU_HOURS}. Options: fewer seeds "
             "(SEEDS = [0, 1, 2]), or run in several sessions (finished runs are kept).", level="note")
except Exception as e:
    warn("preflight", f"projection unavailable: {e}", level="note")
""")
md(r"""
### Checkpoint hashes (freeze checklist item 5)

The preflight has downloaded the TabPFN and TabICL weights into this runtime. Their SHA-256 is recorded once in `CHECKPOINT_SHA256.json`, so the paper can cite exactly which weights were used. The weights themselves are never copied to Drive (licence).
""")
code(r"""
import hashlib as _hl
def _sha(p):
    h = _hl.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
CKPT = {}
for base in {Path.home() / ".cache", Path("/root/.cache"), Path("/content"), Path("/tmp")}:
    if base.exists():
        for pat in ["tabpfn*.safetensors", "tabpfn*.ckpt", "tabicl*.ckpt"]:
            for p in base.rglob(pat):
                if p.is_file() and p.stat().st_size > 1_000_000 and "drive" not in str(p).lower() and str(p) not in CKPT:
                    CKPT[str(p)] = {"name": p.name, "bytes": p.stat().st_size, "sha256": _sha(p)}
L.atomic_json({"gpu": GPU, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checkpoints": CKPT}, OUT / "CHECKPOINT_SHA256.json")
for v in CKPT.values():
    print(f"  {v['name']:50s} {v['bytes']/1e6:8.1f} MB  {v['sha256']}")
if not CKPT:
    warn("checkpoints", "no checkpoint files found in this runtime's caches (expected on a CPU or stand-in run)", level="note")
""")

# 5. plan (patched model_runs)
i_plan = find("def model_runs():")
take(i_plan - 1, "## 5. Run plan\n\nOne *unit* = (dataset, setting, feature set, task, seed); each trains the four models on each new context size. "
     "Each run writes one JSON and one prediction file, so a re-run skips everything already finished.")
code(patch(S[i_plan], 'return [(m, "full") for m in TREES] + [(m, f"N{n}") for n in CONTEXT_SIZES for m in MODELS]',
           'return [(m, f"N{n}") for n in CONTEXT_SIZES for m in MODELS]   # matched regime only (full-data trees: Notebook 03)'))
# 6. cross (verbatim), 7. data/unit, tuned_params+run_model, loop
i_cross = find("## 6. Cross-network evaluation samples")
take(i_cross); take(i_cross + 1)
i_tr = find("## 7. Training and evaluation")
take(i_tr); take(i_tr + 1)
i_rm = find("def run_model(U, model, regime):")
take(i_rm)
i_loop = find("# Run the plan. Safe to re-run")
take(i_loop)
# 8. collect (verbatim) + identity check
i_col = find("rows_, pcs_, runs_ = [], [], []")
take(i_col - 1); take(i_col)
md(r"""
### Check: the new runs are paired with Notebook 03

For every dataset and seed, the evaluation rows, labels and weights of the new runs must equal those of Notebook 03's runs. Otherwise the learning curve would compare different test samples, and the notebook stops. (Skipped in the smoke test, whose samples are smaller by design.)
""")
code(r"""
PAIR = []
for ds in AVAIL:
    for seed in SEEDS:
        d7 = RUNS / ds / "dedup" / "no_id" / "binary" / f"seed{seed}"
        d3 = NB03 / "runs" / ds / "dedup" / "no_id" / "binary" / f"seed{seed}"
        f7 = sorted(d7.glob("*.preds.parquet")); f3 = d3 / "xgboost_full.preds.parquet"
        if not f7 or not f3.exists():
            continue
        a = pd.read_parquet(f7[0]); b = pd.read_parquet(f3)
        a, b = a[a.evalset == "test"], b[b.evalset == "test"]
        same = (len(a) == len(b) and np.array_equal(a.row.to_numpy(), b.row.to_numpy()) and np.array_equal(a.y.to_numpy(), b.y.to_numpy())
                and np.allclose(a.w.to_numpy(), b.w.to_numpy()))
        PAIR.append(dict(dataset=ds, seed=seed, rows_nb07=len(a), rows_nb03=len(b), identical=bool(same)))
PAIR = pd.DataFrame(PAIR)
display(PAIR)
if SMOKE_TEST:
    print("Smoke test: samples are smaller than Notebook 03's by design; check not enforced.")
elif not len(PAIR) or not PAIR.identical.all():
    raise ic.LeakageError("The new evaluation samples differ from Notebook 03's: the runs are not paired. Send PAIR to me.")
else:
    print(f"All {len(PAIR)} dataset-seed evaluation samples are identical to Notebook 03's.")
""")
md(r"""
### GPU effect: the 10k runs on this GPU vs Notebook 03's (L4)

Same context rows, seeds, evaluation rows and code; only the GPU (and hence floating-point order) differs. For every dataset, seed and model: maximum |Δp(attack)|, share of flows with the same predicted label at 0.5, and the Macro-F1 difference. Trees are included (XGBoost and LightGBM were also trained on the GPU in Notebook 03). Reported as Table 3, the hardware sensitivity of the comparison.
""")
code(r"""
REPRO = []
for ds in AVAIL:
    for seed in SEEDS:
        for m in MODELS:
            p7 = RUNS / ds / "dedup" / "no_id" / "binary" / f"seed{seed}" / f"{m}_N10000.preds.parquet"
            p3 = NB03 / "runs" / ds / "dedup" / "no_id" / "binary" / f"seed{seed}" / f"{m}_N10000.preds.parquet"
            if not (p7.exists() and p3.exists()):
                continue
            a = pd.read_parquet(p7); b = pd.read_parquet(p3)
            a, b = a[a.evalset == "test"].reset_index(drop=True), b[b.evalset == "test"].reset_index(drop=True)
            if len(a) != len(b) or not np.array_equal(a.row.to_numpy(), b.row.to_numpy()):
                continue
            pa, pb = a.p_1.to_numpy("float64"), b.p_1.to_numpy("float64")
            y, w = a.y.to_numpy().astype(int), a.w.to_numpy()
            REPRO.append(dict(dataset=ds, seed=seed, model=m, max_abs_dp=float(np.max(np.abs(pa - pb))),
                              label_agreement=float(np.average((pa >= 0.5) == (pb >= 0.5), weights=w)),
                              d_macro_f1=L.binary_metrics(y, pa, w)["macro_f1"] - L.binary_metrics(y, pb, w)["macro_f1"]))
REPRO = pd.DataFrame(REPRO)
REPRO.to_csv(OUT / "gpu_reproduction_10k.csv", index=False)
G = pd.DataFrame()
if len(REPRO):
    G = REPRO.groupby(["dataset", "model"]).agg(max_abs_dp=("max_abs_dp", "max"), min_agreement=("label_agreement", "min"),
                                                mean_d_f1=("d_macro_f1", "mean"), max_abs_d_f1=("d_macro_f1", lambda x: np.abs(x).max())).reset_index()
    display(G)
    print(f"GPU effect at 10k (this GPU {GPU} vs Notebook 03 {gpu03}): max |Δp| = {REPRO.max_abs_dp.max():.4f}, "
          f"min label agreement = {REPRO.label_agreement.min():.4f}, max |ΔMacro-F1| = {REPRO.d_macro_f1.abs().max()*100:.3f} pp")
else:
    print("No 10k runs on this GPU to compare (CONTEXT_SIZES without 10_000, or smoke test).")
""")

# 9. analysis
md(r"""
## 9. Learning curve and paired tests

The curve uses Notebook 03's 10k runs and full-data trees together with the new sizes (all on the same evaluation rows). For each foundation model, dataset and size N:
- **(a)** Δ = foundation model − the better tree **trained on the same N rows** (the better tree is chosen by its mean over seeds at that N, which favours the trees);
- **(b)** Δ = foundation model at N − the better **full-data** tree of Notebook 03.

Two-level paired bootstrap (B = 10,000; seeds, then evaluation rows within attack family with the Horvitz–Thompson weights, same redraw for every model), as in Notebook 06. Holm families: Macro-F1 of (a) and of (b) separately, each over datasets × models × sizes. The 10k rows repeat Notebook 06 Table S1 and are included so the curve is tested on one footing.
""")
code(r"""
B_LC = 1_000 if SMOKE_TEST else 10_000
LC_METRICS = ["macro_f1", "mcc", "pr_auc"]
R03 = pd.read_csv(NB03 / "results_long.csv")
R03 = R03[(R03.setting == "dedup") & (R03.featset == "no_id") & (R03.task == "binary") & (R03.evalset == "test") & R03.dataset.isin(AVAIL)]
R07 = R[(R.setting == "dedup") & (R.featset == "no_id") & (R.task == "binary") & (R.evalset == "test")]
SIZES = sorted(set(CONTEXT_SIZES) | ({10_000} if not SMOKE_TEST else set()))
OWN10K = bool((R07.regime == "N10000").any())     # 10k re-run on this GPU: use it; otherwise fall back to Notebook 03's
def src_dir(reg):
    return NB03 if (reg == "full" or (reg == "N10000" and not OWN10K)) else OUT
take03 = ["full"] + ([] if OWN10K else ["N10000"])
RALL = pd.concat([R03[R03.regime.isin(take03)] if not SMOKE_TEST else R03.iloc[:0], R07], ignore_index=True)
print("10k points from:", ("this session's GPU (" + str(GPU) + ")") if OWN10K else "Notebook 03 (L4)", "| full-data trees: Notebook 03")

# learning-curve summary
LC = RALL[RALL.metric.isin(LC_METRICS)].groupby(["dataset", "model", "regime", "metric"]).value.agg(mean="mean", sd="std", n="count").reset_index()
LC.to_csv(OUT / "learning_curve_summary.csv", index=False)

def best_tree_at(ds, reg, metric):
    s = RALL[(RALL.dataset == ds) & (RALL.regime == reg) & (RALL.metric == metric) & RALL.model.isin(TREES)]
    mu = s.groupby("model").value.mean()
    return None if not len(mu) else (mu.idxmin() if metric in M.LOWER_IS_BETTER else mu.idxmax())

def preds(ds, seed, m, reg):
    p = src_dir(reg) / "runs" / ds / "dedup" / "no_id" / "binary" / f"seed{seed}" / f"{m}_{reg}.preds.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    return d[d.evalset == "test"].reset_index(drop=True)

REP, PT, diffs = {}, {}, []
for ds in AVAIL:
    for seed in SEEDS:
        ser = [(m, f"N{n}") for n in SIZES for m in MODELS] + ([(t, "full") for t in TREES] if not SMOKE_TEST else [])
        E = {k: preds(ds, seed, *k) for k in ser}
        E = {k: v for k, v in E.items() if v is not None}
        if not E:
            continue
        ref = next(iter(E.values()))
        for k, v in E.items():
            if not (np.array_equal(v.row.to_numpy(), ref.row.to_numpy()) and np.allclose(v.w.to_numpy(), ref.w.to_numpy())):
                raise ic.LeakageError(f"{ds}/seed{seed}: {k} scored on other rows")
        y, w, fam = ref.y.to_numpy().astype(int), ref.w.to_numpy(), ref.family.astype(str).to_numpy()
        for k, v in E.items():
            met = L.binary_metrics(y, v.p_1.to_numpy(dtype="float64"), w)
            for mt in LC_METRICS:
                PT[(ds, seed, k, mt)] = met[mt]
                s = RALL[(RALL.dataset == ds) & (RALL.seed == seed) & (RALL.model == k[0]) & (RALL.regime == k[1]) & (RALL.metric == mt)]
                if len(s):
                    diffs.append((mt, abs(met[mt] - s.value.iloc[0]), f"{ds}/seed{seed}/{k[0]}_{k[1]}"))
        reps = {(k, mt): np.empty(B_LC) for k in E for mt in LC_METRICS}
        for s0, W in M.iter_replicate_weights(w, fam, B_LC, rng_for("LC", ds, seed)):
            for k, v in E.items():
                p1 = v.p_1.to_numpy(dtype="float64")
                for mt in LC_METRICS:
                    reps[(k, mt)][s0:s0 + len(W)] = M.BINARY_METRICS[mt](W, y, p1)
        for (k, mt), r in reps.items():
            REP[(ds, seed, k, mt)] = r
# metrics were saved from float64 probabilities, predictions are stored as float32: Macro-F1 and MCC must match exactly;
# PR-AUC within 5e-3 = 0.5 pp, the same bug-detector tolerance as Notebook 06 (float32 rounding merges scores near 0 or 1 into ties)
DIFFS_LC = pd.DataFrame(diffs, columns=["metric", "abs_diff", "run"])
DIFFS_LC.to_csv(OUT / "point_differences.csv", index=False)
top = DIFFS_LC[DIFFS_LC.metric == "pr_auc"].nlargest(5, "abs_diff")
print("PR-AUC: largest differences from the saved values (float32 rounding; in pp):")
print(top.assign(pp=top.abs_diff * 100).drop(columns="abs_diff").to_string(index=False))
for mt in LC_METRICS:
    d_ = DIFFS_LC[DIFFS_LC.metric == mt].abs_diff
    err = d_.max() if len(d_) else np.nan
    tol = 5e-3 if mt == "pr_auc" else 1e-9
    print(f"point check vs saved results, {mt}: max |difference| = {err:.2e} (tolerance {tol:g})")
    if not (np.isfinite(err) and err <= tol):
        warn("learning curve", f"recomputed {mt} differs from the saved values (max {err:.3g})")

TESTS = []
for ds in AVAIL:
    for tfm in TFMS:
        for n in SIZES:
            reg = f"N{n}"
            for mt in LC_METRICS:
                for comp, treg in [("same_N", reg), ("full_trees", "full")]:
                    if treg == "full" and SMOKE_TEST:
                        continue
                    bt = best_tree_at(ds, treg, mt)
                    seeds = [s for s in SEEDS if (ds, s, (tfm, reg), mt) in PT and bt and (ds, s, (bt, treg), mt) in PT]
                    if not seeds:
                        continue
                    pts = [PT[(ds, s, (tfm, reg), mt)] - PT[(ds, s, (bt, treg), mt)] for s in seeds]
                    per = [REP[(ds, s, (tfm, reg), mt)] - REP[(ds, s, (bt, treg), mt)] for s in seeds]
                    two = M.two_level(per, rng_for("LCtwo", ds, tfm, n, mt, comp))
                    lo, hi = M.boot_ci(two)
                    m_, h_, _ = L.t_interval(np.array(pts))
                    TESTS.append(dict(dataset=ds, tfm=tfm, N=n, metric=mt, comparison=comp, best_tree=bt, delta=float(np.mean(pts)),
                                      boot_lo=lo, boot_hi=hi, p=M.boot_p(two), t_lo=m_ - h_, t_hi=m_ + h_, n_seeds=len(seeds)))
TESTS = pd.DataFrame(TESTS)
if len(TESTS):
    TESTS["p_holm"] = np.nan
    for comp in TESTS.comparison.unique():
        f_ = (TESTS.comparison == comp) & (TESTS.metric == "macro_f1")
        TESTS.loc[f_, "p_holm"] = M.holm(TESTS.loc[f_, "p"].to_numpy())
    # significance rule adopted 2 Dec 2026: Holm-adjusted bootstrap p < 0.05 AND the seed-level t-interval excludes 0
    TESTS["significant"] = (TESTS.p_holm < 0.05) & ((TESTS.t_lo > 0) | (TESTS.t_hi < 0))
TESTS.to_csv(OUT / "learning_curve_tests_long.csv", index=False)
print(f"{len(TESTS)} paired comparisons (Holm applied to the Macro-F1 rows of each comparison type)")
""")
code(r"""
DOC = L.new_docx("Notebook 07 tables" + (" (SMOKE TEST: not results)" if SMOKE_TEST else ""), landscape=True)
QC = []
L.set_pub_style()
import matplotlib.pyplot as plt
DSN = lambda d: L.DATASET_SHORT.get(d, d)
def pp(x): return f"{x*100:+.2f}" if np.isfinite(x) else "–"
def pv(p): return "–" if not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")
TABS = []
try:
    t = TESTS[TESTS.metric == "macro_f1"].copy()
    if len(t):
        tab = pd.DataFrame({"Dataset": t.dataset.map(DSN), "Foundation model": t.tfm.map(L.MODEL_NAMES), "N": t.N.map(lambda n: f"{n:,}"),
                            "Reference": t.comparison.map({"same_N": "best tree, same N rows", "full_trees": "best tree, full data"}),
                            "Best tree": t.best_tree.map(L.MODEL_NAMES),
                            "Δ Macro-F1 (pp)": t.delta.map(pp) + np.where(t.significant, "†", ""),
                            "95% CI (pp)": [f"[{a*100:+.2f}, {b*100:+.2f}]" for a, b in zip(t.boot_lo, t.boot_hi)],
                            "t-interval (pp)": [f"[{a*100:+.2f}, {b*100:+.2f}]" for a, b in zip(t.t_lo, t.t_hi)],
                            "p Holm": t.p_holm.map(pv), "Seeds": t.n_seeds})
        cap = ("[SMOKE TEST, not results] " if SMOKE_TEST else "") + \
              "Table 1. Learning curve: Macro-F1 of each foundation model minus the better tree at the same training size, and minus the better full-data tree (deduplicated split, binary task)."
        note = (f"Two-level paired bootstrap ({B_LC:,} replicates: seeds, then evaluation rows within attack family); t-interval over the per-seed "
                "differences. † = Holm-adjusted bootstrap p < 0.05 within each reference type AND t-interval excluding 0. All N-row results come from this notebook's GPU" + ("" if OWN10K else " except 10,000 rows (Notebook 03, L4)") +
                "; full-data trees from Notebook 03. The best tree is chosen by its mean score.")
        L.export_table(tab, TAB / "table1_learning_curve_tests", cap, note=note, group_col="Dataset", docs=[DOC], landscape=True)
        L.show_table(tab, cap, None, note); TABS.append("table1")
    s = LC[LC.metric.isin(LC_METRICS)].copy()
    s["cell"] = [L.fmt_pm(m_, sd_) for m_, sd_ in zip(s["mean"], s["sd"])]
    s["Series"] = [L.model_label(m_, r_) for m_, r_ in zip(s.model, s.regime)]
    order = {r: i for i, r in enumerate([f"N{n}" for n in SIZES] + ["full"])}
    s = s.assign(o=s.regime.map(order)).sort_values(["dataset", "o", "model"])
    tab2 = s.pivot_table(index=["dataset", "o", "Series"], columns="metric", values="cell", aggfunc="first").reset_index()
    tab2.insert(0, "Dataset", tab2.pop("dataset").map(DSN)); tab2 = tab2.drop(columns="o")
    tab2 = tab2.rename(columns={m: L.METRIC_NAMES.get(m, m) for m in LC_METRICS})
    cap2 = ("[SMOKE TEST, not results] " if SMOKE_TEST else "") + "Table 2. Scores by training size (mean ± SD over seeds, %), deduplicated split, binary task."
    L.export_table(tab2, TAB / "table2_learning_curve_scores", cap2, group_col="Dataset", docs=[DOC], landscape=True)
    L.show_table(tab2, cap2); TABS.append("table2")
    if len(G):
        t3 = G.copy()
        t3.insert(0, "Dataset", t3.pop("dataset").map(DSN)); t3["model"] = t3["model"].map(L.MODEL_NAMES)
        t3["max_abs_dp"] = t3["max_abs_dp"].map(lambda x: f"{x:.4f}"); t3["min_agreement"] = t3["min_agreement"].map(lambda x: f"{x:.4f}")
        t3["mean_d_f1"] = t3["mean_d_f1"].map(lambda x: f"{x*100:+.3f}"); t3["max_abs_d_f1"] = t3["max_abs_d_f1"].map(lambda x: f"{x*100:.3f}")
        t3 = t3.rename(columns={"model": "Model", "max_abs_dp": "max |Δp|", "min_agreement": "min. label agreement",
                                "mean_d_f1": "mean ΔMacro-F1 (pp)", "max_abs_d_f1": "max |ΔMacro-F1| (pp)"})
        cap3 = ("[SMOKE TEST, not results] " if SMOKE_TEST else "") + f"Table 3. Hardware sensitivity: 10,000-row runs on {GPU} (this notebook) vs {gpu03} (Notebook 03), same rows, seeds and code."
        note3 = "Δ = this GPU − Notebook 03, over seeds; label agreement weighted by the evaluation weights, threshold 0.5."
        L.export_table(t3, TAB / "table3_gpu_reproduction_10k", cap3, note=note3, group_col="Dataset", docs=[DOC], landscape=True)
        L.show_table(t3, cap3, None, note3); TABS.append("table3")
except Exception as e:
    warn("tables", e, exc=e)
DOC.save(TAB / "nb07_all_tables.docx")

def fig_curve(metric="macro_f1", name="fig1_learning_curve"):
    dsl = [d for d in AVAIL if (LC.dataset == d).any()]
    ncol = min(3, len(dsl)); nrow = int(np.ceil(len(dsl) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(L.WIDTH_2COL, 2.3 * nrow + 0.6), squeeze=False)
    for ax, ds in zip(axes.ravel(), dsl):
        for m in MODELS:
            s = LC[(LC.dataset == ds) & (LC.model == m) & (LC.metric == metric) & LC.regime.str.startswith("N")].copy()
            if not len(s):
                continue
            s["n"] = s.regime.str[1:].astype(int); s = s.sort_values("n")
            ax.errorbar(s.n, s["mean"] * 100, yerr=s["sd"].fillna(0) * 100, color=L.MODEL_COLORS[m], marker="o", ms=4, lw=1.4,
                        capsize=2.5, label=L.MODEL_NAMES[m])
        for t, ls in zip(TREES, ["--", ":"]):
            f = LC[(LC.dataset == ds) & (LC.model == t) & (LC.metric == metric) & (LC.regime == "full")]
            if len(f):
                ax.axhline(f["mean"].iloc[0] * 100, color=L.MODEL_COLORS[t], ls=ls, lw=1.1, label=f"{L.MODEL_NAMES[t]}, full data")
        ax.set_xscale("log"); ax.set_title(DSN(ds)); ax.set_xlabel("training rows N (log scale)")
        ax.set_ylabel(f"{L.METRIC_NAMES.get(metric, metric)} (%)")
    for ax in axes.ravel()[len(dsl):]:
        ax.set_visible(False)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), frameon=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    L.save_fig(fig, FIG / name, qc_log=QC)
try:
    fig_curve()
except Exception as e:
    warn("figure 1", e, exc=e)
pd.DataFrame(QC).to_csv(FIG / "figure_qc.csv", index=False)
print("figure QC:", "pass" if QC and all(q["qc_pass"] for q in QC) else QC)
""")
# 10. manifest + final status (Notebook 03's cell, verbatim)
i_man = find("manifest = {\"finished_utc\"")
md("## 10. Manifest and status")
code(S[i_man])

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU",
                                   "colab": {"machine_shape": "hm", "gpuType": "A100"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"nb07-{i:03d}"
OUTP.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUTP, len(cells), "cells")
