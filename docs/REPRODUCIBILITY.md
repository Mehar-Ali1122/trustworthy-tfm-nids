# Reproducibility record

The values below come from the run manifests, job records and executed notebooks of the reported runs. "Not recorded" means the value is not in any file that was checked.

## Environment

| Item | Value | Source |
|---|---|---|
| Platform | Google Colab, Linux 6.6 (glibc 2.39) | `nb07_sizes/manifest.json` |
| Python | 3.13.16 | `nb07_sizes/manifest.json` |
| PyTorch / CUDA | 2.14.1+cu130 / 13.0. Recorded for the L4 runs of notebooks 03 and 05 and the A100 run of notebook 07. **Not recorded for the Tesla T4 session of notebook 05** (its executed notebook was not saved; see the job JSON files in `nb05/` of the results archive) | manifests; executed notebooks |
| Packages | see `requirements.txt`; full `pip freeze` of the notebook 07 A100 runtime in `pip_freeze_nb07_A100_2026-12-03.txt` | manifests |
| TabPFN | package 10.2.0, model `v3.5` (`tabpfn-v3.5-20260909.safetensors`), `fit_mode = fit_with_cache`, 8 estimators | manifests, `CHECKPOINT_SHA256.json` |
| TabICL | package 2.2.0, checkpoint `tabicl-classifier-v2-20260212.ckpt` (Hugging Face snapshot `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`), KV cache on, 8 estimators | manifests, preflight |

## Shared libraries (the first 16 hex digits of the SHA-256, as checked by the notebooks)

| File | Version string | Hash |
|---|---|---|
| `ids_common.py` | – | `99c3fa23028e9877` |
| `nb03_lib.py` | nb03-v2.0-2026-11-28 | `b70287691d2b8205` |
| `nb04_lib.py` | nb04-v1.2-2026-11-29 | `d4d46f2560b00ff8` |
| `nb05_lib.py` | nb05-v1.2-2026-11-30 | `f4aa13066a5a29f6` |
| `nb06_lib.py` | nb06-v1.0-2026-12-02 | `1fec9e29fd822772` |

The library files in this repository have exactly these hashes, the same as in the frozen results.

## Hardware and run status per notebook

| Notebook | Hardware | Runs / status | Time |
|---|---|---|---|
| 01 | Colab A100 High-RAM runtime; CPU work only; peak RAM 15.2 GB of 83.5 GB | no step failed; all leakage checks 0 | pipeline about 67 min (6.3 + 4.4 + 5.5 + 25.5 + 25.9 min) |
| 03 | NVIDIA L4 | 648/648 runs | 219 min |
| 04 | CPU | 450/450 runs, 19/19 self-tests | not recorded |
| 05 | CIC-IDS2017 jobs: Tesla T4; NetFlow jobs: NVIDIA L4; final rebuild: CPU (0 jobs recomputed) | 260/260 jobs, 23/23 self-tests | TFM 216.9 GPU-min, trees 19.3 min |
| 06 | CPU, High-RAM | 7/7 self-tests; freeze of 5,603 files | S1 47, S2 10, S3 7 min; copy 27.9 min |
| 07 | NVIDIA A100-SXM4-40GB | 300/300 runs | 47 min |

The notebook 01 hardware comes from the review of that run. It was not cross-checked against `nb01/manifest.json`.

## Executed notebooks in `notebooks/executed/` (SHA-256)

```
db2c8269ba3217ccbb5273488a316f725ea1dd227e6b1af30d79848b0a7d7d42  01_data_and_leakage_audit_FULL_2026-11-28.ipynb
cd1699a443cfa7d44e89996e754930292a64a77a6ab9bfbc4a0ab040185132bb  01_data_and_leakage_audit_RERUN-diagnostics_2026-11-28.ipynb
e4de438c58ac74db7329dee0155e489c82826a4bef302c965ff0a2784ad267a7  03_model_comparison_FULL_with_table3b_2026-11-28.ipynb
44a78ec5c2bb26095a258ec7b468d14c2f02cae3d5b6560a01bfad99b690fe5b  04_calibration_conformal_v1.2_FINAL_2026-11-29.ipynb
0157adf246f1eed4700401b5e873dacf4be71abb50fc5efabfc0bc322068ebc9  05_explanation_faithfulness_GPU-L4-session_2026-12-02.ipynb
8c61c4a7dcc5dd98e4c2e57bd8e3dcd7b8b367fdc8b9bb518a9f412f930a44ef  05_explanation_faithfulness_FINAL-CPU-rebuild_2026-12-02.ipynb
```

Three executed notebooks are **not** included:

- the notebook 05 Tesla T4 session;
- the notebook 06 full run;
- the notebook 07 full run.

The outputs of notebooks 06 and 07 are in the results archive. Their run records (`manifest.json`, per-run JSON files) document what ran.

## Known, documented deviations

- **PR-AUC recomputation.** Predictions are stored as float32, so PR-AUC recomputed from them differs from the value saved at run time by up to 0.165 pp. Macro-F1 and MCC match exactly. The check tolerance is 0.5 pp in notebooks 06 and 07. The notebook 07 full run predates that change and stopped at this check after writing all outputs. The released notebook 07 contains the corrected tolerance; nothing else differs.
- **GPU sensitivity of the foundation models.**
  - T4 vs L4: single-flow probabilities differ by up to 0.53.
  - Same GPU type: differences ≤ 0.014.
  - At 10k rows, A100 vs L4: Macro-F1 differs by ≤ 0.151 pp.
  - Trees reproduce to ≤ 3e-8.

  Every within-notebook comparison used one GPU type per dataset.
- **Notebook 03 output folder.** Notebook 03 writes `nb03_fast/` (the "fast" protocol of 28 Nov 2026). A partial `nb03/` folder from an earlier protocol may exist on Drive. It is not used.
