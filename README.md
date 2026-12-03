# Trustworthy tabular foundation models for network intrusion detection

Code for the paper:

> **Mehar Ali and Saad Ullah.** *Are tabular foundation models trustworthy intrusion detectors? A leakage-controlled evaluation of accuracy, calibration, conformal guarantees and explanation faithfulness under temporal and cross-network shift.* Manuscript in preparation for *Computers & Security*.

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24788887.svg)](https://doi.org/10.5281/zenodo.24788887)
[![Results DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24789045.svg)](https://doi.org/10.5281/zenodo.24789045)

- **Code** (this repository, release v1.0.0): https://doi.org/10.5281/zenodo.24788887
- **Results archive** (predictions, tables, figures, statistics; v1.0): https://doi.org/10.5281/zenodo.24789045

## Overview

The study tests whether two tabular foundation models (TFMs), **TabPFN** (v3.5 weights) and **TabICL** (v2 checkpoint), remain accurate, calibrated, conformally reliable and faithfully explainable for network intrusion detection. The baselines are tuned **XGBoost** and **LightGBM**, trained under the same protocol. Evaluation is leakage-controlled throughout.

- **Datasets:**
  - CIC-IDS2017, original release.
  - CIC-IDS2017, corrected by Engelen et al. (2021).
  - The NetFlow v3 versions of UNSW-NB15, ToN-IoT and CSE-CIC-IDS2018.
- **Split ladder:**
  - random (reference only);
  - deduplicated (exact duplicates removed, near-duplicate groups kept on one side);
  - temporal-forward;
  - cross-network (NetFlow v3, stress test).
- **Training regimes:**
  - full-data trees;
  - trees *matched* to the TFM context of N rows (N = 1k, 10k, 50k).
- **Analyses:**
  - accuracy;
  - calibration (ECE, NLL, Brier; temperature and isotonic scaling);
  - conformal prediction (split, Mondrian and weighted conformal; conformal risk control) and selective prediction;
  - explanation faithfulness (interventional SHAP; deletion and insertion tests);
  - a context-label randomisation test;
  - testbed-feature and identifier shortcut reliance;
  - paired two-level bootstrap tests with Holm correction.

Everything runs as Google Colab notebooks that read and write one Google Drive folder, `MyDrive/IDS_FM_trust`.

## Repository layout

```
notebooks/
  01_data_and_leakage_audit.ipynb      data loading, duplicate/leakage audit, split files
  02_pilot_tfm_limits.ipynb            exploratory pilot (model limits, timing); no reported number comes from it
  03_model_comparison.ipynb            XGBoost, LightGBM, TabPFN, TabICL; saves all predictions
  04_calibration_conformal.ipynb       calibration, conformal, selective prediction (reads 03's predictions)
  05_explanation_faithfulness.ipynb    SHAP faithfulness, randomisation test, shortcut reliance
  06_freeze_and_statistics.ipynb       bootstrap + Holm tests on saved results; freezes the results folder
  07_second_training_size.ipynb        matched sizes 1k / 10k / 50k (learning curve)
  ids_common.py, nb03_lib.py ... nb06_lib.py   shared libraries (each notebook also writes its own copy to Drive/code/)
  builders/_build_0X_*.py              scripts that generate notebooks 02-07 from their library files
  executed/                            executed notebooks of the final runs (records, with outputs)
snippets/
  archive_and_raw_md5_cell.py          Colab cell: records raw-data MD5/SHA-256 and zips the result archives
  nb03_table3b_paste_cell.py           historical: Table 3b cell, now built into notebook 03
provenance/
  CHECKPOINT_SHA256_nb07_A100.json     SHA-256 of the TabPFN / TabICL weights used
  RAW_SOURCES_MD5.csv                  MD5 and SHA-256 of the raw data files (copied from Drive; see below)
  SHA256SUMS.txt                       SHA-256 of every file in this repository
docs/
  REPRODUCIBILITY.md                   versions, hardware per notebook, library hashes
requirements.txt                       pinned versions of the main pipeline (01, 03-07)
requirements-pilot.txt                 pins of the exploratory notebook 02
```

## 1. Get the data

Raw data are **not** redistributed here. Download them from the original providers, cite them, and respect their terms of use. Put the files under `MyDrive/IDS_FM_trust/raw/` as follows.

| Drive folder | Dataset | Source | Files expected |
|---|---|---|---|
| `raw/cic2017_original/` | CIC-IDS2017 (Sharafaldin et al., 2018) | CIC browse page, folder `CIC-IDS-2017/CSVs`: https://cicresearch.ca/CICDataset/CIC-IDS-2017/browse.php?p=CIC-IDS-2017%2FCSVs. Download `GeneratedLabelledFlows.zip` and `GeneratedLabelledFlows.md5` | the 8 CSVs of `TrafficLabelling/` (these carry Flow ID, IPs, ports and timestamps; the `MachineLearningCVE` CSVs do not and cannot be used) |
| `raw/cic2017_corrected/` | CIC-IDS2017 corrected (Engelen, Rimmer & Joosen, 2021) | https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip (authors' page: https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html) | the 5 per-day CSVs; each file name must contain the weekday |
| `raw/netflow_v3/` | NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 (Luay et al., 2026) | https://staff.itee.uq.edu.au/marius/NIDS_datasets/ | the three zips `NF-UNSW-NB15-v3.zip`, `NF-ToN-IoT-v3.zip`, `NF-CSE-CIC-IDS2018-v3.zip` (UQ research data collection `NFV3DATA-A11964`). Each unpacks into a BagIt folder `<id>_NFV3DATA-A11964_A11964/data/` holding `NF-UNSW-NB15-v3.csv`, `NF-ToN-IoT-v3.csv` or `NF-CICIDS2018-v3.csv` (the CSE-CIC-IDS2018 file has this shorter name); Notebook 01 finds the CSVs there |
| `raw/unsw_nb15_official/` (optional, audit only) | UNSW-NB15 official partition | https://research.unsw.edu.au/projects/unsw-nb15-dataset ("HERE" SharePoint link) | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` |

Notebook 01 tries the direct downloads first. In our runs the CIC server returned HTTP 403 to automated requests and the NetFlow links returned HTML pages. If that happens, download the files in a browser and upload them to the folders above. Notebook 01 checks the CIC-IDS2017 archive against its published `.md5`.

**Checksums of the files we used** (downloaded 26 Nov 2026). `provenance/RAW_SOURCES_MD5.csv` lists the size, MD5 and SHA-256 of every raw file, including the extracted CSVs. The downloaded archives:

| File | Bytes | MD5 |
|---|---|---|
| `GeneratedLabelledFlows.zip` (CIC-IDS2017) | 283,876,488 | `5ca3f8f69e3514950681615824149973` |
| `dataset.zip` (Engelen et al. 2021) | 333,841,436 | `766f9edc5eeb392b24e97d589f971d0a` |
| `NF-UNSW-NB15-v3.zip` | 110,825,147 | `2ec0bcf8b8dbd5afe2da62d7984dd123` |
| `NF-ToN-IoT-v3.zip` | 417,476,635 | `bf86ef8232929b51e1081a45441d5c56` |
| `NF-CSE-CIC-IDS2018-v3.zip` | 780,113,687 | `d912ff3dbe5c120664581c69862e6835` |

Compare your downloads against these values. Providers sometimes re-issue files. If a checksum differs, the dataset version differs and the results may not reproduce exactly. The zero-byte `*.unzipped` entries in the CSV are marker files written by Notebook 01. The optional UNSW-NB15 official partition was not used, so it is not listed.

## 2. Software

All runs used Google Colab (Python 3.13, PyTorch 2.14.1 with CUDA 13.0). Each notebook's first code cell installs the pinned versions below. If anything changed, the cell restarts the runtime; then choose *Run all* again.

```
pip install -r requirements.txt
```

PyTorch is deliberately **not** pinned, so Colab keeps its own CUDA build. The version used is recorded in each run manifest (see `docs/REPRODUCIBILITY.md`).

### Model weights (not included)

- **TabPFN ≥ 2.5 weights** are released by Prior Labs under a **non-commercial licence** and are downloaded only after you accept it. They are **not** part of this repository or the Zenodo archive.
  1. Log in at https://ux.priorlabs.ai and accept the licence.
  2. Add two Colab secrets (key icon in the left bar): `TABPFN_TOKEN`, and `HF_TOKEN` (Hugging Face).
  3. Allow notebooks 03, 05 and 07 to read them.
- **TabICL** downloads its checkpoint `tabicl-classifier-v2-20260212.ckpt` from Hugging Face automatically.

To check that you have the same weights, compare the hashes against `provenance/CHECKPOINT_SHA256_nb07_A100.json`:

| File | Bytes | SHA-256 |
|---|---|---|
| `tabpfn-v3.5-20260909.safetensors` | 876,027,932 | `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3` |
| `tabicl-classifier-v2-20260212.ckpt` | 110,368,038 | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |

## 3. Run order and runtime

Upload the notebooks to Colab and run them **in this order**. Each notebook reads only what the earlier ones wrote to Drive.

| # | Notebook | Colab runtime | Hardware of the reported run | Measured time of the reported run |
|---|---|---|---|---|
| 1 | 01 data and leakage audit | CPU, **High-RAM** (no GPU needed; peak RAM 15.2 GB) | Colab A100 High-RAM runtime (GPU unused) | per-dataset pipeline about 6–26 min each, about 67 min in total, plus reading the raw CSVs |
| 2 | 02 pilot (optional) | GPU | not used for any reported number | – |
| 3 | 03 model comparison | GPU | **NVIDIA L4** | 219 min (648 runs) |
| 4 | 04 calibration and conformal | CPU, High-RAM | CPU | not recorded |
| 5 | 05 explanation faithfulness | GPU | CIC-IDS2017 jobs: **Tesla T4**; NetFlow jobs: **NVIDIA L4**; final table/figure rebuild on CPU | 216.9 min TFM GPU time over two sessions, plus 19.3 min tree time |
| 6 | 06 statistics and freeze | CPU, High-RAM | CPU | Table S1 47 min, S2 10 min, S3 7 min; freeze copy 27.9 min |
| 7 | 07 second training size | GPU | **NVIDIA A100-SXM4-40GB** | 47 min (300 runs) |

**GPU type matters for the TFMs.** Trees reproduce to about 1e-8 across machines. TFM probabilities differ across GPU types (Notebook 05 Table 7; Notebook 07 Table 3):

- Across GPU types, single-flow probabilities changed by up to 0.53 (T4 vs L4).
- At 10k rows on A100 vs L4, Macro-F1 changed by at most 0.151 pp.
- On the same GPU type, the differences are much smaller.

For an exact reproduction, use the GPU listed above for each notebook. Every run record stores its GPU name.

**Resuming.** Every expensive step is saved to Drive as it finishes. If Colab disconnects, choose *Run all* again and finished steps are skipped.

## 4. Smoke test first

Every notebook has a `SMOKE_TEST` switch in its configuration cell (section 1).

- `SMOKE_TEST = True` runs every step on small stratified slices of the **real** data. It writes to separate folders (`nb01_smoke/`, `nb03_smoke/`, `nb04_smoke/`, `nb05_smoke/`, `nb06_smoke/`, `nb07_smoke/`) that never mix with the real results, and it ends with **"No step failed"**. Smoke numbers are not results. It takes roughly 20–40 minutes per notebook. Notebook 06's smoke test skips the freeze.
- `SMOKE_TEST = False` is the full run.

The notebooks are shipped with the switch as it was **after** the final runs: `True` in 04, 05, 06 and 07; `False` in 01 and 03 (their smoke tests had already passed). Set it to `True` for your first pass.

## 5. Expected outputs (on Drive, under `MyDrive/IDS_FM_trust/`)

| Notebook | Output folder | Main contents |
|---|---|---|
| 01 | `nb01/`, `cache/`, `code/ids_common.py` | split files for all splits and 5 split seeds, leakage report (`leakage_report.md`; every leakage check must be 0), duplicate and domain-separability tables, `manifest.json` |
| 03 | `nb03_fast/` | one JSON + one predictions Parquet per run (test and calibration samples), Tables 1–10 incl. 3b (CSV/LaTeX/Word), Figures 1–7 (600 dpi PNG/PDF/SVG), `manifest.json` |
| 04 | `nb04/` | calibration, conformal coverage and set-size, CRC and selective-prediction tables and 9 figures |
| 05 | `nb05/` | per-job attribution records, 9 tables (faithfulness, randomisation, testbed and identifier shares, reproduction check), 6 figures |
| 06 | `nb06/` and `../IDS_FM_trust_FROZEN_<date>/` | Tables S1–S4b; a frozen copy of the results folder with `FREEZE_MANIFEST.csv` (SHA-256 of every file), `EXCLUDED_SHA256.csv`, environment record |
| 07 | `nb07_sizes/` | 300 run records and predictions, learning-curve tables 1–3, Figure 1, `CHECKPOINT_SHA256.json`, `manifest.json` |

Each output folder has a `manifest.json` with package versions, library hashes, GPU and configuration, and a `run_warnings.json`. The final cell of each notebook raises an error if any step failed.

To check a reproduction, compare your tables with those in the results archive (Zenodo DOI above). Tree-based results should match to floating-point precision. TFM results should match closely on the same GPU type.

After Notebook 07, `snippets/archive_and_raw_md5_cell.py` (one Colab cell) writes `provenance/RAW_SOURCES_MD5.csv` and zips the two result archives.

## 6. Rebuilding the notebooks from the libraries (optional)

Notebooks 02–07 are generated by the scripts in `notebooks/builders/`, for example:

```
python notebooks/builders/_build_03_model_comparison.py notebooks/nb03_lib.py notebooks/03_model_comparison.ipynb
python notebooks/builders/_build_07_second_training_size.py notebooks/builders/_build_03_model_comparison.py \
       notebooks/nb03_lib.py notebooks/nb06_lib.py notebooks/07_second_training_size.ipynb
```

Each builder embeds its library in the notebook, which writes the library to Drive `code/` at run time. Notebook 01 has no builder; `ids_common.py` is embedded in it directly.

## Licences

- **Code** (notebooks, libraries, builders, snippets): MIT, see `LICENSE`.
- **Documentation, tables and figures** in this repository and in the Zenodo results archive: CC BY 4.0, see `LICENSE-RESULTS.md`.
- **Third-party components keep their own licences.** This covers the datasets, TabPFN (Apache-2.0 code; non-commercial weights) and TabICL. No dataset files or model weights are redistributed.

## How to cite

Please cite the paper and the software. The software citation is in `CITATION.cff`; GitHub shows it under "Cite this repository".

```bibtex
@software{ali_ullah_2026_tfm_nids,
  author    = {Ali, Mehar and Ullah, Saad},
  title     = {Trustworthy tabular foundation models for network intrusion detection: code},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24788887},
  url       = {https://github.com/Mehar-Ali1122/trustworthy-tfm-nids}
}

@dataset{ali_ullah_2026_tfm_nids_results,
  author    = {Ali, Mehar and Ullah, Saad},
  title     = {Results archive for "Are tabular foundation models trustworthy intrusion detectors?": predictions, tables, figures and statistics (v1.0)},
  year      = {2026},
  version   = {v1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24789045}
}
```

Please also cite the datasets and models:

- **CIC-IDS2017:** Sharafaldin, Habibi Lashkari & Ghorbani, ICISSP 2018, doi:10.5220/0006639801080116.
- **Corrected CIC-IDS2017:** Engelen, Rimmer & Joosen, IEEE SPW 2021, doi:10.1109/SPW53761.2021.00009.
- **NetFlow v3:** Luay et al., IEEE Access 14 (2026) 66899–66913, doi:10.1109/ACCESS.2026.3688204.
- **TabPFN:** Hollmann et al., Nature 637 (2025) 319–326, doi:10.1038/s41586-024-08328-6.
- **TabICL:** Qu et al., ICML 2025 (PMLR 267).
- **XGBoost:** Chen & Guestrin, KDD 2016.
- **LightGBM:** Ke et al., NeurIPS 2017.

## Contact

Mehar Ali and Saad Ullah, Riphah Institute of Systems Engineering (RISE), Riphah International University, Islamabad, Pakistan. <!-- FILL: contact e-mail if you want one public -->
Please use GitHub issues for questions about the code.
