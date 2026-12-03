# Licence for results, tables, figures and documentation

The documentation in this repository (README and `docs/`), the outputs stored in the executed notebooks, and the
result archives deposited on Zenodo (tables, figures, run records, predictions, statistics) are licensed under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

Attribution: Mehar Ali and Saad Ullah (2026), with a citation of the paper and of the Zenodo record.

The source code is licensed separately under the MIT licence (`LICENSE`).

## Third-party material (not covered by these licences)

- **Datasets** (CIC-IDS2017, the corrected CIC-IDS2017 of Engelen et al., NetFlow v3 UNSW-NB15 / ToN-IoT /
  CSE-CIC-IDS2018, UNSW-NB15): not redistributed here. Obtain them from their providers and follow their terms.
  The raw files and the data caches were excluded from the result archives; the archives hold derived records
  (split definitions, row indices, labels, model scores, attributions and aggregate statistics).
- **TabPFN**: the `tabpfn` package code is Apache-2.0; the TabPFN-2.5 and later model weights (v3.5 was used) are
  released by Prior Labs under non-commercial licences and require accepting the licence before download.
  The weights are **not** redistributed; only their file names and SHA-256 hashes are recorded
  (`provenance/CHECKPOINT_SHA256_nb07_A100.json`).
- **TabICL**: the package and the checkpoint `tabicl-classifier-v2-20260212.ckpt` are distributed by their authors
  under their own licence; the checkpoint is not redistributed.
- **XGBoost, LightGBM** and the other Python packages keep their own licences.
