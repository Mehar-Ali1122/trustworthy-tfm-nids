# Provenance files

| File | Content |
|---|---|
| `CHECKPOINT_SHA256_nb07_A100.json` | File name, size and SHA-256 of the TabPFN v3.5 and TabICL v2 weights used (recorded on the A100 runtime, 3 Dec 2026). The weights themselves are not distributed. |
| `RAW_SOURCES_MD5.csv` | For each raw data file: folder, file name, size, date on Drive, MD5, SHA-256 and source URL. Written by `snippets/archive_and_raw_md5_cell.py` to `MyDrive/IDS_FM_trust/provenance/RAW_SOURCES_MD5.csv`. Included. |
| `ARCHIVES_SHA256.txt` | Name, size and SHA-256 of the two result archives deposited on Zenodo. Written by the same cell to `MyDrive/IDS_FM_trust/provenance/ARCHIVES_SHA256.txt`. Included. |
| `SHA256SUMS.txt` | SHA-256 of every file in this repository (regenerate with `find . -type f ! -path './.git/*' ! -name SHA256SUMS.txt -print0 \| sort -z \| xargs -0 sha256sum > provenance/SHA256SUMS.txt`). |
