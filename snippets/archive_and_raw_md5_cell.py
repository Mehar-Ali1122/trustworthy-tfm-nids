# Colab cell (CPU runtime is fine). Run once, after Notebooks 06 and 07.
# 1) records the raw-data sources: URL, file name, size, date on Drive, MD5 and SHA-256
# 2) zips the frozen folder and nb07_sizes, and prints the SHA-256 of each zip
# It never writes inside the frozen folder.
from google.colab import drive
drive.mount("/content/drive")
import hashlib, shutil, time, pandas as pd
from pathlib import Path

MY = Path("/content/drive/MyDrive")
ROOT = MY / "IDS_FM_trust"
FROZEN = MY / "IDS_FM_trust_FROZEN_2026-12-02"
PROV = ROOT / "provenance"; PROV.mkdir(exist_ok=True)

def hashes(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()

# ---- 1. raw-data provenance (download pages as used by Notebook 01)
SOURCES = {
    "cic2017_original": "https://cicresearch.ca/CICDataset/CIC-IDS-2017/download.php?file=CIC-IDS-2017%2FCSVs%2FGeneratedLabelledFlows.zip",
    "cic2017_corrected": "https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip",
    "netflow_v3": "https://staff.itee.uq.edu.au/marius/NIDS_datasets/ (NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3)",
    "unsw_nb15_official": "https://research.unsw.edu.au/projects/unsw-nb15-dataset (SharePoint 'HERE' link)",
}
rows = []
for sub in sorted(p for p in (ROOT / "raw").iterdir() if p.is_dir()):
    for f in sorted(x for x in sub.rglob("*") if x.is_file()):
        md5, sha = hashes(f)
        rows.append(dict(folder=sub.name, file=str(f.relative_to(ROOT / "raw")), bytes=f.stat().st_size,
                         modified_on_drive_utc=time.strftime("%Y-%m-%d", time.gmtime(f.stat().st_mtime)),
                         md5=md5, sha256=sha, source=SOURCES.get(sub.name, "")))
        print(f"{rows[-1]['file'][:60]:60s} {rows[-1]['bytes']/1e9:6.2f} GB  md5 {md5}")
RAW = pd.DataFrame(rows)
RAW.to_csv(PROV / "RAW_SOURCES_MD5.csv", index=False)
print("\n->", PROV / "RAW_SOURCES_MD5.csv")

# ---- 2. zip archives (built on the Colab disk, then copied to Drive as single files)
for src, name in [(FROZEN, "IDS_FM_trust_FROZEN_2026-12-02"), (ROOT / "nb07_sizes", "IDS_FM_trust_nb07_sizes_2026-12-03")]:
    t0 = time.time()
    z = shutil.make_archive(f"/content/{name}", "zip", root_dir=src.parent, base_dir=src.name)
    md5, sha = hashes(z)
    shutil.copy(z, MY / Path(z).name)
    print(f"{Path(z).name}: {Path(z).stat().st_size/1e9:.2f} GB, sha256 {sha}  ({(time.time()-t0)/60:.1f} min) -> MyDrive/")
    with open(PROV / "ARCHIVES_SHA256.txt", "a") as fh:
        fh.write(f"{Path(z).name}\t{Path(z).stat().st_size}\t{sha}\n")
print("\nDone. Download the two .zip files from MyDrive (right-click > Download) and keep them on a second disk.")
