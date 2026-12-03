"""ids_common.py: shared data loading, leakage audit and split code.

Used by Notebook 01 (data and leakage audit) and imported by later notebooks so
that every notebook sees exactly the same rows, labels, feature sets and splits.

Conventions
-----------
* Every canonical dataset is a pandas DataFrame with feature columns plus meta
  columns whose names start with "__":
    __row       int64   stable row id (position after loading, before any filtering)
    __y_fine    str     original class label, normalised (whitespace, unicode dashes)
    __y_family  str     attack family (coarse label used for stratification and LOFO)
    __y_bin     int8    0 = benign, 1 = attack
    __ts        int64   flow start time in ms since epoch (-1 if unavailable)
    __period    str     day name (CIC-IDS2017) or '' when not applicable
    __file      str     source file name
* Identifier columns are renamed to id_src_ip, id_dst_ip, id_src_port,
  id_dst_port, id_ts, id_flow (+ id_other for dataset-specific suspects) and are
  never part of the default ("no_id") feature set.
* Split files store (row, part) with part 0 = train, 1 = calibration, 2 = test.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN, CAL, TEST = 0, 1, 2
# Version of the split-making code (dedup, grouping, split_* functions). Saved split files record it and
# are recomputed when it changes. Bump it whenever split logic changes; other edits to this file
# (probes, loaders' messages) do not invalidate saved splits. Value = library hash when splits last changed.
SPLIT_CODE_VERSION = "v6-2026-11-27"
PART_NAMES = {TRAIN: "train", CAL: "cal", TEST: "test"}
META_PREFIX = "__"


class LeakageError(AssertionError):
    """A split violates a property that must hold by construction (e.g. a deduplicated test row
    has an exact copy in training). The notebook stops on this error; every other error is
    recorded as a warning and the run continues with the next step or dataset."""


class EmptySplitError(ValueError):
    """A split cannot be built because a required part (train or test) would be empty."""

# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_label(s: pd.Series) -> pd.Series:
    """Normalise label strings: any non-ASCII char (CIC-IDS2017 uses a mangled en dash
    in 'Web Attack – Brute Force') becomes '-', whitespace collapsed and stripped."""
    if not isinstance(s.dtype, pd.CategoricalDtype):
        codes, uniq = pd.factorize(s.astype(str))
    else:
        codes, uniq = s.cat.codes.to_numpy(), s.cat.categories.astype(str)
        if (codes < 0).any():
            raise ValueError("missing label values")
    u = pd.Series(np.asarray(uniq, dtype=object))   # normalise each distinct label once
    u = u.str.replace(r"[^\x00-\x7F]+", "-", regex=True)
    u = u.str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.Series(u.to_numpy()[codes], index=s.index)


def _ip_to_int_unique(u: pd.Series) -> np.ndarray:
    parts = u.astype(str).str.strip().str.extract(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
    parts = parts.apply(pd.to_numeric, errors="coerce")
    return (parts[0] * 2**24 + parts[1] * 2**16 + parts[2] * 2**8 + parts[3]).to_numpy("float64")


def ip_to_int(s: pd.Series) -> pd.Series:
    """IPv4 dotted string -> float64 integer value (NaN for anything that is not IPv4, e.g. IPv6).
    Parsed once per distinct address (a few thousand) instead of once per row (tens of millions)."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        codes, uniq = s.cat.codes.to_numpy(), pd.Series(s.cat.categories)
    else:
        codes, uniq = pd.factorize(s, use_na_sentinel=True)
        uniq = pd.Series(uniq)
    vals = np.append(_ip_to_int_unique(uniq), np.nan)      # code -1 (missing) -> NaN
    return pd.Series(vals[codes], index=s.index)


def cap_per_class(d: pd.DataFrame, label_col: str, cap, seed=0) -> pd.DataFrame:
    """Keep at most `cap` random rows of each class (all rows of smaller classes), in original
    row order. Used only by the smoke test, so that rare classes are always included."""
    if cap is None or len(d) == 0:
        return d
    rng = np.random.default_rng(seed)
    codes = pd.factorize(d[label_col].astype(str))[0]
    keep = np.zeros(len(d), bool)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    for idx in np.split(order, bounds):
        keep[idx if len(idx) <= cap else rng.choice(idx, cap, replace=False)] = True
    return d[keep]


def to_numeric_keep_dtype(x: pd.Series) -> pd.Series:
    """Numeric version of a column without upcasting columns that are already numeric
    (pd.to_numeric(...).astype('float64') on every column doubles peak memory)."""
    if pd.api.types.is_numeric_dtype(x) and not isinstance(x.dtype, pd.CategoricalDtype):
        return x
    return pd.to_numeric(x, errors="coerce")


def meta_cols(df):
    return [c for c in df.columns if c.startswith(META_PREFIX)]


# --------------------------------------------------------------------------
# Dataset specification
# --------------------------------------------------------------------------

@dataclass
class DatasetSpec:
    name: str
    features_noid: list            # numeric features used by default
    id_features: list              # numeric identifier features for the "with_id" ablation
    categorical: list = field(default_factory=list)  # subset of features_noid that is categorical
    has_time: bool = True
    notes: list = field(default_factory=list)

    def feature_set(self, which="no_id"):
        if which == "no_id":
            return list(self.features_noid)
        if which == "with_id":
            return list(self.features_noid) + list(self.id_features)
        if which == "id_only":
            return list(self.id_features)
        raise ValueError(which)

    def to_json(self):
        return dict(name=self.name, features_noid=self.features_noid, id_features=self.id_features,
                    categorical=self.categorical, has_time=self.has_time, notes=self.notes)


# Column aliases -> canonical identifier names. Matching is done on a
# lower-cased, space/underscore-stripped version of the header.
_ID_ALIASES = {
    "flowid": "id_flow",
    "sourceip": "id_src_ip", "srcip": "id_src_ip", "ipv4srcaddr": "id_src_ip",
    "destinationip": "id_dst_ip", "dstip": "id_dst_ip", "ipv4dstaddr": "id_dst_ip",
    "sourceport": "id_src_port", "srcport": "id_src_port", "l4srcport": "id_src_port",
    "destinationport": "id_dst_port", "dstport": "id_dst_port", "l4dstport": "id_dst_port",
    "timestamp": "id_ts", "flowstartmilliseconds": "id_ts",
    "flowendmilliseconds": "id_ts_end",
}


def _key(c):
    return re.sub(r"[\s_\-\.]", "", str(c)).lower()


def canonicalise_columns(df):
    df.columns = [str(c).strip() for c in df.columns]
    ren = {c: _ID_ALIASES[_key(c)] for c in df.columns if _key(c) in _ID_ALIASES}
    return df.rename(columns=ren)


# --------------------------------------------------------------------------
# CIC-IDS2017 (original "GeneratedLabelledFlows"/TrafficLabelling CSVs and the
# Engelen et al. 2021 corrected re-extraction)
# --------------------------------------------------------------------------

CIC2017_DAYS = {  # capture dates per the dataset description (UNB CIC); local lab time
    "monday": "2017-07-03", "tuesday": "2017-07-04", "wednesday": "2017-07-05",
    "thursday": "2017-07-06", "friday": "2017-07-07",
}


def cic_family(label: pd.Series) -> pd.Series:
    """Map normalised CIC-IDS2017 labels to attack families. Order matters
    ('attempted' before everything, 'ddos' before 'dos')."""
    low = label.str.lower()
    fam = pd.Series("UNMAPPED", index=label.index, dtype=object)
    rules = [
        (low.str.contains("attempted"), "Attempted"),
        (low.str.contains("benign"), "Benign"),
        (low.str.contains("ddos"), "DDoS"),
        (low.str.contains("dos"), "DoS"),
        (low.str.contains("portscan") | low.str.contains("port scan"), "PortScan"),
        (low.str.contains("patator"), "BruteForce"),
        (low.str.contains("web"), "WebAttack"),
        (low.str.contains("infiltration") | low.str.contains("infilteration"), "Infiltration"),
        (low.str.contains("heartbleed"), "Heartbleed"),
        (low.str.contains("bot"), "Bot"),
    ]
    assigned = pd.Series(False, index=label.index)
    for mask, name in rules:
        m = mask & ~assigned
        fam[m] = name
        assigned |= m
    return fam


_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?\s*([AaPp][Mm])?")


def _cic_time_from_strings(ts: pd.Series, date_str: str, pm_hour_threshold: int):
    """Build epoch-ms timestamps from CIC time strings using the file's capture date.

    The original CSVs mix formats (e.g. '3/7/2017 8:55' and '7/7/2017 3:30' where
    afternoon hours are written without AM/PM). GUESS (documented heuristic): lab
    traffic ran roughly 08:00-18:00, so an hour < pm_hour_threshold without an AM/PM
    marker is shifted by +12 h. The number of shifted rows is returned for the report.
    Each distinct string is parsed once (a capture day has about 30k distinct minutes).
    """
    codes, uniq = pd.factorize(ts.astype(str))
    ext = pd.Series(uniq, dtype=object).str.extract(_TIME_RE)
    h = pd.to_numeric(ext[0], errors="coerce")
    m = pd.to_numeric(ext[1], errors="coerce")
    s = pd.to_numeric(ext[2], errors="coerce").fillna(0)
    ampm = ext[3].str.lower()
    pm = ampm.eq("pm") & (h < 12)
    am12 = ampm.eq("am") & (h == 12)
    h = h.where(~pm, h + 12).where(~am12, 0)
    shift = (ampm.isna() & (h < pm_hour_threshold)).to_numpy()
    h = h.where(~shift, h + 12)
    base = pd.Timestamp(date_str).value // 10**6
    ms_u = (base + ((h * 3600 + m * 60 + s) * 1000)).fillna(-1).to_numpy("int64")
    bad_u = h.isna().to_numpy()
    ms = pd.Series(ms_u[codes], index=ts.index)
    return ms, int(shift[codes].sum()), int(bad_u[codes].sum())


def _day_from_filename(name):
    low = name.lower()
    for d in CIC2017_DAYS:
        if d in low:
            return d
    return ""


def load_cic2017(csv_dir, variant: str, attempted_policy="own_class", pm_hour_threshold=8,
                 log=print, sample_per_class=None):
    """Load all CSVs in csv_dir (one or more per weekday) into the canonical frame.

    variant: 'original' or 'corrected' (only used for naming and notes).
    sample_per_class: smoke test only; keep at most this many random rows per class.
    attempted_policy (corrected release only): 'own_class' keeps 'X - Attempted'
      flows as family 'Attempted' with __y_bin = 0; 'drop' removes them;
      'attack' keeps them as family 'Attempted' with __y_bin = 1.
    """
    files = (sorted(Path(f) for f in csv_dir) if isinstance(csv_dir, (list, tuple))
             else sorted(Path(csv_dir).rglob("*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in {csv_dir}")
    frames, notes = [], []
    shifted_total = 0
    for f in files:
        d = pd.read_csv(f, encoding="latin-1", low_memory=False, skipinitialspace=True)
        d = canonicalise_columns(d)
        lab = [c for c in d.columns if c.lower() == "label"]
        if len(lab) != 1:
            raise ValueError(f"{f.name}: expected one 'Label' column, found {lab}")
        d = d.rename(columns={lab[0]: "__label_raw"})
        n0 = len(d)
        d = d.dropna(how="all")
        d = d[d["__label_raw"].notna()]
        if len(d) < n0:
            notes.append(f"{f.name}: dropped {n0 - len(d)} empty rows")
        if len(d) == 0:
            raise ValueError(f"{f.name}: no rows with a label (wrong file?)")
        if sample_per_class:
            d = cap_per_class(d, "__label_raw", sample_per_class)
        day = _day_from_filename(f.name)
        d["__period"] = day
        d["__file"] = f.name
        if "id_ts" in d.columns:
            if day:
                ms, shifted, bad = _cic_time_from_strings(d["id_ts"], CIC2017_DAYS[day], pm_hour_threshold)
                shifted_total += shifted
                if shifted:
                    notes.append(f"{f.name}: {shifted} timestamps without AM/PM shifted +12h (heuristic)")
                if bad:
                    notes.append(f"{f.name}: {bad} unparseable timestamps")
            else:
                t = pd.to_datetime(d["id_ts"], errors="coerce", format="mixed", dayfirst=True)
                ms = pd.Series(np.where(t.notna(), t.to_numpy("datetime64[ms]").astype("int64"), -1), index=d.index)
                notes.append(f"{f.name}: weekday not in file name; parsed full datetime (check!)")
            d["__ts"] = ms.values
        else:
            d["__ts"] = -1
            notes.append(f"{f.name}: no timestamp column")
        frames.append(d)
        log(f"  {f.name}: {len(d):,} rows, {d.shape[1]} cols, day={day or '?'}")
    cols0 = list(frames[0].columns)
    for f, d in zip(files, frames):
        if list(d.columns) != cols0:
            diff = set(d.columns) ^ set(cols0)
            notes.append(f"{f.name}: column set differs from first file: {sorted(diff)[:10]}")
    df = pd.concat(frames, ignore_index=True, sort=False)
    del frames
    df["__y_fine"] = norm_label(df.pop("__label_raw"))
    df["__y_family"] = cic_family(df["__y_fine"])
    unm = df.loc[df["__y_family"] == "UNMAPPED", "__y_fine"].unique()
    if len(unm):
        raise ValueError(f"Unmapped labels, extend cic_family(): {list(unm)[:20]}")
    df["__y_bin"] = (df["__y_family"] != "Benign").astype("int8")
    if (df["__y_family"] == "Attempted").any():
        n_att = int((df["__y_family"] == "Attempted").sum())
        if attempted_policy == "drop":
            df = df[df["__y_family"] != "Attempted"].reset_index(drop=True)
            notes.append(f"dropped {n_att} 'Attempted' flows (attempted_policy=drop)")
        elif attempted_policy == "own_class":
            df.loc[df["__y_family"] == "Attempted", "__y_bin"] = 0
            notes.append(f"{n_att} 'Attempted' flows kept as family 'Attempted', binary label 0")
        elif attempted_policy == "attack":
            notes.append(f"{n_att} 'Attempted' flows kept as family 'Attempted', binary label 1")
        else:
            raise ValueError(attempted_policy)
    df["__row"] = np.arange(len(df), dtype=np.int64)

    # Duplicated header in the original release: 'Fwd Header Length' appears twice
    # (pandas renames the second to 'Fwd Header Length.1'). Drop exact copies.
    for c in [c for c in df.columns if re.search(r"\.\d+$", c)]:
        base = re.sub(r"\.\d+$", "", c)
        if base in df.columns and df[base].equals(df[c]):
            df = df.drop(columns=c)
            notes.append(f"dropped duplicated column '{c}' (identical to '{base}')")

    # Identifier numeric versions for the with_id ablation
    id_feats = []
    for c in ["id_src_port", "id_dst_port"]:
        if c in df.columns:
            df[c] = to_numeric_keep_dtype(df[c])
            id_feats.append(c)
    for c in ["id_src_ip", "id_dst_ip"]:
        if c in df.columns:
            df[c + "_int"] = ip_to_int(df[c]).astype("float64")
            id_feats.append(c + "_int")
    if (df["__ts"] >= 0).any():
        # time of day in seconds: an identifier-like shortcut (attacks were scheduled)
        df["id_time_of_day"] = ((df["__ts"] // 1000) % 86400).astype("float32").where(df["__ts"] >= 0)
        id_feats.append("id_time_of_day")

    non_feature = set(meta_cols(df)) | {c for c in df.columns if c.startswith("id_")}
    feats = []
    for c in df.columns:
        if c in non_feature:
            continue
        x = to_numeric_keep_dtype(df[c])
        n_bad = int(x.isna().sum() - df[c].isna().sum())
        if n_bad > 0.5 * len(df):
            notes.append(f"column '{c}' is non-numeric; excluded from features")
            continue
        if n_bad:
            notes.append(f"column '{c}': {n_bad} non-numeric cells set to NaN")
        df[c] = x
        feats.append(c)
    if not feats:
        raise ValueError("no numeric feature columns found (wrong files?)")
    # Protocol is a legitimate flow attribute, not an identifier; keep it as a feature.
    spec = DatasetSpec(name=f"cic2017_{variant}", features_noid=feats, id_features=id_feats,
                       categorical=[c for c in feats if c.lower() == "protocol"],
                       has_time=bool((df["__ts"] >= 0).any()), notes=notes)
    return df, spec


# Reference counts for the sanity check of the loaded CIC-IDS2017 files.
# 'original': Table I ('Original' column) of Engelen, Rimmer & Joosen (2021), "Troubleshooting an
#   Intrusion Detection Dataset: the CICIDS2017 Case Study", IEEE Security and Privacy Workshops (SPW).
# 'final' and 'attempted': the 'Dataset composition' table on the authors' download page
#   (intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html, saved 2026-11-25), which
#   corrects the paper: Attempted total is 9,103 (not 447,362) and Benign is 1,657,069. The page says
#   these counts exclude corrupted rows and rows with NaN features. PortScan has no Attempted count (N/A).
ENGELEN2021_TABLE1 = pd.DataFrame({
    "label": ["BENIGN", "FTP-Patator", "SSH-Patator", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest",
              "DoS slowloris", "Heartbleed", "Web Attack - Brute Force", "Web Attack - XSS",
              "Web Attack - SQL Injection", "Infiltration", "Bot", "PortScan", "DDoS"],
    "family": ["Benign", "BruteForce", "BruteForce", "DoS", "DoS", "DoS", "DoS", "Heartbleed",
               "WebAttack", "WebAttack", "WebAttack", "Infiltration", "Bot", "PortScan", "DDoS"],
    "original": [2271326, 7934, 5898, 10293, 230124, 5499, 5791, 11, 1507, 652, 21, 36, 1956, 158842, 128022],
    "final": [1657069, 3973, 2980, 7567, 158469, 1742, 4001, 11, 151, 27, 12, 32, 738, 159023, 95123],
    "attempted": [0, 11, 8, 80, 579, 3367, 1706, 0, 1214, 652, 0, 16, 1470, 0, 0],
})


# --------------------------------------------------------------------------
# NetFlow v3 (Luay et al. 2025, arXiv:2503.04404) and UNSW-NB15 official split
# --------------------------------------------------------------------------

NETFLOW_ID_COLS = ["id_src_ip", "id_dst_ip", "id_src_port", "id_dst_port", "id_ts", "id_ts_end"]
# GUESS: DNS_QUERY_ID is a random DNS transaction id, i.e. an identifier rather than
# a behavioural feature. Treated as an identifier (moved to the with_id set).
NETFLOW_SUSPECT_ID = ["DNS_QUERY_ID"]


def load_netflow_v3(csv_path, name, log=print, chunksize=2_000_000, sample_per_class=None):
    """Load a NetFlow v3 CSV in row chunks. Each chunk is reduced to lossless compact dtypes and
    IP strings become categories before the next chunk is read, so peak memory stays close to the
    size of the final compact frame (ToN-IoT v3 has about 27.5 million rows).
    sample_per_class: smoke test only; keep at most this many random rows per class."""
    if isinstance(csv_path, (list, tuple)):
        files = [Path(f) for f in csv_path]
    elif Path(csv_path).is_dir():
        files = sorted(Path(csv_path).rglob("*.csv"))
    else:
        files = [Path(csv_path)]
    if not files:
        raise FileNotFoundError(csv_path)
    chunks, cats, notes = [], {}, []
    label_cols = None
    for f in files:
        n_f = 0
        for i, d in enumerate(pd.read_csv(f, chunksize=chunksize, low_memory=False)):
            d = canonicalise_columns(d)
            if label_cols is None:
                low = {c.lower(): c for c in d.columns}
                if "label" not in low or "attack" not in low:
                    raise ValueError(f"{name}: expected 'Label' and 'Attack' columns in {f.name}; "
                                     f"last columns are {list(d.columns)[-6:]}")
                label_cols = (low["label"], low["attack"])
            n_f += len(d)
            yb = pd.to_numeric(d[label_cols[0]], errors="coerce")
            if yb.isna().any() or not yb.isin([0, 1]).all():
                bad = d.loc[yb.isna() | ~yb.isin([0, 1]), label_cols[0]].unique()[:10]
                raise ValueError(f"{name}: 'Label' must be 0 or 1; {f.name} has {[str(x) for x in bad]}")
            if d[label_cols[1]].isna().any():
                raise ValueError(f"{name}: {int(d[label_cols[1]].isna().sum())} rows without an 'Attack' value in {f.name}")
            if sample_per_class:
                d = cap_per_class(d, label_cols[1], sample_per_class, seed=i)
            d["__file"] = f.name
            for c in ["id_src_ip", "id_dst_ip", label_cols[1], "__file"]:
                if c in d.columns:
                    cats.setdefault(c, []).append(d.pop(c).astype(str).astype("category"))
            for c in d.columns:
                x = to_numeric_keep_dtype(d[c])
                bad = int(x.isna().sum() - d[c].isna().sum())
                if bad > 0.5 * max(1, d[c].notna().sum()):
                    raise ValueError(f"{name}: column '{c}' is not numeric (e.g. {d[c].dropna().iloc[0]!r}); "
                                     f"the loader expects the 53 numeric NetFlow v3 fields")
                if bad:
                    notes.append(f"{f.name} chunk {i}: column '{c}': {bad} non-numeric cells set to NaN")
                d[c] = x
            compact_frame(d, list(d.columns))
            chunks.append(d)
        log(f"  {f.name}: {n_f:,} rows read" + (f", {sum(len(c) for c in chunks):,} kept (smoke test)" if sample_per_class else ""))
    from pandas.api.types import union_categoricals
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    for c, parts in cats.items():
        df[c] = pd.Series(union_categoricals(parts), index=df.index)
    del cats
    if sample_per_class:   # chunk-wise caps can exceed the cap in total; cap again
        df = cap_per_class(df, label_cols[1], sample_per_class).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"{name}: no rows")
    ybin = pd.to_numeric(df.pop(label_cols[0]), errors="coerce")
    if ybin.isna().any() or not set(np.unique(ybin)) <= {0, 1}:
        raise ValueError(f"{name}: 'Label' must be 0/1; found {pd.unique(ybin)[:10]}")
    att = norm_label(df.pop(label_cols[1]))
    df["__y_fine"] = att
    df["__y_family"] = att
    df["__y_bin"] = ybin.astype("int8")
    incons = int(((att.str.lower() == "benign") != (ybin == 0)).sum())
    if incons:
        notes.append(f"{incons} rows where Attack=='Benign' disagrees with Label==0")
    if "id_ts" in df.columns:
        df["__ts"] = pd.to_numeric(df["id_ts"], errors="coerce").fillna(-1).astype("int64")
    else:
        df["__ts"] = -1
        notes.append("no FLOW_START_MILLISECONDS column found")
    df["__period"] = ""
    df["__row"] = np.arange(len(df), dtype=np.int64)
    for c in NETFLOW_SUSPECT_ID:
        if c in df.columns:
            df = df.rename(columns={c: "id_" + c.lower()})
    id_feats = []
    for c in ["id_src_port", "id_dst_port", "id_dns_query_id"]:
        if c in df.columns:
            df[c] = to_numeric_keep_dtype(df[c])
            id_feats.append(c)
    for c in ["id_src_ip", "id_dst_ip"]:
        if c in df.columns:
            df[c + "_int"] = ip_to_int(df[c])
            id_feats.append(c + "_int")
    for c in ["id_ts", "id_ts_end"]:
        if c in df.columns:
            df[c] = to_numeric_keep_dtype(df[c])
            id_feats.append(c)
    non_feature = set(meta_cols(df)) | {c for c in df.columns if c.startswith("id_")}
    feats = []
    for c in df.columns:
        if c in non_feature:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype):
            notes.append(f"column '{c}' is non-numeric; excluded")
            continue
        feats.append(c)
    if not feats:
        raise ValueError(f"{name}: no numeric feature columns found")
    # GUESS: PROTOCOL, L7_PROTO, ICMP_TYPE, ICMP_IPV4_TYPE, DNS_QUERY_TYPE and
    # FTP_COMMAND_RET_CODE are codes; flagged as categorical for models that care.
    cat = [c for c in feats if c in {"PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE",
                                      "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"}]
    spec = DatasetSpec(name=name, features_noid=feats, id_features=id_feats, categorical=cat,
                       has_time=bool((df["__ts"] >= 0).any()), notes=notes)
    return df, spec


def load_unsw_official(train_csv, test_csv, log=print):
    """UNSW-NB15 official partition files (UNSW_NB15_training-set.csv /
    UNSW_NB15_testing-set.csv). No timestamps or IPs in these files."""
    parts = []
    for p, part in [(train_csv, TRAIN), (test_csv, TEST)]:
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        d["__official_part"] = part
        d["__file"] = Path(p).name
        parts.append(d)
        log(f"  {Path(p).name}: {len(d):,} rows")
    df = pd.concat(parts, ignore_index=True)
    notes = []
    if "id" in df.columns:
        df = df.drop(columns="id")
        notes.append("dropped row-number column 'id'")
    cat = norm_label(df.pop("attack_cat").fillna("Normal"))
    df["__y_fine"] = cat
    df["__y_family"] = cat
    df["__y_bin"] = pd.to_numeric(df.pop("label")).astype("int8")
    df["__ts"] = -1
    df["__period"] = ""
    df["__row"] = np.arange(len(df), dtype=np.int64)
    catcols = [c for c in ["proto", "service", "state"] if c in df.columns]
    for c in catcols:  # integer codes; the mapping is data-independent (sorted union of strings)
        cats = sorted(df[c].astype(str).unique())
        df[c] = pd.Categorical(df[c].astype(str), categories=cats).codes.astype("float64")
    feats = [c for c in df.columns if not c.startswith(META_PREFIX)]
    for c in feats:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    spec = DatasetSpec(name="unsw_nb15_official", features_noid=feats, id_features=[],
                       categorical=catcols, has_time=False, notes=notes)
    return df, spec


# --------------------------------------------------------------------------
# Schema audit
# --------------------------------------------------------------------------

def take(df, cols, rows=None, dtype="float64"):
    """Rows first, then columns: avoids pandas copying every row of the selected columns
    (df[cols] on a 27M-row frame is a multi-GB copy). rows are positions (== __row)."""
    sub = df.iloc[np.sort(rows)] if rows is not None else df
    return sub[cols].to_numpy(dtype=dtype, na_value=np.nan)


def compact_frame(df, cols):
    """Lossless downcast of numeric columns, in place: integral columns without NaN go to the
    smallest integer type; float columns go to float32 only where every value survives the
    round trip exactly. Hashes and duplicate counts are unchanged because hashing converts back
    to float64 first."""
    before = df.memory_usage(deep=False).sum()
    for c in cols:
        x = df[c]
        if not pd.api.types.is_numeric_dtype(x) or isinstance(x.dtype, pd.CategoricalDtype):
            continue
        v = x.to_numpy()
        if v.dtype.kind in "iu":
            df[c] = pd.to_numeric(x, downcast="integer")
            continue
        if v.dtype.kind == "f":
            fin = np.isfinite(v)
            if fin.all() and np.array_equal(v, np.round(v)) and (len(v) == 0 or (np.abs(v).max() < 2**62)):
                df[c] = pd.to_numeric(v.astype(np.int64), downcast="integer")
            elif v.dtype != np.float32:
                v32 = v.astype(np.float32)
                if np.array_equal(v32.astype(np.float64), v, equal_nan=True):
                    df[c] = v32
    return before, df.memory_usage(deep=False).sum()


def schema_audit(df, spec, chunk=2_000_000):
    """Per-feature NaN/inf/negative counts and row-level NaN/inf counts, computed in row
    chunks so memory stays bounded on 20M+ row datasets."""
    feats = spec.features_noid
    n_inf = np.zeros(len(feats), np.int64); n_nan = n_inf.copy(); n_neg = n_inf.copy()
    rows_nan = rows_inf = 0
    for i in range(0, len(df), chunk):
        arr = df.iloc[i:i + chunk][feats].to_numpy(dtype="float64", na_value=np.nan)
        isn, isi = np.isnan(arr), np.isinf(arr)
        n_nan += isn.sum(0); n_inf += isi.sum(0); n_neg += (arr < 0).sum(0)
        rows_nan += int(isn.any(1).sum()); rows_inf += int(isi.any(1).sum())
        del arr, isn, isi
    nun = np.array([df[c].nunique(dropna=False) for c in feats])
    col = pd.DataFrame({"feature": feats, "n_nan": n_nan, "n_inf": n_inf,
                        "n_negative": n_neg, "n_unique": nun})
    # identical columns (exact copies under a different name)
    hashes = {c: pd.util.hash_pandas_object(df[c], index=False).sum() for c in feats}
    inv = {}
    for c, h in hashes.items():
        inv.setdefault(h, []).append(c)
    identical = [g for g in inv.values() if len(g) > 1]
    summary = dict(dataset=spec.name, n_rows=len(df), n_features_noid=len(feats),
                   n_id_features=len(spec.id_features), rows_with_nan=rows_nan, rows_with_inf=rows_inf,
                   constant_features=int((nun <= 1).sum()), identical_feature_groups=len(identical))
    return summary, col, identical


def finite_rows(df, cols, chunk=2_000_000):
    out = np.empty(len(df), bool)
    for i in range(0, len(df), chunk):
        out[i:i + chunk] = np.isfinite(df.iloc[i:i + chunk][cols].to_numpy(dtype="float64", na_value=np.nan)).all(1)
    return out


def class_table(df):
    t = (df.groupby(["__y_family", "__y_fine"]).size().rename("n").reset_index()
         .sort_values("n", ascending=False))
    t["share"] = t["n"] / len(df)
    return t


def class_time_table(df):
    """First/last timestamp per class and period, to see which families occur when."""
    d = df[["__ts", "__y_fine", "__period"]]          # only the needed columns (no full-frame copy)
    d = d[d["__ts"] >= 0]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("__y_fine")["__ts"]
    t = pd.DataFrame({"n": g.size(), "first": pd.to_datetime(g.min(), unit="ms"),
                      "last": pd.to_datetime(g.max(), unit="ms")})
    if (d["__period"] != "").any():
        t["periods"] = d.groupby("__y_fine")["__period"].agg(lambda s: ",".join(sorted(set(s))))
    return t.sort_values("first")


# --------------------------------------------------------------------------
# Row hashing, exact and near duplicates
# --------------------------------------------------------------------------

def _clean_float(X):
    a = X.to_numpy(dtype="float64", na_value=np.nan, copy=True)
    a += 0.0  # -0.0 -> 0.0
    return a


def row_hash(X: pd.DataFrame, cols=None, rows=None) -> np.ndarray:
    """64-bit hash of each row's values (NaN-consistent). Collision probability for
    n rows is about n^2 / 2^65 (~1e-5 at 20M rows): negligible for counting.
    Pass the full frame with cols (and optionally row positions) rather than df[cols],
    so no full-size copy is made."""
    return _chunked_hash(X, None, cols=cols, rows=rows)


def _chunked_hash(X, k, chunk=2_000_000, cols=None, rows=None):
    """Hash rows in chunks to bound peak memory on 20M+ row datasets."""
    n = len(X) if rows is None else len(rows)
    out = np.empty(n, dtype=np.uint64)
    for i in range(0, n, chunk):
        sub = X.iloc[i:i + chunk] if rows is None else X.iloc[rows[i:i + chunk]]
        a = _clean_float(sub if cols is None else sub[cols])
        if k is not None:
            a = quantise_sigfig(a, k)
        out[i:i + chunk] = pd.util.hash_pandas_object(pd.DataFrame(a), index=False).to_numpy()
    return out


def quantise_sigfig(a: np.ndarray, k: int) -> np.ndarray:
    """Round every value to k significant figures (0, NaN and inf left as is)."""
    out = a.copy()
    fin = np.isfinite(out) & (out != 0)
    x = out[fin]
    mag = np.floor(np.log10(np.abs(x)))
    scale = 10.0 ** (k - 1 - mag)
    out[fin] = np.round(x * scale) / scale
    return out


def near_hash(X: pd.DataFrame, k: int, cols=None) -> np.ndarray:
    """Near-duplicate key: hash after rounding each feature to k significant figures.
    GUESS: there is no standard definition of a near-duplicate flow; we therefore
    report k = 4, 3, 2 as a sensitivity analysis and use NEAR_DUP_SIGFIG for splits."""
    return _chunked_hash(X, k, cols=cols)


def dup_stats(h: np.ndarray, y: pd.Series):
    """Exact-duplicate statistics for keys h (one per row) with labels y."""
    s = pd.DataFrame({"h": h, "y": np.asarray(y)})
    g = s.groupby("h")["y"]
    size = g.transform("size").to_numpy()
    nun = g.transform("nunique").to_numpy()
    n = len(s)
    n_unique = int(s["h"].nunique())
    redundant = s.duplicated(["h", "y"]).to_numpy()  # copy of an earlier (row, label) pair
    per_class = (pd.DataFrame({"y": s["y"], "redundant": redundant, "conflict": nun > 1})
                 .groupby("y").agg(n=("redundant", "size"), redundant=("redundant", "sum"),
                                   in_conflict_group=("conflict", "sum")))
    per_class["redundant_share"] = per_class["redundant"] / per_class["n"]
    summary = dict(n_rows=n, n_unique_vectors=n_unique,
                   redundant_rows=int(n - n_unique), redundant_share=float((n - n_unique) / n),
                   rows_in_dup_groups=int((size > 1).sum()),
                   redundant_same_label_rows=int(redundant.sum()),
                   conflict_groups=int(s.loc[nun > 1, "h"].nunique()),
                   rows_in_conflict_groups=int((nun > 1).sum()))
    return summary, per_class.reset_index()


def dedup_keep_mask(h, y, ts=None, conflict_policy="drop"):
    """Mask of rows kept after exact deduplication.

    Keeps the earliest occurrence (by ts, then row order) of each (vector, label) pair.
    conflict_policy: 'drop' removes every row whose vector carries more than one label
    (irreducible label noise); 'majority' keeps the earliest row of the majority label.
    """
    n = len(h)
    order = np.lexsort((np.arange(n), ts)) if ts is not None else np.arange(n)
    s = pd.DataFrame({"h": h[order], "y": np.asarray(y)[order]})
    keep_sorted = ~s.duplicated(["h", "y"]).to_numpy()
    nun = s.groupby("h")["y"].transform("nunique").to_numpy()
    if conflict_policy == "drop":
        keep_sorted &= nun == 1
    elif conflict_policy == "majority":
        cnt = s.groupby(["h", "y"])["y"].transform("size").to_numpy()
        mx = s.assign(c=cnt).groupby("h")["c"].transform("max").to_numpy()
        is_major = cnt == mx
        # among tied majority labels keep the first label encountered
        first_major = ~s.assign(m=is_major)[is_major].duplicated("h")
        km = np.zeros(n, bool)
        km[first_major.index[first_major.to_numpy()]] = True
        keep_sorted &= km
    else:
        raise ValueError(conflict_policy)
    keep = np.empty(n, bool)
    keep[order] = keep_sorted
    return keep


def pair_key(h, y_codes):
    """Combine a row hash with an integer label into one uint64 key (wrap-around ok)."""
    with np.errstate(over="ignore"):
        return h * np.uint64(1000003) + np.asarray(y_codes, dtype=np.uint64)


def overlap_stats(h, y, train_idx, test_idx):
    """Share of test rows whose vector (h) also appears in train, with same/other label."""
    y = np.asarray(y)
    codes = pd.factorize(y)[0]
    in_train = np.isin(h[test_idx], h[train_idx])
    pk = pair_key(h, codes)
    same = np.isin(pk[test_idx], pk[train_idx])
    out = dict(n_train=int(len(train_idx)), n_test=int(len(test_idx)),
               test_in_train=int(in_train.sum()), test_in_train_share=float(in_train.mean()) if len(test_idx) else np.nan,
               test_in_train_same_label=int(same.sum()),
               test_in_train_other_label_only=int((in_train & ~same).sum()))
    per_class = (pd.DataFrame({"y": y[test_idx], "in_train": in_train})
                 .groupby("y")["in_train"].agg(["size", "sum", "mean"])
                 .rename(columns={"size": "n_test", "sum": "in_train", "mean": "in_train_share"}))
    return out, per_class.reset_index()


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def stratified_parts(labels, fracs, rng, min_per_part=1):
    """Assign each item to train/cal/test, stratified by label.

    fracs = (train, cal, test). For classes with >= 3 items, cal and test get at least
    min_per_part items each. Classes with < 3 items go entirely to train (logged by the
    caller via the returned 'tiny' list)."""
    labels = np.asarray(labels)
    parts = np.full(len(labels), TRAIN, dtype=np.int8)
    tiny = []
    codes, uniq = pd.factorize(labels)          # classes in order of first appearance
    order = np.argsort(codes, kind="stable")    # row positions grouped by class, ascending within class
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    for ci, c in enumerate(uniq):
        idx = order[bounds[ci]:bounds[ci + 1]]
        n = len(idx)
        if n < 3:
            tiny.append((c, n))
            continue
        idx = rng.permutation(idx)
        n_te = max(min_per_part if fracs[2] > 0 else 0, int(round(n * fracs[2])))
        n_cal = max(min_per_part if fracs[1] > 0 else 0, int(round(n * fracs[1])))
        n_te = min(n_te, n - 2)
        n_cal = min(n_cal, n - n_te - 1)
        parts[idx[:n_te]] = TEST
        parts[idx[n_te:n_te + n_cal]] = CAL
    return parts, tiny


def split_random(df, seed, fracs, strat_col="__y_fine"):
    rng = np.random.default_rng(seed)
    parts, tiny = stratified_parts(df[strat_col].to_numpy(), fracs, rng)
    return pd.DataFrame({"row": df["__row"].to_numpy(), "part": parts}), dict(tiny_classes=tiny)


def split_dedup_grouped(df, keep, groups, seed, fracs, strat_col="__y_fine"):
    """Deduplicated split: rows not in `keep` are removed; remaining rows are split by
    near-duplicate group so that no group straddles train/cal/test. Groups are
    stratified by their majority label."""
    rng = np.random.default_rng(seed)
    ycodes, ynames = pd.factorize(df[strat_col].to_numpy()[keep])
    gcodes, _ = pd.factorize(groups[keep])                  # group ids 0..G-1 in order of first appearance
    d = pd.DataFrame({"g": gcodes, "y": ycodes})
    # majority label of each group (ties: the label seen first), vectorised
    cnt = d.groupby(["g", "y"], sort=False).size().rename("n").reset_index()
    first = d.reset_index().groupby(["g", "y"], sort=False)["index"].min().to_numpy()
    cnt["first"] = first
    cnt = cnt.sort_values(["g", "n", "first"], ascending=[True, False, True], kind="stable")
    maj = cnt.drop_duplicates("g")
    mixed = int((cnt.groupby("g").size() > 1).sum())
    glab = np.empty(len(maj), dtype=np.int64)
    glab[maj["g"].to_numpy()] = maj["y"].to_numpy()
    gparts, tiny = stratified_parts(np.asarray(ynames, dtype=object)[glab], fracs, rng)
    out = pd.DataFrame({"row": df["__row"].to_numpy()[keep], "part": gparts[gcodes].astype(np.int8)})
    return out, dict(tiny_classes=tiny, n_groups=int(len(maj)), mixed_label_groups=mixed)


def split_temporal_within_class(df, keep, fracs, strat_col="__y_fine"):
    """Drift-only split: for every class, the earliest fracs[0] of its flows are train,
    the next fracs[1] calibration, the latest fracs[2] test. Every test class is seen
    in training, and every test flow is later than every training flow of its class."""
    d = pd.DataFrame({"row": df["__row"].to_numpy()[keep], "ts": df["__ts"].to_numpy()[keep],
                      "y": df[strat_col].to_numpy()[keep]})
    d = d[d["ts"] >= 0]
    if len(d) == 0:
        raise EmptySplitError("temporal_within_class: no rows with a timestamp")
    parts = np.full(len(d), TRAIN, np.int8)
    tiny = []
    for c, idx in d.groupby("y").indices.items():
        n = len(idx)
        if n < 3:
            tiny.append((c, n))
            continue
        o = idx[np.lexsort((d["row"].to_numpy()[idx], d["ts"].to_numpy()[idx]))]
        n_te = max(1, int(round(n * fracs[2])))
        n_cal = max(1, int(round(n * fracs[1])))
        parts[o[n - n_te:]] = TEST
        parts[o[n - n_te - n_cal:n - n_te]] = CAL
    d["part"] = parts
    return d[["row", "part"]], dict(tiny_classes=tiny)


def split_temporal_forward(df, keep, train_periods=None, test_periods=None, cut_quantiles=None,
                           cal_frac_of_train=0.25, cal_mode="stratified", seed=0, strat_col="__y_fine"):
    """Drift + novelty split: train on an earlier period, test on a later one.

    Either give period names (CIC-IDS2017 days) or cut_quantiles=(q_train_end, q_test_start)
    on the timestamp distribution (NetFlow). Rows between the cuts are an embargo gap.

    cal_mode='stratified' (default): calibration is a class-stratified random cal_frac_of_train
      of the training period, so it is exchangeable with training data and every calibration
      class is also seen in training. Coverage on the later test period then measures what
      the shift does to a guarantee calibrated in-distribution.
    cal_mode='chronological': calibration is the latest cal_frac_of_train of the training period.
      On CIC-IDS2017 this puts most of Wednesday's DoS and all Heartbleed flows in calibration only."""
    d = pd.DataFrame({"row": df["__row"].to_numpy()[keep], "ts": df["__ts"].to_numpy()[keep],
                      "p": df["__period"].to_numpy()[keep]})
    ok_ts = d["ts"].to_numpy() >= 0
    d = d[ok_ts]
    if len(d) == 0:
        raise EmptySplitError("temporal_forward: no rows with a timestamp")
    if train_periods is not None:
        tr = d["p"].isin(train_periods).to_numpy()
        te = d["p"].isin(test_periods).to_numpy()
        info = dict(train_periods=list(train_periods), test_periods=list(test_periods))
        if not tr.any() or not te.any():
            raise EmptySplitError(f"temporal_forward: no rows in train periods {train_periods} or test periods "
                                  f"{test_periods}; periods present: {sorted(set(d['p']))}")
    else:
        q1, q2 = np.quantile(d["ts"], cut_quantiles)
        tr = (d["ts"] < q1).to_numpy()
        te = (d["ts"] >= q2).to_numpy()
        info = dict(train_end_ms=int(q1), test_start_ms=int(q2),
                    train_end=str(pd.to_datetime(q1, unit="ms")), test_start=str(pd.to_datetime(q2, unit="ms")))
    parts = np.full(len(d), -1, np.int8)
    tr_idx = np.flatnonzero(tr)
    if cal_mode == "chronological":
        o = tr_idx[np.lexsort((d["row"].to_numpy()[tr_idx], d["ts"].to_numpy()[tr_idx]))]
        n_cal = int(round(len(o) * cal_frac_of_train))
        parts[o[: len(o) - n_cal]] = TRAIN
        parts[o[len(o) - n_cal:]] = CAL
    elif cal_mode == "stratified":
        lab = df[strat_col].to_numpy()[keep][ok_ts]
        sub, _ = stratified_parts(lab[tr_idx], (1 - cal_frac_of_train, cal_frac_of_train, 0.0),
                                  np.random.default_rng(seed), min_per_part=0)
        sub[sub == TEST] = CAL  # no test part requested; guard against rounding
        parts[tr_idx] = sub
    else:
        raise ValueError(cal_mode)
    info["cal_mode"] = cal_mode
    parts[te] = TEST
    if not (parts == TRAIN).any() or not (parts == TEST).any():
        raise EmptySplitError("temporal_forward: empty train or test part")
    d["part"] = parts
    d = d[d["part"] >= 0]
    return d[["row", "part"]], info


def split_lofo(df, base_split, family, min_test_frac_benign=None):
    """Novelty-only split (leave one family out): take a deduplicated random split,
    remove `family` from train and calibration, and add all of its rows to test.
    Target is binary; the held-out family is never seen in training."""
    s = base_split.copy()
    fam = df["__y_family"].to_numpy()[s["row"].to_numpy()]   # __row == position
    is_f = fam == family
    s.loc[is_f, "part"] = TEST
    return s, dict(held_out_family=family, n_family=int(is_f.sum()))


def save_split(split: pd.DataFrame, path, info=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    split = split.astype({"row": "int64", "part": "int8"})
    split.to_parquet(path, index=False, compression="zstd")
    if info is not None:
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(info, f, indent=1, default=str)


def load_split(path):
    return pd.read_parquet(path)


def split_summary(df, split, label_col="__y_family"):
    lab = df[label_col].to_numpy()[split["row"].to_numpy()]   # __row == position
    t = pd.crosstab(lab, split["part"].map(PART_NAMES).to_numpy())
    return t


# --------------------------------------------------------------------------
# Preprocessing fitted on training rows only
# --------------------------------------------------------------------------

class TrainOnlyPreprocessor:
    """inf -> NaN, optional signed log1p, median imputation and standardisation.
    All statistics come from the rows passed to fit() (the training part only).
    Tree models and TabPFN/TabICL may use only the inf/NaN handling; scaling is
    provided for distance-based audits and MLP baselines."""

    def __init__(self, log1p=True, scale=True, clip_quantiles=(0.001, 0.999), dtype="float32"):
        self.log1p, self.scale, self.clip_quantiles, self.dtype = log1p, scale, clip_quantiles, dtype

    def _base(self, X):
        a = np.asarray(X, dtype="float64").copy()
        a[~np.isfinite(a)] = np.nan
        if self.log1p:
            a = np.sign(a) * np.log1p(np.abs(a))
        return a

    def fit(self, X):
        a = self._base(X)
        self.n_fit_ = a.shape[0]
        self.median_ = np.nanmedian(a, 0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        a = np.where(np.isnan(a), self.median_, a)
        if self.clip_quantiles:
            self.lo_, self.hi_ = np.quantile(a, self.clip_quantiles, axis=0)
            a = np.clip(a, self.lo_, self.hi_)
        self.mean_ = a.mean(0)
        sd = a.std(0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        a = self._base(X)
        a = np.where(np.isnan(a), self.median_, a)
        if self.clip_quantiles:
            a = np.clip(a, self.lo_, self.hi_)
        if self.scale:
            a = (a - self.mean_) / self.sd_
        return a.astype(self.dtype)


# --------------------------------------------------------------------------
# Leakage probes
# --------------------------------------------------------------------------

def nn_probe(Xtr, ytr, Xte, yte, Xref, yref, device=None, batch=2048):
    """Nearest-neighbour leakage probe in a train-fitted standardised space.

    Returns, for test and for a held-out-from-train reference sample, the distance to
    the nearest training row and whether its label matches. If test rows are much
    closer to training rows than fresh draws from the training distribution, or 1-NN
    accuracy is near perfect, memorisation can explain the scores."""
    def nn(Q):
        try:
            import torch
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            T = torch.as_tensor(Xtr, device=dev)
            dists, idxs = [], []
            for i in range(0, len(Q), batch):
                q = torch.as_tensor(Q[i:i + batch], device=dev)
                dd = torch.cdist(q, T)
                v, j = dd.min(1)
                dists.append(v.cpu().numpy())
                idxs.append(j.cpu().numpy())
            return np.concatenate(dists), np.concatenate(idxs)
        except (ImportError, RuntimeError):   # no torch, or GPU out of memory: exact search on CPU
            from sklearn.neighbors import NearestNeighbors
            m = NearestNeighbors(n_neighbors=1).fit(Xtr)
            dd, j = m.kneighbors(Q)
            return dd[:, 0], j[:, 0]
    if len(Xtr) == 0:
        raise EmptySplitError("nn_probe: no training rows")
    out = {}
    for name, Q, yq in [("test", Xte, yte), ("reference", Xref, yref)]:
        if len(Q) == 0:
            continue
        dist, j = nn(Q)
        match = np.asarray(ytr)[j] == np.asarray(yq)
        out[name] = dict(n=len(Q), dist_zero_share=float((dist == 0).mean()),
                         dist_lt_0p01_share=float((dist < 0.01).mean()),
                         dist_lt_0p1_share=float((dist < 0.1).mean()),
                         dist_median=float(np.median(dist)), nn_label_agreement=float(match.mean()))
        out[name]["_dist"] = dist
        out[name]["_match"] = match
    return out


def feature_probe(xtr, ytr, xte, yte, seed=0, max_iter=100):
    """Fit a small gradient-boosted model on one (or a few) features from the training
    part and score it on the test part. High scores for identifier features are a
    shortcut-leakage warning."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    xtr = np.asarray(xtr, dtype="float64").reshape(len(ytr), -1)
    xte = np.asarray(xte, dtype="float64").reshape(len(yte), -1)
    if len(np.unique(ytr)) < 2 or len(yte) == 0:   # a classifier needs two classes and a test set
        return dict(balanced_accuracy=np.nan, macro_f1=np.nan, skipped="fewer than 2 training classes or empty test")
    # early_stopping=False: with early stopping sklearn makes a stratified validation split, which
    # fails when a rare class (e.g. Heartbleed) has a single row in the probe sample.
    m = HistGradientBoostingClassifier(max_iter=max_iter, random_state=seed, early_stopping=False)
    m.fit(xtr, ytr)
    p = m.predict(xte)
    res = dict(balanced_accuracy=float(balanced_accuracy_score(yte, p)),
               macro_f1=float(f1_score(yte, p, average="macro")))
    classes = np.unique(ytr)
    if len(classes) == 2 and len(np.unique(yte)) == 2:
        res["roc_auc"] = float(roc_auc_score(yte, m.predict_proba(xte)[:, 1]))
    return res


def domain_auc(Xa, Xb, seed=0, n=50000):
    """Separability of two datasets (source vs target) by a classifier on common
    features: ~0.5 means indistinguishable, ~1.0 means fully separable (strong
    covariate shift). Evaluated on a 30% hold-out."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    if len(Xa) < 10 or len(Xb) < 10:
        return np.nan
    a = Xa[rng.choice(len(Xa), min(n, len(Xa)), replace=False)]
    b = Xb[rng.choice(len(Xb), min(n, len(Xb)), replace=False)]
    X = np.vstack([a, b])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    m = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X[idx[:cut]], y[idx[:cut]])
    return float(roc_auc_score(y[idx[cut:]], m.predict_proba(X[idx[cut:]])[:, 1]))


# --------------------------------------------------------------------------
# Synthetic data for a smoke test (no real numbers; only exercises the code)
# --------------------------------------------------------------------------

def make_synthetic(root, seed=0, n_per_day=3000):
    """Write tiny fake CIC-IDS2017-like, NetFlow-v3-like and UNSW-like CSVs.
    Values are random; results computed on them mean nothing."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    days = {"Monday": ["BENIGN"], "Tuesday": ["BENIGN", "FTP-Patator", "SSH-Patator"],
            "Wednesday": ["BENIGN", "DoS Hulk", "DoS slowloris", "Heartbleed"],
            "Thursday": ["BENIGN", "Web Attack \x96 Brute Force", "Infiltration"],
            "Friday": ["BENIGN", "PortScan", "DDoS", "Bot"]}
    feats = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Fwd Packet Length Max",
             "Flow Bytes/s", "Fwd Header Length", "Fwd Header Length"]
    for variant in ["original", "corrected"]:
        out = root / f"cic2017_{variant}"
        out.mkdir(parents=True, exist_ok=True)
        for di, (day, labs) in enumerate(days.items()):
            n = n_per_day
            lab = rng.choice(labs, n, p=[0.7] + [0.3 / (len(labs) - 1)] * (len(labs) - 1) if len(labs) > 1 else None)
            if variant == "corrected":
                att = (lab != "BENIGN") & (rng.random(n) < 0.2)
                lab = np.where(att, np.char.add(lab.astype(str), " - Attempted"), lab)
            code = pd.factorize(pd.Series(lab))[0]
            X = rng.lognormal(3, 1, (n, len(feats) - 1)) * (1 + code[:, None])
            X = np.round(X, 1)
            dup = rng.random(n) < 0.15  # inject exact duplicates
            X[dup] = X[0]
            X[rng.random(n) < 0.01, 4] = np.inf
            hours = np.sort(rng.uniform(9, 17, n))
            ts = [f"{3 + di}/7/2017 {int(h) if h < 13 else int(h) - 12}:{int((h % 1) * 60):02d}" for h in hours]
            d = pd.DataFrame(X, columns=feats[:-1])
            d["Fwd Header Length.1"] = d["Fwd Header Length"]
            d.insert(0, " Timestamp", ts)
            d.insert(0, " Protocol", rng.choice([6, 17], n))
            d.insert(0, " Destination Port", rng.choice([80, 443, 21, 22], n))
            d.insert(0, " Destination IP", "192.168.10.50")
            d.insert(0, " Source Port", rng.integers(1024, 65535, n))
            d.insert(0, " Source IP", [f"172.16.0.{i % 5}" for i in range(n)])
            d.insert(0, "Flow ID", "x")
            d[" Label"] = lab
            d = d.rename(columns={"Fwd Header Length.1": " Fwd Header Length"})
            d.to_csv(out / f"{day}-WorkingHours.pcap_ISCX.csv", index=False, encoding="latin-1")
    nf_cols = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
               "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
               "DNS_QUERY_ID", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
    for name, classes in [("NF-UNSW-NB15-v3", ["Benign", "Exploits", "Fuzzers", "Worms"]),
                          ("NF-ToN-IoT-v3", ["Benign", "scanning", "xss", "ddos"]),
                          ("NF-CSE-CIC-IDS2018-v3", ["Benign", "BruteForce", "Bot", "DDoS"])]:
        n = 4 * n_per_day
        out = root / "netflow_v3"
        out.mkdir(parents=True, exist_ok=True)
        att = rng.choice(classes, n, p=[0.85] + [0.05] * 3)
        t0 = 1_500_000_000_000 + rng.integers(0, 10**9)
        start = np.sort(t0 + rng.integers(0, 7 * 86400 * 1000, n))
        d = pd.DataFrame({
            "IPV4_SRC_ADDR": [f"10.0.0.{i % 50}" for i in range(n)], "L4_SRC_PORT": rng.integers(1024, 65535, n),
            "IPV4_DST_ADDR": "10.0.1.1", "L4_DST_PORT": rng.choice([53, 80, 443], n), "PROTOCOL": rng.choice([6, 17], n),
            "L7_PROTO": rng.choice([7.0, 91.0], n), "IN_BYTES": rng.integers(40, 5000, n), "OUT_BYTES": rng.integers(0, 5000, n),
            "IN_PKTS": rng.integers(1, 20, n), "OUT_PKTS": rng.integers(0, 20, n),
            "FLOW_DURATION_MILLISECONDS": rng.integers(0, 4000, n), "DNS_QUERY_ID": rng.integers(0, 65535, n),
            "FLOW_START_MILLISECONDS": start, "FLOW_END_MILLISECONDS": start + 10})
        d.loc[rng.random(n) < 0.2, ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS"]] = [44, 0, 1, 0, 0]
        d["Label"] = (att != "Benign").astype(int)
        d["Attack"] = att
        d.to_csv(out / f"{name}.csv", index=False)
    out = root / "unsw_nb15_official"
    out.mkdir(parents=True, exist_ok=True)
    for fname, n in [("UNSW_NB15_training-set.csv", 4000), ("UNSW_NB15_testing-set.csv", 2000)]:
        cat = rng.choice(["Normal", "Exploits", "Generic", "DoS"], n)
        d = pd.DataFrame({"id": np.arange(1, n + 1), "dur": np.round(rng.exponential(1, n), 2),
                          "proto": rng.choice(["tcp", "udp"], n), "service": rng.choice(["-", "http", "dns"], n),
                          "state": rng.choice(["FIN", "INT"], n), "spkts": rng.integers(1, 10, n),
                          "sbytes": rng.integers(40, 400, n), "attack_cat": cat,
                          "label": (cat != "Normal").astype(int)})
        d.to_csv(out / fname, index=False)
    return root
