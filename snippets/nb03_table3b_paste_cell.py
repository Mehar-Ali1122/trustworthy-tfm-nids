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
