#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot Synthetic Recovery Scatter (y=x) for lambda using baseline and recovered q1_lambda_by_week.csv files."""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def find_latest_csv(root: Path, filename: str) -> Path:
    cands = list(root.rglob(filename))
    if not cands:
        raise FileNotFoundError(f"Cannot find {filename} under: {root}")
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]

def normalize_season(df: pd.DataFrame) -> pd.DataFrame:
    if "season" in df.columns:
        return df
    if "Season" in df.columns:
        return df.rename(columns={"Season": "season"})
    if "SEASON" in df.columns:
        return df.rename(columns={"SEASON": "season"})
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_root", required=True)
    ap.add_argument("--recovered_root", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()

    base_csv = find_latest_csv(Path(args.baseline_root), "q1_lambda_by_week.csv")
    rec_csv  = find_latest_csv(Path(args.recovered_root), "q1_lambda_by_week.csv")

    print(f"[baseline] {base_csv}")
    print(f"[recovered] {rec_csv}")

    base = normalize_season(pd.read_csv(base_csv))
    rec  = normalize_season(pd.read_csv(rec_csv))

    need = {"season", "week", "lambda_mean"}
    if not need.issubset(set(base.columns)):
        raise KeyError(f"Baseline CSV missing {need}, got {list(base.columns)}")
    if not need.issubset(set(rec.columns)):
        raise KeyError(f"Recovered CSV missing {need}, got {list(rec.columns)}")

    base = base[["season","week","lambda_mean"]].rename(columns={"lambda_mean":"lambda_true"})
    rec  = rec[["season","week","lambda_mean"]].rename(columns={"lambda_mean":"lambda_rec"})

    df = base.merge(rec, on=["season","week"], how="inner")
    if df.empty:
        raise RuntimeError("No aligned (season,week) between baseline and recovered.")

    x = df["lambda_true"].to_numpy(float)
    y = df["lambda_rec"].to_numpy(float)

    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))

    corr = float(pd.Series(x).corr(pd.Series(y)))
    mae = float((abs(x-y)).mean())

    plt.figure(figsize=(6.2, 6.2))
    plt.scatter(x, y, s=22, alpha=0.75)
    plt.plot([lo,hi],[lo,hi],"--", lw=1.6)
    plt.xlabel("Truth λ (baseline)")
    plt.ylabel("Recovered λ (synthetic refit)")
    plt.title(f"Synthetic Recovery Scatter (λ)\nCorr={corr:.3f}  MAE={mae:.4f}")
    plt.tight_layout()

    out = Path(args.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    plt.close()

    print(f"[OK] saved: {out}")

if __name__ == "__main__":
    main()
