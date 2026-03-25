#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build synthetic dataset (structure-preserving, WIDE CSV) and run a small Q1 refit (no rolling, no cross-season).

Outputs:
  <outdir>/synthetic_data_clean.csv
  <outdir>/synthetic_refit_q1/  (Q1 outputs, incl. q1_lambda_by_week.csv)
  <outdir>/synthetic_refit_q1.stdout.log

This script is designed for the DWTS MCM Q1 pipeline:
- Input CSV is WIDE (week*_judge*_score columns).
- Synthetic generation is conservative: it only EARLY-ELIMINATES by masking future weeks' judge scores to NaN.
  It never invents new judge scores.
"""

from __future__ import annotations
import argparse
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

def normalize_season_column(df: pd.DataFrame) -> pd.DataFrame:
    candidates = ["season", "Season", "SEASON", "season_id", "season_num"]
    for c in candidates:
        if c in df.columns:
            if c != "season":
                df = df.rename(columns={c: "season"})
            return df
    raise KeyError(f"Cannot find a season column. Available columns: {list(df.columns)[:40]} ...")

def require_col(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise KeyError(f"Required column missing: {col}. Available columns: {list(df.columns)[:40]} ...")

def week_judge_cols(df: pd.DataFrame) -> dict[int, list[str]]:
    wk: dict[int, list[str]] = {}
    for c in df.columns:
        cl = c.lower()
        if cl.startswith("week") and "_judge" in cl and cl.endswith("_score"):
            try:
                w = int(cl.split("_")[0].replace("week", ""))
            except Exception:
                continue
            wk.setdefault(w, []).append(c)
    if not wk:
        raise KeyError("No week*_judge*_score columns detected in input CSV.")
    return {w: sorted(cols) for w, cols in sorted(wk.items())}

def last_alive_week_per_row(df: pd.DataFrame, wkcols: dict[int, list[str]]) -> np.ndarray:
    alive_week_marks = []
    for w, cols in wkcols.items():
        alive_week_marks.append(df[cols].notna().any(axis=1).astype(int).to_numpy() * w)
    M = np.vstack(alive_week_marks)
    return M.max(axis=0)

def build_long_panel(df: pd.DataFrame, wkcols: dict[int, list[str]]) -> pd.DataFrame:
    rows = []
    for w, cols in wkcols.items():
        alive = df[cols].notna().any(axis=1)
        if not alive.any():
            continue
        judge_total = df[cols].sum(axis=1, skipna=True)
        tmp = pd.DataFrame({
            "season": df["season"].astype(int),
            "week": int(w),
            "celebrity": df["celebrity_name"].astype(str),
            "judge_total": judge_total.astype(float),
            "alive": alive.astype(bool),
        })
        tmp = tmp[tmp["alive"]].copy()
        rows.append(tmp[["season", "week", "celebrity", "judge_total"]])
    if not rows:
        raise RuntimeError("No alive rows found in any week. Input CSV seems empty or malformed.")
    return pd.concat(rows, ignore_index=True)

def elimination_counts_from_real(df: pd.DataFrame, wkcols: dict[int, list[str]]) -> dict[tuple[int, int], int]:
    lastw = last_alive_week_per_row(df, wkcols)
    tmp = pd.DataFrame({"season": df["season"].astype(int), "last_week": lastw.astype(int)})
    tmp = tmp[tmp["last_week"] > 0]
    return tmp.groupby(["season", "last_week"]).size().to_dict()

def generate_synthetic_wide(df: pd.DataFrame, wkcols: dict[int, list[str]], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df_syn = df.copy()
    elim_k = elimination_counts_from_real(df_syn, wkcols)
    longp = build_long_panel(df_syn, wkcols)

    eliminated: dict[int, set[str]] = {}
    for (s, w), g in longp.groupby(["season", "week"], sort=True):
        s = int(s); w = int(w)
        already = eliminated.get(s, set())
        alive = g[~g["celebrity"].isin(already)].copy()
        if alive.empty:
            continue
        k = int(elim_k.get((s, w), 0))
        k = max(0, min(k, len(alive) - 1))
        if k <= 0:
            continue
        losers = rng.choice(alive["celebrity"].to_numpy(), size=k, replace=False)
        eliminated.setdefault(s, set()).update(map(str, losers))

        for loser in losers:
            row_mask = (df_syn["season"].astype(int) == s) & (df_syn["celebrity_name"].astype(str) == str(loser))
            idx = df_syn.index[row_mask]
            if len(idx) == 0:
                continue
            for ww, cols in wkcols.items():
                if ww > w:
                    df_syn.loc[idx, cols] = np.nan
    return df_syn

def run_q1_refit(q1_script: Path, syn_csv: Path, outdir_refit: Path,
                 draws: int, tune: int, chains: int, cores: int, seed: int) -> None:
    outdir_refit.mkdir(parents=True, exist_ok=True)
    log_path = outdir_refit.parent / "synthetic_refit_q1.stdout.log"

    cmd = [
        "python", str(q1_script),
        "--data", str(syn_csv),
        "--outdir", str(outdir_refit),
        "--draws", str(draws),
        "--tune", str(tune),
        "--chains", str(chains),
        "--cores", str(cores),
        "--seed", str(seed),
        "--rolling_eval", "0",
        "--cross_season", "0",
        "--notify_email", "0",
        "--notify_webhook", "0",
        "--notify_local", "1",
    ]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("[cmd]\n" + " ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Q1 refit failed (return code {p.returncode}). See log: {log_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_csv", required=True, help="WIDE clean CSV (2026_MCM_Problem_C_Data_clean.csv).")
    ap.add_argument("--q1_script", required=True, help="Path to q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py")
    ap.add_argument("--outdir", required=True, help="Output dir for synthetic recovery artifacts.")
    ap.add_argument("--draws", type=int, default=120)
    ap.add_argument("--tune", type=int, default=120)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.real_csv)
    df = normalize_season_column(df)
    require_col(df, "celebrity_name")

    wkcols = week_judge_cols(df)

    df_syn = generate_synthetic_wide(df, wkcols, seed=int(args.seed))
    syn_csv = outdir / "synthetic_data_clean.csv"
    df_syn.to_csv(syn_csv, index=False)

    out_refit = outdir / "synthetic_refit_q1"
    run_q1_refit(Path(args.q1_script), syn_csv, out_refit,
                 draws=int(args.draws), tune=int(args.tune),
                 chains=int(args.chains), cores=int(args.cores),
                 seed=int(args.seed))

    lam = list(out_refit.rglob("q1_lambda_by_week.csv"))
    if not lam:
        raise FileNotFoundError(f"Refit finished but q1_lambda_by_week.csv not found under: {out_refit}")
    print(f"[OK] synthetic csv: {syn_csv}")
    print(f"[OK] refit lambda: {lam[0]}")
    print(f"[OK] refit log: {outdir / 'synthetic_refit_q1.stdout.log'}")

if __name__ == "__main__":
    main()
