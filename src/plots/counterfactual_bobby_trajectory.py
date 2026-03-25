#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Storytelling Figure 6.2 style:
- Red: Actual History (Percent Rule)
- Blue: Counterfactual Rank Rule
- Green: Counterfactual Judge Save Active
- Black horizontal threshold at y=1.0
- Smart cropping to Bobby's actual participation weeks (e.g., 9 weeks in S27)
- Auto y-limit to avoid clipping, auto layout to avoid title/annotation overlap

PowerShell example:
python .\counterfactual_bobby_trajectory.py `
  --run_dir ".\results_pipeline\run_20260201_214511" `
  --q4_weekly ".\results_pipeline\run_20260201_214511\q4_full\q4_v5_sa_sim_results.csv"
"""

from __future__ import annotations
import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


TOTAL_RE = re.compile(r"^week(\d+)_judge_total$")


# ---------------------------
# Helpers
# ---------------------------

def _must_exist(p: Path, label: str) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"[Missing file] {label}: {p}")
    return p

def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default

def list_week_cols(df: pd.DataFrame) -> List[int]:
    w = []
    for c in df.columns:
        m = TOTAL_RE.match(c)
        if m:
            w.append(int(m.group(1)))
    return sorted(w)

def last_non_nan_week_for_person(season_df: pd.DataFrame, name: str) -> int:
    """
    last week index (1-based) where this person's week*_judge_total is not NaN.
    If not found -> 0
    """
    row = season_df[season_df["celebrity_name"].astype(str) == str(name)]
    if row.empty:
        return 0
    r = row.iloc[0]
    weeks = list_week_cols(season_df)
    last_w = 0
    for w in weeks:
        col = f"week{w}_judge_total"
        if col in season_df.columns and pd.notna(r[col]):
            last_w = w
    return last_w

def last_non_nan_week_in_q1(q1: pd.DataFrame, season: int, name: str) -> int:
    s = q1[(q1["season"] == season) & (q1["celebrity_name"].astype(str) == str(name))].copy()
    if s.empty:
        return 0
    s["week"] = pd.to_numeric(s["week"], errors="coerce")
    s = s[np.isfinite(s["fan_share_mean"]) & np.isfinite(s["week"])]
    if s.empty:
        return 0
    return int(s["week"].max())

def rankscore_from_good(good: np.ndarray, active: np.ndarray) -> np.ndarray:
    out = np.full_like(good, np.nan, dtype=float)
    idx = np.where(active)[0]
    if idx.size <= 1:
        out[idx] = 1.0
        return out
    g = good[idx].astype(float)
    order = np.argsort(-g)  # best first
    rank = np.empty_like(order, dtype=float)
    rank[order] = np.arange(1, idx.size + 1, dtype=float)
    denom = max(idx.size - 1, 1)
    out[idx] = (idx.size - rank) / denom
    return out

def build_wj_series(q4_weekly: pd.DataFrame, season: int, T: int) -> np.ndarray:
    d = q4_weekly[(q4_weekly["season"] == season)].copy()
    if d.empty or ("wj" not in d.columns):
        return np.full(T, 0.5, dtype=float)

    if "system" in d.columns:
        d_era = d[d["system"].astype(str).str.lower() == "era"]
        if not d_era.empty:
            d = d_era

    wj_map = {}
    for _, r in d.iterrows():
        try:
            w = int(r["week"])
            if pd.notna(r["wj"]):
                wj_map[w] = float(r["wj"])
        except Exception:
            continue

    weeks = np.arange(1, T + 1, dtype=int)
    wj = np.array([wj_map.get(int(w), np.nan) for w in weeks], dtype=float)

    if np.all(np.isnan(wj)):
        return np.full(T, 0.5, dtype=float)

    obs = np.where(np.isfinite(wj))[0]
    first, last = obs[0], obs[-1]
    wj[:first] = wj[first]
    wj[last + 1:] = wj[last]

    x = np.where(np.isfinite(wj))[0]
    y = wj[x]
    xi = np.where(~np.isfinite(wj))[0]
    if xi.size:
        wj[xi] = np.interp(xi, x, y)

    return np.clip(wj, 0.35, 0.75)

def compute_week_components(
    season_df: pd.DataFrame,
    q1_fan: pd.DataFrame,
    season: int,
    T: int,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    names
    active[T,N]
    J_total[T,N]
    J_percent[T,N]
    fan_share[T,N] (renormalized on active+finite)
    """
    d = season_df.copy().reset_index(drop=True)
    names = d["celebrity_name"].astype(str).tolist()
    N = len(names)

    J_total = np.full((T, N), np.nan, dtype=float)
    for w in range(1, T + 1):
        col = f"week{w}_judge_total"
        if col in d.columns:
            J_total[w - 1, :] = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)

    active = np.isfinite(J_total)

    J_percent = np.full((T, N), np.nan, dtype=float)
    for t in range(T):
        act = active[t]
        idx = np.where(act)[0]
        if idx.size == 0:
            continue
        jt = J_total[t, idx]
        s = float(np.nansum(jt))
        if (not np.isfinite(s)) or s <= 0:
            J_percent[t, idx] = 1.0 / max(1, idx.size)
        else:
            J_percent[t, idx] = jt / s

    q1s = q1_fan[q1_fan["season"] == season].copy()
    q1s["week"] = pd.to_numeric(q1s["week"], errors="coerce").astype(int)
    piv = q1s.pivot_table(index="week", columns="celebrity_name", values="fan_share_mean", aggfunc="mean")

    fan_share = np.full((T, N), np.nan, dtype=float)
    for t in range(T):
        w = t + 1
        if w not in piv.index:
            continue
        row = piv.loc[w]
        for i, nm in enumerate(names):
            if nm in row.index:
                fan_share[t, i] = safe_float(row[nm], np.nan)

        act = active[t]
        idx = np.where(act & np.isfinite(fan_share[t]))[0]
        if idx.size:
            s = float(np.sum(fan_share[t, idx]))
            if s > 0:
                fan_share[t, idx] = fan_share[t, idx] / s
            else:
                fan_share[t, idx] = 1.0 / max(1, idx.size)

    return names, active, J_total, J_percent, fan_share

def compose_danger_raw(wj: float, judge_good: np.ndarray, fan_good: np.ndarray, active: np.ndarray) -> np.ndarray:
    dj = 1.0 - np.clip(judge_good, 0.0, 1.0)
    df = 1.0 - np.clip(fan_good,   0.0, 1.0)
    D = wj * dj + (1.0 - wj) * df
    D[~active] = np.nan
    return D

def danger_to_relative_ratio(D_raw: np.ndarray, active: np.ndarray) -> np.ndarray:
    rr = D_raw.copy().astype(float)
    idx = np.where(active & np.isfinite(D_raw))[0]
    if idx.size == 0:
        rr[:] = np.nan
        return rr
    mu = float(np.mean(D_raw[idx]))
    if (not np.isfinite(mu)) or np.isclose(mu, 0.0):
        rr[idx] = np.nan
        rr[~active] = np.nan
        return rr
    rr[idx] = D_raw[idx] / mu
    rr[~active] = np.nan
    return rr

def compute_rr_series_for_target(
    scenario: str,
    names: List[str],
    active: np.ndarray,
    J_total: np.ndarray,
    J_percent: np.ndarray,
    fan_share: np.ndarray,
    wj_series: np.ndarray,
    target_name: str
) -> np.ndarray:
    """
    IMPORTANT:
    - We DO NOT simulate eliminations here.
    - We compute Bobby's per-week RR against the actual active set of that week.
      (This is what you want for the storytelling figure.)
    """
    T, N = fan_share.shape
    try:
        ti = names.index(target_name)
    except ValueError:
        raise RuntimeError(f"Target '{target_name}' not found in season contestants list.")

    rr_target = np.full(T, np.nan, dtype=float)

    for t in range(T):
        act = active[t]
        if not np.any(act):
            continue

        wj = float(wj_series[t])

        if scenario == "percent":
            judge_good = J_percent[t].copy()
            fan_good = fan_share[t].copy()
        else:
            judge_good = rankscore_from_good(J_total[t].copy(), act)
            fan_good = rankscore_from_good(fan_share[t].copy(), act)

        D_raw = compose_danger_raw(wj, judge_good, fan_good, act)
        RR = danger_to_relative_ratio(D_raw, act)

        rr_target[t] = RR[ti] if act[ti] else np.nan

    return rr_target


# ---------------------------
# CLI / Main
# ---------------------------

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--run_dir", type=str, default=r".\results_pipeline\run_20260201_214511")
    ap.add_argument("--q1_fan_share", type=str, default="")
    ap.add_argument("--q4_weekly", type=str, default="")
    ap.add_argument("--clean_data", type=str, default=r".\2026_MCM_Problem_C_Data_clean.csv")

    ap.add_argument("--season", type=int, default=27)
    ap.add_argument("--target_name", type=str, default="Bobby Bones")

    ap.add_argument("--out_png", type=str, default=r".\fig6_2_bobby_counterfactual_story.png")
    ap.add_argument("--out_csv", type=str, default=r".\fig6_2_bobby_counterfactual_story.csv")
    ap.add_argument("--dpi", type=int, default=260)

    ap.add_argument("--title", type=str, default="Rewriting history: The \"Bobby Bones\" Counterfactual")
    ap.add_argument("--threshold", type=float, default=1.0)

    return ap.parse_args()

def main():
    args = parse_args()
    run_dir = Path(args.run_dir)

    # q1 default
    q1_path = Path(args.q1_fan_share) if args.q1_fan_share.strip() else (run_dir / "q1_full" / "q1_fan_share_estimates.csv")

    # q4 default: prefer q4_full first, then fallback to q4_v5_SA
    if args.q4_weekly.strip():
        q4_path = Path(args.q4_weekly)
    else:
        cand1 = run_dir / "q4_full" / "q4_v5_sa_sim_results.csv"
        cand2 = run_dir / "q4_v5_SA" / "q4_v5_sa_sim_results.csv"
        q4_path = cand1 if cand1.exists() else cand2

    clean_path = Path(args.clean_data)

    _must_exist(q1_path, "q1_fan_share")
    _must_exist(q4_path, "q4_weekly")
    _must_exist(clean_path, "clean_data")

    q1_fan = pd.read_csv(q1_path)
    q4_weekly = pd.read_csv(q4_path)
    clean = pd.read_csv(clean_path)

    season = int(args.season)
    target = str(args.target_name)

    season_df = clean[clean["season"].astype(int) == season].copy()
    if season_df.empty:
        raise RuntimeError(f"Season {season} not found in clean_data.")

    # Determine plotting horizon from REAL participation weeks
    last_j = last_non_nan_week_for_person(season_df, target)
    last_q = last_non_nan_week_in_q1(q1_fan, season, target)

    if last_j == 0:
        raise RuntimeError(f"Target '{target}' not found (or no judge_total) in clean_data for season {season}.")
    if last_q == 0:
        raise RuntimeError(f"Target '{target}' not found (or no fan_share_mean) in q1_fan_share for season {season}.")

    T_plot = min(last_j, last_q)
    if last_q < last_j:
        print(f"[WARN] Q1 fan_share only up to week {last_q}, but judge_total exists up to week {last_j}. "
              f"图只能画到 week {T_plot}。这说明你 Q1 结果可能不完整。")

    # Compute full arrays up to T_plot
    names, active, J_total, J_percent, fan_share = compute_week_components(season_df, q1_fan, season, T_plot)
    wj_series = build_wj_series(q4_weekly, season, T_plot)

    # RR series (no elimination simulation)
    rr_actual = compute_rr_series_for_target("percent", names, active, J_total, J_percent, fan_share, wj_series, target)
    rr_rank   = compute_rr_series_for_target("rank",    names, active, J_total, J_percent, fan_share, wj_series, target)
    rr_js     = compute_rr_series_for_target("judge_save", names, active, J_total, J_percent, fan_share, wj_series, target)

    weeks = np.arange(1, T_plot + 1, dtype=int)

    out = pd.DataFrame({
        "season": season,
        "week": weeks,
        "wj_used": wj_series,
        "RR_ActualPercent": rr_actual,
        "RR_CounterfactualRank": rr_rank,
        "RR_CounterfactualJudgeSave": rr_js,
    })
    out.to_csv(Path(args.out_csv), index=False, encoding="utf-8")

    # Auto ylim to prevent clipping
    vals = np.concatenate([
        rr_actual[np.isfinite(rr_actual)],
        rr_rank[np.isfinite(rr_rank)],
        rr_js[np.isfinite(rr_js)],
        np.array([args.threshold], dtype=float)
    ])
    ymax = float(np.max(vals) * 1.08 + 0.05)
    ymax = max(ymax, float(args.threshold) + 0.25)

    # ---------------- Plot ----------------
    fig = plt.figure(figsize=(11.0, 6.6))

    plt.axhline(float(args.threshold), linewidth=3.0, color="black", label="Elimination Threshold")

    plt.plot(
        weeks, rr_actual,
        linewidth=4.0, marker="o", markersize=9,
        color="red", label="Actual History (Percent Rule)"
    )
    plt.plot(
        weeks, rr_rank,
        linewidth=3.0, linestyle="--", marker="s", markersize=9,
        color="tab:blue", label="Counterfactual: Rank Rule"
    )
    plt.plot(
        weeks, rr_js,
        linewidth=3.0, linestyle=":", marker="^", markersize=9,
        color="green", label="Counterfactual: Judge Save Active"
    )

    plt.xlabel("Competition Week", fontsize=14)
    plt.ylabel("Aggregate Danger Score (Relative)", fontsize=14)
    plt.title(args.title, fontsize=24, fontweight="bold")

    plt.xticks(weeks, fontsize=12)
    plt.yticks(fontsize=12)
    plt.ylim(0.0, ymax)

    plt.grid(True, linestyle="--", alpha=0.35)

    # Winner annotation: point to last week of actual series
    last_idx = np.where(np.isfinite(rr_actual))[0]
    if last_idx.size:
        li = int(last_idx[-1])
        xw = int(weeks[li])
        yw = float(rr_actual[li])
        plt.annotate(
            f"Winner (S{season})",
            xy=(xw, yw),
            xytext=(max(1, xw - 2), min(ymax - 0.08, yw + 0.18)),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="black"),
            fontsize=16,
            color="black",
            fontweight="bold"
        )

    plt.legend(loc="lower left", fontsize=12, framealpha=0.95)

    # Layout: avoid title overlap / annotation cropping
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)

    out_png = Path(args.out_png)
    plt.savefig(out_png, dpi=int(args.dpi))
    print("✅ Saved PNG:", out_png.resolve())
    print("✅ Saved CSV:", Path(args.out_csv).resolve())
    print(f"Season {season} | target='{target}' | last_judge_week={last_j} | last_q1_week={last_q} | T_plot={T_plot}")
    print("q4_weekly used:", q4_path.resolve())

if __name__ == "__main__":
    main()
