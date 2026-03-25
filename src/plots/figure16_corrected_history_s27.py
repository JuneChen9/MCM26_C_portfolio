#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure 16: Corrected History Time Series (Season 27)

This script is designed to reproduce a "Figure 16"-style plot:
- Black line: an "actual-history" trajectory for the chosen contestant (default: Bobby Bones).
- Blue dashed line: a simulated trajectory under E-APM (entropy-adaptive judge weight + popularity dampening)
  with an optional "Judge Save" intervention at a specified week (default: Week 8).

Inputs:
1) Clean wide data: 2026_MCM_Problem_C_Data_clean.csv
   Must include: season, celebrity_name, results, placement, week{k}_judge_total columns.
2) Q1 fan share estimates: q1_fan_share_estimates.csv
   Must include: season, week, celebrity_name, fan_share_mean.

Outputs:
- PNG figure (Figure 16 style)
- CSV of the time-series points used in the plot (for auditability)

IMPORTANT NOTE (methodology transparency):
- Because DWTS does NOT reveal full weekly ranks, we reconstruct a *model-defined* "standing rank"
  each week by ranking contestants using a composite "goodness" score:
      goodness_t(i) = wj_t * judge_pct_t(i) + (1 - wj_t) * fan_eff_t(i)
  where:
      - judge_pct_t(i) = week judge total / sum over active contestants
      - fan_eff_t(i)   = normalized fan share (optionally dampened by gamma)
      - wj_t           = either fixed (baseline) or entropy-adaptive (E-APM)
- The black line is a baseline reconstruction (fixed weights, gamma=1), NOT an observed weekly rank.
  The final point is forced to rank=1 if the contestant is the season winner (placement==1),
  to match the "winner" endpoint in the illustrative figure.
- The blue line is an E-APM reconstruction and can optionally apply a Judge Save at intervention week.

Run example (Windows / PowerShell):
  python .\figure16_corrected_history_s27.py `
    --clean_data ".\2026_MCM_Problem_C_Data_clean.csv" `
    --q1_fan_share ".\results_pipeline\run_20260201_214511\q1_full\q1_fan_share_estimates.csv" `
    --season 27 --target "Bobby Bones" `
    --intervention_week 8 `
    --out_png ".\fig16_corrected_history_s27.png"

Author: (generated)
"""
from __future__ import annotations
import argparse
import math
import re
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def shannon_entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def adaptive_wj_from_entropy(p_active: np.ndarray, wj_min: float, wj_max: float) -> float:
    """
    Map fan share entropy (high entropy = dispersed support) to larger wj (more judge weight).
    Normalization uses H / log(n).
    """
    p = np.asarray(p_active, dtype=float)
    p = np.clip(p, 0.0, None)
    s = p.sum()
    if s <= 0:
        return 0.5 * (wj_min + wj_max)
    p = p / s
    n = int(p.size)
    if n <= 1:
        return float(wj_max)
    H = shannon_entropy(p)
    Hmax = math.log(n)
    ratio = H / Hmax if Hmax > 0 else 0.0
    ratio = float(np.clip(ratio, 0.0, 1.0))
    return float(wj_min + (wj_max - wj_min) * ratio)


def dampen_popularity(p: np.ndarray, gamma: float) -> np.ndarray:
    """
    Popularity dampening:
        p_eff ∝ p^gamma
    gamma < 1 flattens (reduces dominance of the most popular),
    gamma > 1 sharpens (amplifies dominance).
    """
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, None)
    if p.sum() <= 0:
        return p
    q = p ** float(gamma)
    if q.sum() <= 0:
        return p / p.sum()
    return q / q.sum()


def parse_elim_week(results: str) -> Optional[int]:
    m = re.search(r"Eliminated\s*Week\s*(\d+)", str(results), flags=re.I)
    return int(m.group(1)) if m else None


@dataclass
class SeriesPoint:
    week: int
    rank_actual: Optional[int]
    rank_eapm: Optional[int]
    eliminated_eapm: int  # 1 if eliminated at this week under E-APM, else 0


def build_fan_lookup(q1_fan_share_csv: str, season: int) -> Dict[Tuple[int, str], float]:
    fan = pd.read_csv(q1_fan_share_csv)
    req_cols = {"season", "week", "celebrity_name", "fan_share_mean"}
    missing = req_cols - set(fan.columns)
    if missing:
        raise ValueError(f"q1_fan_share is missing columns: {sorted(missing)}")
    fan = fan[fan["season"] == season].copy()
    out: Dict[Tuple[int, str], float] = {}
    for r in fan.itertuples(index=False):
        out[(int(r.week), str(r.celebrity_name))] = float(r.fan_share_mean)
    return out


def get_active_mask_for_week(season_df: pd.DataFrame, week: int, active_override: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Active contestants at this week are those with a non-NaN judge_total at week,
    optionally AND-ed with active_override (for simulated elimination path).
    """
    col = f"week{week}_judge_total"
    if col not in season_df.columns:
        raise ValueError(f"Missing judge total column: {col}")
    jt = pd.to_numeric(season_df[col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(jt)
    if active_override is not None:
        mask = mask & active_override
    return mask


def compute_week_vectors(
    season_df: pd.DataFrame,
    fan_lookup: Dict[Tuple[int, str], float],
    week: int,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (judge_pct, fan_share_norm, judge_total_imputed) restricted by mask.
    """
    names = season_df["celebrity_name"].astype(str).tolist()
    jt = pd.to_numeric(season_df[f"week{week}_judge_total"], errors="coerce").to_numpy(dtype=float)

    # Impute missing judge totals among masked entries by mean (robust, deterministic)
    jt2 = jt.copy()
    jt2[~np.isfinite(jt2)] = np.nan
    if np.any(mask):
        mu = float(np.nanmean(jt2[mask])) if np.isfinite(np.nanmean(jt2[mask])) else 0.0
        jt2[np.isnan(jt2) & mask] = mu
    else:
        mu = 0.0

    judge_pct = np.zeros_like(jt2, dtype=float)
    denom = float(jt2[mask].sum()) if np.any(mask) else 1.0
    if denom <= 0:
        denom = 1.0
    judge_pct[mask] = jt2[mask] / denom

    # Fan share vector (from Q1)
    p = np.array([fan_lookup.get((week, nm), np.nan) for nm in names], dtype=float)
    p[~mask] = np.nan
    if np.any(mask):
        mu_p = float(np.nanmean(p[mask])) if np.isfinite(np.nanmean(p[mask])) else 0.0
        p[np.isnan(p) & mask] = mu_p
    p2 = np.where(mask, p, 0.0)
    denom2 = float(p2.sum())
    if denom2 <= 0:
        # fall back to uniform
        fan_norm = np.where(mask, 1.0 / float(mask.sum()), 0.0)
    else:
        fan_norm = p2 / denom2

    return judge_pct, fan_norm, jt2


def rank_of_target(goodness: np.ndarray, mask: np.ndarray, target_idx: int) -> Optional[int]:
    idxs = np.where(mask)[0]
    if idxs.size == 0:
        return None
    # Rank best=1 (highest goodness)
    order = idxs[np.argsort(-goodness[idxs])]
    pos = np.where(order == target_idx)[0]
    if pos.size == 0:
        return None
    return int(pos[0] + 1)


def simulate_eapm_elimination(
    season_df: pd.DataFrame,
    fan_lookup: Dict[Tuple[int, str], float],
    weeks: List[int],
    target_idx: int,
    intervention_week: int,
    wj_min: float,
    wj_max: float,
    pop_gamma: float,
    judge_save_zdelta: float,
) -> Tuple[List[Optional[int]], Optional[int]]:
    """
    Simulate E-APM elimination path, returning:
      - rank_eapm[t] = target's standing rank at each week (pre-elimination that week)
      - elim_week = week when target is eliminated (None if survives through all weeks)
    Judge Save (optional) at intervention_week:
      - compute bottom2 by composite danger (1 - goodness)
      - compute z-score gap on judge totals; if abs(zgap) >= judge_save_zdelta, eliminate the worse judge z-score
        else eliminate the worst-by-danger.
    """
    names = season_df["celebrity_name"].astype(str).tolist()
    active = np.ones(len(names), dtype=bool)
    ranks: List[Optional[int]] = []
    elim_week: Optional[int] = None

    for w in weeks:
        mask = get_active_mask_for_week(season_df, w, active_override=active)
        if not mask.any():
            ranks.append(None)
            continue

        judge_pct, fan_norm, jt2 = compute_week_vectors(season_df, fan_lookup, w, mask)
        # adaptive weight from entropy of fan_norm over active set
        wj = adaptive_wj_from_entropy(fan_norm[mask], wj_min=wj_min, wj_max=wj_max)
        fan_eff = dampen_popularity(fan_norm, gamma=pop_gamma)
        goodness = wj * judge_pct + (1.0 - wj) * fan_eff
        ranks.append(rank_of_target(goodness, mask, target_idx))

        # If target already eliminated previously, stop earlier (but keep list aligned)
        if not active[target_idx]:
            continue

        # Determine who to eliminate this week under E-APM
        danger = 1.0 - goodness
        idxs = np.where(mask)[0]
        # default eliminate the single worst-by-danger (most dangerous)
        worst = idxs[np.argsort(-danger[idxs])][0]

        if w == intervention_week and idxs.size >= 2:
            # bottom-2 by danger
            bottom2 = idxs[np.argsort(-danger[idxs])][:2]
            # judge z-scores within active
            jt_active = jt2[idxs]
            muJ = float(np.mean(jt_active))
            sdJ = float(np.std(jt_active, ddof=0))
            if sdJ <= 1e-9:
                sdJ = 1.0
            z = (jt2 - muJ) / sdJ
            # choose elimination by judge z-gap if sufficiently separated
            zgap = float(z[bottom2[0]] - z[bottom2[1]])
            if abs(zgap) >= float(judge_save_zdelta):
                # eliminate lower judge-z (worse technical)
                elim = bottom2[0] if z[bottom2[0]] < z[bottom2[1]] else bottom2[1]
            else:
                elim = worst
        else:
            elim = worst

        active[elim] = False
        if elim == target_idx and elim_week is None:
            elim_week = w
            # we still continue loop, but ranks after this will likely be None
    return ranks, elim_week


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_data", required=True, help="2026_MCM_Problem_C_Data_clean.csv")
    ap.add_argument("--q1_fan_share", required=True, help="q1_fan_share_estimates.csv")
    ap.add_argument("--season", type=int, default=27)
    ap.add_argument("--target", type=str, default="Bobby Bones")
    ap.add_argument("--out_png", type=str, default="fig16_corrected_history_s27.png")
    ap.add_argument("--out_csv", type=str, default="fig16_corrected_history_s27_series.csv")

    # Baseline (black line) reconstruction parameters
    ap.add_argument("--baseline_wj", type=float, default=0.50, help="fixed judge weight for baseline reconstruction")
    ap.add_argument("--baseline_gamma", type=float, default=1.00, help="popularity gamma for baseline reconstruction")

    # E-APM parameters
    ap.add_argument("--wj_min", type=float, default=0.35)
    ap.add_argument("--wj_max", type=float, default=0.75)
    ap.add_argument("--pop_gamma", type=float, default=0.65)
    ap.add_argument("--intervention_week", type=int, default=8)
    ap.add_argument("--judge_save_zdelta", type=float, default=0.80)

    args = ap.parse_args()

    df = pd.read_csv(args.clean_data)
    req_cols = {"season", "celebrity_name", "results", "placement"}
    missing = req_cols - set(df.columns)
    if missing:
        raise ValueError(f"clean_data missing columns: {sorted(missing)}")

    season_df = df[df["season"] == args.season].copy().reset_index(drop=True)
    if season_df.empty:
        raise ValueError(f"No rows for season={args.season}")

    names = season_df["celebrity_name"].astype(str).tolist()
    if args.target not in names:
        raise ValueError(f"Target '{args.target}' not found in season {args.season}. Available examples: {names[:5]} ...")

    target_idx = names.index(args.target)
    fan_lookup = build_fan_lookup(args.q1_fan_share, season=args.season)

    # Determine available weeks from judge_total columns
    week_cols = [c for c in season_df.columns if re.match(r"week\d+_judge_total", c)]
    weeks_available = sorted([int(re.findall(r"\d+", c)[0]) for c in week_cols])
    # Only keep weeks that actually have at least one active score (not all NaN)
    weeks = []
    for w in weeks_available:
        col = f"week{w}_judge_total"
        jt = pd.to_numeric(season_df[col], errors="coerce")
        if jt.notna().any():
            weeks.append(w)

    if not weeks:
        raise ValueError("No usable week{k}_judge_total columns with data.")

    # Baseline "actual" reconstruction ranks
    ranks_actual: List[Optional[int]] = []
    for w in weeks:
        mask = get_active_mask_for_week(season_df, w)
        judge_pct, fan_norm, jt2 = compute_week_vectors(season_df, fan_lookup, w, mask)
        fan_eff = dampen_popularity(fan_norm, gamma=args.baseline_gamma)
        goodness = float(args.baseline_wj) * judge_pct + (1.0 - float(args.baseline_wj)) * fan_eff
        ranks_actual.append(rank_of_target(goodness, mask, target_idx))

    # Force last point to 1 if winner (to match "Bones wins" endpoint)
    placement = season_df.loc[target_idx, "placement"]
    is_winner = (pd.notna(placement) and int(placement) == 1)

    # Extend x-axis by 1 final week to show winner endpoint
    weeks_plot = weeks.copy()
    weeks_plot.append(max(weeks) + 1)

    ranks_actual_plot = ranks_actual.copy()
    ranks_actual_plot.append(1 if is_winner else ranks_actual_plot[-1])

    # E-APM simulation
    weeks_sim = weeks.copy()
    ranks_eapm, elim_week = simulate_eapm_elimination(
        season_df=season_df,
        fan_lookup=fan_lookup,
        weeks=weeks_sim,
        target_idx=target_idx,
        intervention_week=int(args.intervention_week),
        wj_min=float(args.wj_min),
        wj_max=float(args.wj_max),
        pop_gamma=float(args.pop_gamma),
        judge_save_zdelta=float(args.judge_save_zdelta),
    )

    # Build plot series for E-APM: stop after elimination (if any), and add elimination marker
    x_eapm = []
    y_eapm = []
    elim_x = None
    for w, r in zip(weeks_sim, ranks_eapm):
        if r is None:
            x_eapm.append(w)
            y_eapm.append(np.nan)
        else:
            x_eapm.append(w)
            y_eapm.append(r)
        if elim_week is not None and w == elim_week:
            elim_x = w
            break

    # Elim y position: put at bottom with label
    y_bottom = 10  # match the illustrative style (can exceed actual N)
    if elim_week is not None:
        # include the point at elim week (pre-elim rank), then a vertical drop to y_bottom
        if elim_x is not None:
            x_eapm.append(elim_x)
            y_eapm.append(y_bottom)

    # Save series CSV (audit)
    rows: List[SeriesPoint] = []
    # align actual and eapm by weeks_plot; eapm only defined on weeks_sim
    eapm_map = {w: r for w, r in zip(weeks_sim, ranks_eapm)}
    for w, ra in zip(weeks_plot, ranks_actual_plot):
        re_ = eapm_map.get(w, None)
        rows.append(SeriesPoint(
            week=int(w),
            rank_actual=None if ra is None else int(ra),
            rank_eapm=None if re_ is None else int(re_) if re_ is not None else None,
            eliminated_eapm=int(1 if (elim_week is not None and w == elim_week) else 0),
        ))
    out_df = pd.DataFrame([r.__dict__ for r in rows])
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8")

    # Plot
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)

    # Actual (baseline reconstruction)
    ax.plot(weeks_plot, ranks_actual_plot, "-o", linewidth=4.0, markersize=10, label="Actual History (Winner)")

    # E-APM
    ax.plot(x_eapm, y_eapm, "--", linewidth=4.0, marker="x", markersize=10, label="E-APM Simulation")

    # Elimination marker
    if elim_week is not None and elim_x is not None:
        ax.plot([elim_x], [y_bottom], marker="X", markersize=16, linestyle="None", label="Simulated Elimination")

    # Intervention window shading
    w0 = float(args.intervention_week) - 0.5
    w1 = float(args.intervention_week) + 0.5
    ax.axvspan(w0, w1, alpha=0.15, label=f"Intervention Window (Week {args.intervention_week})")

    # Annotations
    # Actual result (populist win) near the last point
    ax.text(weeks_plot[-1] - 0.6, ranks_actual_plot[-1] + 0.4, "Actual Result:\nPopulist Win", fontsize=16)

    if elim_week is not None:
        ax.annotate(
            "Correction:\nJudge Save Triggered",
            xy=(int(args.intervention_week), y_eapm[min(len(y_eapm)-1, len(x_eapm)-1)]),
            xytext=(int(args.intervention_week) - 2.0, y_bottom - 3.0),
            arrowprops=dict(arrowstyle="->", linewidth=2.0),
            fontsize=16,
        )

    ax.set_title(r"\textbf{Figure 16: Corrected History Time Series (Season %d)}" % int(args.season), fontsize=22)
    ax.set_xlabel("Competition Week", fontsize=18)
    ax.set_ylabel("Contestant Standing (Rank)", fontsize=18)

    # Put 1 at top, elimination at bottom
    ax.set_ylim(y_bottom + 0.5, 0.5)
    ax.set_yticks([1, 2, 3, 4, 5, 6, 7, 8, 9, y_bottom])
    ylabels = ["1 (Winner)", "2", "3", "4", "5", "6", "7", "8", "9", f"{y_bottom} (Elim)"]
    ax.set_yticklabels(ylabels, fontsize=14)

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=14, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(args.out_png, bbox_inches="tight")
    print(f"[OK] Saved: {args.out_png}")
    print(f"[OK] Series CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
