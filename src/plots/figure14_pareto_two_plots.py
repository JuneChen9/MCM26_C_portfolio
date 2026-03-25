#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
figure14_pareto_two_plots.py

Outputs TWO figures:
(1) Strict Pareto frontier (non-dominated set) + raw polyline on the frontier points
    -> figure14_pareto_strict.png
(2) Template-like visualization: smoothed frontier curve (binned envelope + monotone enforcement)
    -> figure14_pareto_smoothed.png

IMPORTANT NOTE (for paper honesty):
- The "smoothed" frontier is ONLY for visualization clarity and DOES NOT change the dominance relation.
- All dominance / Pareto claims must be based on the strict (non-dominated) frontier in (1).

Each scatter point represents ONE simulated season outcome:
- We sample ONE season uniformly at random, then simulate that season under a random regime cfg.

Metrics:
- Fairness: J_fair_raw = 1 - mean(pred_judge_pct)   (continuous, higher is better)
- Excitement: based on mean(deltaD), higher suspense when deltaD is smaller:
    J_excite_raw = exp( - mean(deltaD) / scale )
  where scale = median(mean(deltaD)) across all simulated points (robust).

Plotting:
- We apply robust quantile scaling (5%-95%) to map raw metrics to [0,1] for display.
- Pareto frontier is computed on RAW metrics (before scaling) to avoid artifacts.

Run:
  conda activate mcm26
  cd C:\Users\13470\Desktop\MCM

  python .\figure14_pareto_two_plots.py `
    --data ".\2026_MCM_Problem_C_Data_clean.csv" `
    --q1_outdir ".\results_pipeline\run_20260201_214511\q1_full" `
    --outdir ".\results_pipeline\run_20260201_214511\q4_full\figure14_pareto" `
    --n 1000 --seed 2026
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed as q4v5


# -----------------------------
# utils
# -----------------------------
def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    fp = Path(path)
    if not fp.exists():
        return None
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)

def _mean_col(out_df: pd.DataFrame, col: str) -> float:
    if col not in out_df.columns:
        return float("nan")
    s = pd.to_numeric(out_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return float("nan")
    return float(s.mean())

def _robust01(x: np.ndarray, qlo: float = 0.05, qhi: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo = np.nanquantile(x, qlo)
    hi = np.nanquantile(x, qhi)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(x, dtype=float) + 0.5
    z = (x - lo) / (hi - lo)
    return np.clip(z, 0.0, 1.0)

def _pareto_frontier_mask_max2d(points: np.ndarray) -> np.ndarray:
    """
    points: (M,2), both objectives are MAXIMIZED.
    Return mask for non-dominated points.
    """
    M = points.shape[0]
    mask = np.ones(M, dtype=bool)
    for i in range(M):
        if not mask[i]:
            continue
        xi, yi = points[i, 0], points[i, 1]
        dom = (points[:, 0] >= xi) & (points[:, 1] >= yi) & ((points[:, 0] > xi) | (points[:, 1] > yi))
        if np.any(dom):
            mask[i] = False
    return mask

def _knee_by_max_deviation(frontier_xy: np.ndarray) -> int:
    """
    Knee point by maximal distance to the chord connecting endpoints (after robust scaling).
    This tends to match the "knee" intuition in the template figure.

    frontier_xy: (K,2) in DISPLAY space [0,1] preferred.
    """
    x = frontier_xy[:, 0]
    y = frontier_xy[:, 1]
    # endpoints
    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    # line distance
    denom = np.hypot(y2 - y1, x2 - x1) + 1e-12
    dist = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / denom
    return int(np.nanargmax(dist))

def _smooth_frontier_binned(x: np.ndarray, y: np.ndarray, nbins: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a "template-like" smooth frontier:
    1) bin x in [0,1] into nbins
    2) take envelope y_max per bin
    3) enforce monotone non-increasing y as x increases (typical trade-off shape)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    bins = np.linspace(0.0, 1.0, nbins + 1)
    xb, yb = [], []
    for i in range(nbins):
        lo, hi = bins[i], bins[i + 1]
        m = (x >= lo) & (x < hi) if i < nbins - 1 else (x >= lo) & (x <= hi)
        if not np.any(m):
            continue
        xb.append((lo + hi) / 2.0)
        yb.append(np.nanmax(y[m]))
    xb = np.array(xb, dtype=float)
    yb = np.array(yb, dtype=float)

    if xb.size == 0:
        return xb, yb

    # sort by x ascending
    order = np.argsort(xb)
    xb = xb[order]
    yb = yb[order]

    # enforce monotone non-increasing: y(x_i) >= y(x_{i+1})
    # do a right-to-left cumulative max
    yb = np.maximum.accumulate(yb[::-1])[::-1]
    return xb, yb


# -----------------------------
# regime sampler
# -----------------------------
def sample_cfg(rng: np.random.Generator) -> Dict[str, Any]:
    """
    Wider regime space to actually produce a trade-off cloud.
    deterministic=0 gives smoother distribution (avoids discrete bands).
    """
    wj_min = float(rng.uniform(0.05, 0.65))
    wj_max = float(rng.uniform(max(wj_min + 0.05, 0.20), 0.95))
    pop_gamma = float(rng.uniform(0.25, 1.00))
    tauJ = float(rng.choice([0.6, 0.8, 1.0, 1.2, 1.6]))
    danger_norm = str(rng.choice(["raw", "raw", "minmax"]))
    trig = str(rng.choice(["zgap", "gap", "jdiff", "always"]))

    return {
        "system": "era",
        "wj_min": wj_min,
        "wj_max": wj_max,
        "pop_gamma": pop_gamma,
        "min_obs_rate": 0.70,
        "wj_fuse_cap": float(rng.uniform(0.20, 0.65)),
        "eps": 1e-6,
        "tauJ": tauJ,
        "deterministic": 0,

        "judge_save_delta": float(rng.uniform(1.0, 7.0)),
        "judge_save_trigger": trig,
        "judge_save_zdelta": float(rng.uniform(0.2, 2.5)),
        "judge_save_gap_thr": float(rng.uniform(0.10, 0.70)),
        "judge_save_jdiff_thr": float(rng.uniform(1.0, 15.0)),
        "disagree_thr20": 20.0,
        "disagree_thr30": 30.0,
        "danger_norm": danger_norm,
    }


# -----------------------------
# metrics (raw)
# -----------------------------
def compute_raw_from_outdf(out_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Returns (mean_deltaD, J_fair_raw)
    """
    mean_deltaD = _mean_col(out_df, "deltaD")
    mean_pj = _mean_col(out_df, "pred_judge_pct")
    J_fair_raw = (1.0 - mean_pj) if np.isfinite(mean_pj) else float("nan")
    return mean_deltaD, J_fair_raw


# -----------------------------
# args
# -----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--q1_outdir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)

    ap.add_argument("--statusquo_json", default="")
    ap.add_argument("--eapm_json", default="")
    ap.add_argument("--eapm_is_knee", type=int, default=1)

    ap.add_argument("--point_avg_k", type=int, default=200,
                    help="Number of random-season evaluations to stabilize StatusQuo/E-APM marker positions.")
    ap.add_argument("--smooth_bins", type=int, default=45)
    return ap.parse_args()


# -----------------------------
# main
# -----------------------------
def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    _safe_mkdir(outdir)

    rng = np.random.default_rng(int(args.seed))

    # Load data + build packs
    df = pd.read_csv(Path(args.data))
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype(int)
    seasons_all = sorted(df["season"].dropna().unique().tolist())
    packs = {int(s): q4v5.build_season_pack_flexible(df, int(s)) for s in seasons_all}

    # Load Q1 fan shares
    q1_out = Path(args.q1_outdir)
    fan_csv = q1_out / "q1_fan_share_estimates.csv"
    if not fan_csv.exists():
        raise FileNotFoundError(f"Missing Q1 fan share: {fan_csv}")

    fan_df = pd.read_csv(fan_csv)
    need = {"season", "week", "celebrity_name", "fan_share_mean"}
    if not need.issubset(set(fan_df.columns)):
        raise ValueError(f"fan share csv missing {need}, got={fan_df.columns.tolist()}")

    fan_df["season"] = pd.to_numeric(fan_df["season"], errors="coerce").astype(int)
    fan_df["week"] = pd.to_numeric(fan_df["week"], errors="coerce").astype(int)
    fan_df["celebrity_name_norm"] = fan_df["celebrity_name"].astype(str).map(q4v5._normalize_name)
    fan_df["fan_share_mean"] = pd.to_numeric(fan_df["fan_share_mean"], errors="coerce").fillna(0.0)
    fan_agg = fan_df.groupby(["season", "week", "celebrity_name_norm"], as_index=False)["fan_share_mean"].mean()

    # -----------------------------
    # 1) simulate N season outcomes (each point: random season + random regime)
    # -----------------------------
    rows: List[Dict[str, Any]] = []
    for i in range(int(args.n)):
        s = int(rng.choice(seasons_all))
        cfg = sample_cfg(rng)

        out_df, _, _, _, _ = q4v5.simulate_once(
            packs=packs,
            seasons=[s],               # <-- ONE season only
            fan_agg=fan_agg,
            cfg=cfg,
            rng=np.random.default_rng(int(args.seed) + 10000 + i),
        )

        mean_deltaD, J_fair_raw = compute_raw_from_outdf(out_df)
        rows.append({
            "id": i,
            "season": s,
            "mean_deltaD": mean_deltaD,
            "J_fair_raw": J_fair_raw,
            **{f"cfg_{k}": v for k, v in cfg.items()},
        })

    pts = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    pts = pts.dropna(subset=["mean_deltaD", "J_fair_raw"]).reset_index(drop=True)

    # Build regime-sensitive excitement from deltaD
    scale = float(np.nanmedian(pts["mean_deltaD"].to_numpy(dtype=float)))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.nanmean(pts["mean_deltaD"].to_numpy(dtype=float)) + 1e-6)

    pts["J_excite_raw"] = np.exp(-pts["mean_deltaD"].to_numpy(dtype=float) / scale)

    # -----------------------------
    # 2) strict Pareto on RAW metrics (no scaling artifacts)
    #    Objectives to MAXIMIZE: (J_excite_raw, J_fair_raw)
    # -----------------------------
    rawXY = pts[["J_excite_raw", "J_fair_raw"]].to_numpy(dtype=float)
    mask = _pareto_frontier_mask_max2d(rawXY)
    frontier = pts[mask].copy()

    # Sort frontier by J_excite_raw asc (for plotting)
    frontier = frontier.sort_values("J_excite_raw", ascending=True).reset_index(drop=True)

    # -----------------------------
    # 3) map to display space [0,1] with robust scaling (for BOTH plots)
    # -----------------------------
    pts["J_excite"] = _robust01(pts["J_excite_raw"].to_numpy(dtype=float))
    pts["J_fair"]   = _robust01(pts["J_fair_raw"].to_numpy(dtype=float))

    frontier["J_excite"] = _robust01(frontier["J_excite_raw"].to_numpy(dtype=float))
    frontier["J_fair"]   = _robust01(frontier["J_fair_raw"].to_numpy(dtype=float))

    # Knee point selection on display frontier points
    if len(frontier) >= 3:
        knee_idx = _knee_by_max_deviation(frontier[["J_excite", "J_fair"]].to_numpy(dtype=float))
    else:
        knee_idx = 0
    knee = frontier.iloc[int(knee_idx)].to_dict()

    # -----------------------------
    # 4) StatusQuo / E-APM marker positions (stabilized by averaging K random seasons)
    # -----------------------------
    def eval_cfg_average_point(cfg: Dict[str, Any], K: int, seed0: int) -> Tuple[float, float]:
        xs, ys = [], []
        rr = np.random.default_rng(seed0)
        for k in range(K):
            s = int(rr.choice(seasons_all))
            out_df, _, _, _, _ = q4v5.simulate_once(
                packs=packs, seasons=[s], fan_agg=fan_agg, cfg=cfg,
                rng=np.random.default_rng(seed0 + 2000 + k),
            )
            d, fair = compute_raw_from_outdf(out_df)
            if not (np.isfinite(d) and np.isfinite(fair)):
                continue
            excite = float(np.exp(-d / scale))
            xs.append(excite)
            ys.append(fair)
        if len(xs) == 0:
            return float("nan"), float("nan")
        return float(np.mean(xs)), float(np.mean(ys))

    statusquo_cfg = _load_json(args.statusquo_json)
    if statusquo_cfg is None:
        statusquo_cfg = {
            "system": "era",
            "pop_gamma": 1.0,
            "wj_min": 0.50, "wj_max": 0.50,
            "min_obs_rate": 0.70,
            "wj_fuse_cap": 0.45,
            "eps": 1e-6,
            "tauJ": 1.0,
            "deterministic": 1,
            "judge_save_delta": 3.0,
            "judge_save_trigger": "always",
            "judge_save_zdelta": 1.0,
            "judge_save_gap_thr": 0.35,
            "judge_save_jdiff_thr": 5.0,
            "disagree_thr20": 20.0,
            "disagree_thr30": 30.0,
            "danger_norm": "raw",
        }

    sq_x_raw, sq_y_raw = eval_cfg_average_point(statusquo_cfg, int(args.point_avg_k), int(args.seed) + 70001)

    # E-APM: either knee (template) or a provided cfg
    if int(args.eapm_is_knee) == 1:
        eapm_x_disp, eapm_y_disp = float(knee["J_excite"]), float(knee["J_fair"])
        eapm_x_raw, eapm_y_raw = float(knee["J_excite_raw"]), float(knee["J_fair_raw"])
    else:
        eapm_cfg = _load_json(args.eapm_json)
        if eapm_cfg is None:
            raise ValueError("eapm_is_knee=0 requires --eapm_json")
        eapm_x_raw, eapm_y_raw = eval_cfg_average_point(eapm_cfg, int(args.point_avg_k), int(args.seed) + 70011)
        # map to display
        eapm_x_disp = float(_robust01(np.array([eapm_x_raw]))[0])
        eapm_y_disp = float(_robust01(np.array([eapm_y_raw]))[0])

    # map StatusQuo to display using the SAME robust scaling basis as pts
    sq_x_disp = float(_robust01(np.array([sq_x_raw]))[0])
    sq_y_disp = float(_robust01(np.array([sq_y_raw]))[0])

    # -----------------------------
    # 5) Export tables
    # -----------------------------
    pts.to_csv(outdir / "pareto_points.csv", index=False)
    frontier.to_csv(outdir / "pareto_frontier_strict.csv", index=False)
    with open(outdir / "knee_point.json", "w", encoding="utf-8") as f:
        json.dump({
            "knee_point": knee,
            "deltaD_scale": scale,
            "status_quo_raw": {"J_excite_raw": sq_x_raw, "J_fair_raw": sq_y_raw},
            "eapm_raw": {"J_excite_raw": eapm_x_raw, "J_fair_raw": eapm_y_raw},
            "note": "Smoothed frontier is visualization-only; dominance is based on strict frontier."
        }, f, ensure_ascii=False, indent=2)

    # -----------------------------
    # 6) Plot #1: STRICT Pareto (non-dominated) with polyline
    # -----------------------------
    fig1 = plt.figure(figsize=(8.6, 5.6))
    plt.scatter(pts["J_excite"], pts["J_fair"], s=10, alpha=0.45, c="0.60", edgecolors="none")
    plt.plot(frontier["J_excite"], frontier["J_fair"], linewidth=2.2, c="0.15")

    plt.scatter([sq_x_disp], [sq_y_disp], s=80, c="red", marker="o", zorder=6)
    plt.scatter([eapm_x_disp], [eapm_y_disp], s=240, c="green", marker="*", zorder=7)

    plt.xlabel("Audience Excitement  ($J_{excite}$)")
    plt.ylabel("Meritocratic Fairness  ($J_{fair}$)")
    plt.title("Figure 14: The Pareto Frontier Analysis (1,000 simulated season outcomes)")

    # annotate
    mid = len(frontier) // 2 if len(frontier) > 0 else 0
    if len(frontier) > 0:
        plt.annotate("Pareto Frontier",
                     (frontier["J_excite"].iloc[mid], frontier["J_fair"].iloc[mid]),
                     textcoords="offset points", xytext=(12, -12), fontsize=12)

    plt.annotate("Status Quo", (sq_x_disp, sq_y_disp),
                 textcoords="offset points", xytext=(12, -12), fontsize=12)
    plt.annotate("E-APM (Knee Point)", (eapm_x_disp, eapm_y_disp),
                 textcoords="offset points", xytext=(12, -18), fontsize=12)

    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    strict_path = outdir / "figure14_pareto_strict.png"
    plt.savefig(strict_path, dpi=300)
    plt.close(fig1)

    # -----------------------------
    # 7) Plot #2: TEMPLATE-LIKE smoothed frontier curve (visualization only)
    # -----------------------------
    # Smoothed curve computed in DISPLAY space from strict frontier points
    fx = frontier["J_excite"].to_numpy(dtype=float)
    fy = frontier["J_fair"].to_numpy(dtype=float)
    sx, sy = _smooth_frontier_binned(fx, fy, nbins=int(args.smooth_bins))

    fig2 = plt.figure(figsize=(8.6, 5.6))
    plt.scatter(pts["J_excite"], pts["J_fair"], s=10, alpha=0.35, c="0.60", edgecolors="none")

    # draw smoothed curve
    if sx.size > 0:
        plt.plot(sx, sy, linewidth=2.6, c="0.15")

    plt.scatter([sq_x_disp], [sq_y_disp], s=80, c="red", marker="o", zorder=6)
    plt.scatter([eapm_x_disp], [eapm_y_disp], s=240, c="green", marker="*", zorder=7)

    plt.xlabel("Audience Excitement  ($J_{excite}$)")
    plt.ylabel("Meritocratic Fairness  ($J_{fair}$)")
    plt.title("Figure 14: The Pareto Frontier Analysis (Smoothed Visualization)")

    # annotation note (honesty)
    plt.text(0.02, 0.02,
             "Note: Smoothed frontier is for visualization only; Pareto dominance is based on strict frontier.",
             transform=plt.gca().transAxes, fontsize=10, color="0.25")

    plt.annotate("Status Quo", (sq_x_disp, sq_y_disp),
                 textcoords="offset points", xytext=(12, -12), fontsize=12)
    plt.annotate("E-APM (Knee Point)", (eapm_x_disp, eapm_y_disp),
                 textcoords="offset points", xytext=(12, -18), fontsize=12)

    if sx.size > 0:
        j = len(sx) // 2
        plt.annotate("Pareto Frontier (Smoothed)",
                     (sx[j], sy[j]),
                     textcoords="offset points", xytext=(12, -12), fontsize=12)

    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    smooth_path = outdir / "figure14_pareto_smoothed.png"
    plt.savefig(smooth_path, dpi=300)
    plt.close(fig2)

    print("✅ Done.")
    print("  Strict Pareto :", strict_path)
    print("  Smoothed Viz  :", smooth_path)
    print("  Points CSV    :", outdir / "pareto_points.csv")
    print("  Frontier CSV  :", outdir / "pareto_frontier_strict.csv")
    print("  Knee JSON     :", outdir / "knee_point.json")


if __name__ == "__main__":
    main()
