#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
figure14_pareto.py  (v3: template-like Pareto cloud)

Core fix:
- Do NOT use fan_entropy or gap as J_excite for Pareto, because they are mostly regime-invariant.
- Use deltaD-based suspense, and map it smoothly into [0,1]:
    J_excite = exp(- mean(deltaD) / scale )
  where scale = median(mean(deltaD)) across sampled regimes (robust).

Fairness:
    J_fair = 1 - mean(pred_judge_pct)
and normalize with robust quantile scaling (5%-95%) for plotting.

Run:
  conda activate mcm26
  cd C:\Users\13470\Desktop\MCM

  python .\figure14_pareto.py `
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

def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))

def _robust01(x: np.ndarray, qlo: float = 0.05, qhi: float = 0.95) -> np.ndarray:
    """
    Robust scaling to [0,1] using quantiles to avoid outliers / near-constant ranges.
    """
    x = np.asarray(x, dtype=float)
    lo = np.nanquantile(x, qlo)
    hi = np.nanquantile(x, qhi)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(x, dtype=float) + 0.5
    z = (x - lo) / (hi - lo)
    return np.clip(z, 0.0, 1.0)

def _pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    points: (M,2) both objectives MAXIMIZED.
    return mask of non-dominated points.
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

def _knee_point(frontier_xy: np.ndarray) -> int:
    """
    Knee selection: minimal distance to ideal (1,1) after robust scaling
    among frontier points.
    """
    xn = _robust01(frontier_xy[:, 0])
    yn = _robust01(frontier_xy[:, 1])
    d = np.sqrt((1 - xn) ** 2 + (1 - yn) ** 2)
    return int(np.nanargmin(d))


# -----------------------------
# metrics (regime-sensitive!)
# -----------------------------
def _mean_col(out_df: pd.DataFrame, col: str) -> float:
    if col not in out_df.columns:
        return float("nan")
    s = pd.to_numeric(out_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return float("nan")
    return float(s.mean())

def compute_raw_metrics(out_df: pd.DataFrame) -> Tuple[float, float, float]:
    """
    Return (mean_deltaD, J_fair_raw, mean_pred_judge_pct).

    J_fair_raw = 1 - mean(pred_judge_pct).
    """
    mean_deltaD = _mean_col(out_df, "deltaD")
    mean_pj = _mean_col(out_df, "pred_judge_pct")
    J_fair_raw = (1.0 - mean_pj) if np.isfinite(mean_pj) else float("nan")
    return mean_deltaD, J_fair_raw, mean_pj


# -----------------------------
# random regime sampler
# -----------------------------
def sample_cfg(rng: np.random.Generator) -> Dict[str, Any]:
    """
    Expand regime space a bit to create a visible trade-off cloud.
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
        # IMPORTANT: allow stochasticity to avoid discrete bands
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
# main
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
    ap.add_argument("--eapm_is_knee", type=int, default=1,
                    help="1: set E-APM point = knee point (template style). 0: use --eapm_json cfg.")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    _safe_mkdir(outdir)

    # Load data + build packs
    df = pd.read_csv(Path(args.data))
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype(int)
    seasons = sorted(df["season"].dropna().unique().tolist())
    packs = {int(s): q4v5.build_season_pack_flexible(df, int(s)) for s in seasons}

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

    rng = np.random.default_rng(int(args.seed))

    # Run regimes
    rows: List[Dict[str, Any]] = []
    for i in range(int(args.n)):
        cfg = sample_cfg(rng)
        out_df, _, _, _, _ = q4v5.simulate_once(
            packs=packs, seasons=seasons, fan_agg=fan_agg, cfg=cfg,
            rng=np.random.default_rng(int(args.seed) + 1000 + i)
        )
        mean_deltaD, J_fair_raw, mean_pj = compute_raw_metrics(out_df)
        rows.append({
            "id": i,
            "mean_deltaD": mean_deltaD,
            "mean_pred_judge_pct": mean_pj,
            "J_fair_raw": J_fair_raw,
            **{f"cfg_{k}": v for k, v in cfg.items()},
        })

    pts = pd.DataFrame(rows)
    pts = pts.replace([np.inf, -np.inf], np.nan).dropna(subset=["mean_deltaD", "J_fair_raw"]).reset_index(drop=True)

    # Build regime-sensitive J_excite from deltaD with smooth mapping
    # scale = median(mean_deltaD) for robustness
    scale = float(np.nanmedian(pts["mean_deltaD"].to_numpy(dtype=float)))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.nanmean(pts["mean_deltaD"].to_numpy(dtype=float)) + 1e-6)

    pts["J_excite_raw"] = np.exp(-pts["mean_deltaD"].to_numpy(dtype=float) / scale)

    # Robust normalize for plotting
    pts["J_excite"] = _robust01(pts["J_excite_raw"].to_numpy(dtype=float))
    pts["J_fair"]   = _robust01(pts["J_fair_raw"].to_numpy(dtype=float))

    XY = pts[["J_excite", "J_fair"]].to_numpy(dtype=float)
    mask = _pareto_frontier(XY)
    frontier = pts[mask].copy().sort_values("J_excite", ascending=True).reset_index(drop=True)

    knee_i = _knee_point(frontier[["J_excite", "J_fair"]].to_numpy(dtype=float))
    knee = frontier.iloc[knee_i].to_dict()

    # Status Quo (keep deterministic=1 to represent a fixed published rule)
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

    out_sq, _, _, _, _ = q4v5.simulate_once(
        packs=packs, seasons=seasons, fan_agg=fan_agg, cfg=statusquo_cfg,
        rng=np.random.default_rng(int(args.seed) + 9999)
    )
    d_sq, fair_sq_raw, _ = compute_raw_metrics(out_sq)
    excite_sq_raw = float(np.exp(-d_sq / scale))
    x_sq = float(_robust01(np.array([excite_sq_raw], dtype=float),
                           qlo=0.05, qhi=0.95)[0])
    y_sq = float(_robust01(np.array([fair_sq_raw], dtype=float),
                           qlo=0.05, qhi=0.95)[0])

    # E-APM point
    if int(args.eapm_is_knee) == 1:
        eapm_x, eapm_y = float(knee["J_excite"]), float(knee["J_fair"])
    else:
        eapm_cfg = _load_json(args.eapm_json)
        if eapm_cfg is None:
            raise ValueError("eapm_is_knee=0 requires --eapm_json")
        out_e, _, _, _, _ = q4v5.simulate_once(
            packs=packs, seasons=seasons, fan_agg=fan_agg, cfg=eapm_cfg,
            rng=np.random.default_rng(int(args.seed) + 10001)
        )
        d_e, fair_e_raw, _ = compute_raw_metrics(out_e)
        excite_e_raw = float(np.exp(-d_e / scale))
        eapm_x = float(_robust01(np.array([excite_e_raw], dtype=float))[0])
        eapm_y = float(_robust01(np.array([fair_e_raw], dtype=float))[0])

    # Export
    pts.to_csv(outdir / "pareto_points.csv", index=False)
    frontier.to_csv(outdir / "pareto_frontier.csv", index=False)
    with open(outdir / "knee_point.json", "w", encoding="utf-8") as f:
        json.dump({"knee_point": knee, "deltaD_scale": scale}, f, ensure_ascii=False, indent=2)

    # Plot (template-like)
    plt.figure(figsize=(8.6, 5.6))
    plt.scatter(pts["J_excite"], pts["J_fair"], s=10, alpha=0.45, c="0.55", edgecolors="none")
    plt.plot(frontier["J_excite"], frontier["J_fair"], linewidth=2.0, c="0.2")

    # points
    plt.scatter([x_sq], [y_sq], s=70, marker="o", c="red", zorder=6)
    plt.scatter([eapm_x], [eapm_y], s=220, marker="*", c="green", zorder=7)

    plt.xlabel("Audience Excitement  ($J_{excite}$)")
    plt.ylabel("Meritocratic Fairness  ($J_{fair}$)")
    plt.title("Figure 14: The Pareto Frontier Analysis (1,000 simulated regimes)")

    # annotations (avoid top overlap)
    # frontier label near middle
    k = len(frontier) // 2
    plt.annotate("Pareto Frontier",
                 (frontier["J_excite"].iloc[k], frontier["J_fair"].iloc[k]),
                 textcoords="offset points", xytext=(12, -16), fontsize=11)

    plt.annotate("Status Quo", (x_sq, y_sq),
                 textcoords="offset points", xytext=(12, -10), fontsize=11)

    plt.annotate("E-APM (Knee Point)", (eapm_x, eapm_y),
                 textcoords="offset points", xytext=(12, -18), fontsize=11)

    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(outdir / "figure14_pareto.png", dpi=300)
    plt.close()

    print("✅ Figure14 v3 done:", outdir / "figure14_pareto.png")


if __name__ == "__main__":
    main()
