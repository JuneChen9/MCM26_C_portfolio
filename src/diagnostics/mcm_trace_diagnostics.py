#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch MCMC diagnostics for MCM Q1/Q4 outputs:
- Trace plots (caterpillar-like "毛毛虫" mixing)
- Autocorrelation plots
- Optional rank plots / forest plots
- Summary CSV: rhat_max, ess_bulk_min, divergences, treedepth hits

Usage:
  python mcm_trace_diagnostics.py --run_dir "C:\\Users\\13470\\Desktop\\MCM\\results_pipeline\\run_20260201_214511"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import arviz as az


CHAIN_DIMS = {"chain", "draw"}


def _evenly_spaced_indices(n: int, k: int) -> list[int]:
    if n <= 0:
        return []
    k = int(max(1, min(k, n)))
    idx = np.unique(np.round(np.linspace(0, n - 1, k)).astype(int)).tolist()
    return [int(i) for i in idx]


def _coords_for_var(idata: az.InferenceData, var_name: str, max_elems_per_dim: int) -> dict:
    """Select a small, evenly-spaced subset for vector/tensor variables."""
    if var_name not in idata.posterior:
        return {}
    da = idata.posterior[var_name]
    dims = [d for d in da.dims if d not in CHAIN_DIMS]
    coords = {}
    for d in dims:
        n = int(da.sizes[d])
        idx = _evenly_spaced_indices(n, max_elems_per_dim)
        # Only add if it actually reduces / is meaningful
        coords[d] = idx
    return coords


def _safe_plot_trace(idata: az.InferenceData, var_name: str, coords: dict, out_png: Path, dpi: int = 160) -> None:
    fig = az.plot_trace(
        idata,
        var_names=[var_name],
        coords=coords if coords else None,
        combined=False,   # show chain overlays
        compact=True,
    )
    # az.plot_trace returns array-like of axes; grab figure
    plt.gcf().set_size_inches(11, 6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi)
    plt.close("all")


def _safe_plot_autocorr(idata: az.InferenceData, var_name: str, coords: dict, out_png: Path, max_lag: int, dpi: int = 160) -> None:
    az.plot_autocorr(
        idata,
        var_names=[var_name],
        coords=coords if coords else None,
        max_lag=int(max_lag),
    )
    plt.gcf().set_size_inches(11, 4.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi)
    plt.close("all")


def _safe_plot_rank(idata: az.InferenceData, var_name: str, coords: dict, out_png: Path, dpi: int = 160) -> None:
    az.plot_rank(
        idata,
        var_names=[var_name],
        coords=coords if coords else None,
    )
    plt.gcf().set_size_inches(11, 4.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi)
    plt.close("all")


def _safe_plot_forest(idata: az.InferenceData, var_name: str, coords: dict, out_png: Path, dpi: int = 160) -> None:
    # Caterpillar/forest plot (credible intervals) — good complement to “毛毛虫轨迹”
    az.plot_forest(
        idata,
        var_names=[var_name],
        coords=coords if coords else None,
        combined=True,
        ridgeplot_overlap=0.0,
        r_hat=True,
        ess=True,
    )
    plt.gcf().set_size_inches(10, 6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi)
    plt.close("all")


def _extract_diag(idata: az.InferenceData, var_names_for_summary: list[str]) -> dict:
    out = {}

    # divergences
    div = None
    if hasattr(idata, "sample_stats") and ("diverging" in idata.sample_stats):
        div = int(np.sum(idata.sample_stats["diverging"].values))
    out["divergences"] = div

    # treedepth hits
    td = None
    td_max = None
    if hasattr(idata, "sample_stats") and ("tree_depth" in idata.sample_stats):
        td_max = int(np.max(idata.sample_stats["tree_depth"].values))
    out["tree_depth_max"] = td_max

    # rhat/ess
    present = [v for v in var_names_for_summary if (v in idata.posterior)]
    if present:
        s = az.summary(idata, var_names=present, round_to=4)
        if "r_hat" in s.columns:
            out["rhat_max"] = float(np.nanmax(s["r_hat"].to_numpy()))
        if "ess_bulk" in s.columns:
            out["ess_bulk_min"] = float(np.nanmin(s["ess_bulk"].to_numpy()))
        if "ess_tail" in s.columns:
            out["ess_tail_min"] = float(np.nanmin(s["ess_tail"].to_numpy()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True, help="results_pipeline/run_YYYYMMDD_HHMMSS directory")
    ap.add_argument("--glob", type=str, default="**/posterior_*.nc", help="pattern to find netcdf files")
    ap.add_argument("--out_dir", type=str, default="", help="where to write plots (default: <run_dir>/diagnostics_plots)")
    ap.add_argument("--max_vec", type=int, default=8, help="max elems per dim for vector/tensor plots")
    ap.add_argument("--max_lag", type=int, default=150, help="autocorr max lag")
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--extra_plots", type=int, default=1, help="1=rank+forest; 0=trace+autocorr only")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"run_dir not found: {run_dir}")

    out_dir = Path(args.out_dir) if args.out_dir.strip() else (run_dir / "diagnostics_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    nc_paths = sorted(run_dir.glob(args.glob))
    nc_paths = [p for p in nc_paths if p.is_file()]
    if not nc_paths:
        raise SystemExit(f"No netcdf found by pattern '{args.glob}' under {run_dir}")

    # Parameter sets (robust to missing vars)
    scalar_candidates = [
        "l0", "sigma_l", "sigma_a", "beta_J", "kappa", "delta_js",
        "sigma_pro", "sigma_region", "gamma_age"
    ]
    vector_candidates = [
        "lambda_t", "l_innov", "l_rw"
    ]

    rows = []

    for p in nc_paths:
        stem = p.stem
        case_dir = out_dir / stem
        case_dir.mkdir(parents=True, exist_ok=True)

        print(f"[load] {p}")
        idata = az.from_netcdf(p)

        # decide vars present
        present_scalars = [v for v in scalar_candidates if v in idata.posterior]
        present_vectors = [v for v in vector_candidates if v in idata.posterior]

        # summary diagnostics (include lambda_t if present)
        var_for_summary = present_scalars + (["lambda_t"] if "lambda_t" in idata.posterior else [])
        diag = _extract_diag(idata, var_for_summary)

        # write a compact summary CSV for this file
        rows.append({
            "file": str(p),
            **diag
        })

        # per-var plots
        plot_vars = present_scalars + present_vectors
        if not plot_vars:
            print(f"[warn] no expected vars found in {p.name}, will skip plots.")
            continue

        for v in plot_vars:
            coords = _coords_for_var(idata, v, max_elems_per_dim=int(args.max_vec))
            # TRACE
            trace_png = case_dir / f"trace_{v}.png"
            try:
                _safe_plot_trace(idata, v, coords, trace_png, dpi=int(args.dpi))
            except Exception as e:
                print(f"[warn] trace plot failed for {stem}:{v} -> {type(e).__name__}: {e}")

            # AUTOCORR
            ac_png = case_dir / f"autocorr_{v}.png"
            try:
                _safe_plot_autocorr(idata, v, coords, ac_png, max_lag=int(args.max_lag), dpi=int(args.dpi))
            except Exception as e:
                print(f"[warn] autocorr plot failed for {stem}:{v} -> {type(e).__name__}: {e}")

            if int(args.extra_plots) == 1:
                # RANK plot: catches chain mismatch that "毛毛虫"视觉会漏掉
                rk_png = case_dir / f"rank_{v}.png"
                try:
                    _safe_plot_rank(idata, v, coords, rk_png, dpi=int(args.dpi))
                except Exception as e:
                    print(f"[warn] rank plot failed for {stem}:{v} -> {type(e).__name__}: {e}")

                # FOREST plot (caterpillar intervals)
                fs_png = case_dir / f"forest_{v}.png"
                try:
                    _safe_plot_forest(idata, v, coords, fs_png, dpi=int(args.dpi))
                except Exception as e:
                    print(f"[warn] forest plot failed for {stem}:{v} -> {type(e).__name__}: {e}")

        # also dump a per-file az.summary CSV (small set)
        if var_for_summary:
            try:
                s = az.summary(idata, var_names=var_for_summary, round_to=4)
                s.to_csv(case_dir / "az_summary.csv")
            except Exception as e:
                print(f"[warn] az.summary failed for {stem} -> {type(e).__name__}: {e}")

        # optional: export a single PDF per netcdf (方便你塞进论文附录)
        try:
            pdf_path = case_dir / f"{stem}_diagnostics.pdf"
            with PdfPages(pdf_path) as pdf:
                for v in plot_vars:
                    coords = _coords_for_var(idata, v, max_elems_per_dim=int(args.max_vec))

                    az.plot_trace(idata, var_names=[v], coords=coords if coords else None, combined=False, compact=True)
                    plt.gcf().set_size_inches(11, 6)
                    plt.tight_layout()
                    pdf.savefig()
                    plt.close("all")

                    az.plot_autocorr(idata, var_names=[v], coords=coords if coords else None, max_lag=int(args.max_lag))
                    plt.gcf().set_size_inches(11, 4.5)
                    plt.tight_layout()
                    pdf.savefig()
                    plt.close("all")
        except Exception as e:
            print(f"[warn] pdf export failed for {stem} -> {type(e).__name__}: {e}")

    # global index
    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(out_dir / "diagnostics_index.csv", index=False)
    print(f"\n[done] plots in: {out_dir}")
    print(f"[done] diagnostics_index.csv written.")


if __name__ == "__main__":
    main()
