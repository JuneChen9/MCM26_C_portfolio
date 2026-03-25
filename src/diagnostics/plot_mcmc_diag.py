#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", required=True, help="posterior_full_season_XX.nc")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--vars", nargs="*", default=["lambda_t", "kappa", "delta_js"])
    args = ap.parse_args()

    nc = Path(args.nc)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    idata = az.from_netcdf(nc)

    # Trace (caterpillar) plot
    az.plot_trace(idata, var_names=args.vars, compact=True)
    plt.tight_layout()
    plt.savefig(outdir / f"trace_{nc.stem}.png", dpi=200)
    plt.close()

    # Autocorrelation plot
    az.plot_autocorr(idata, var_names=args.vars, max_lag=50)
    plt.tight_layout()
    plt.savefig(outdir / f"autocorr_{nc.stem}.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    main()
