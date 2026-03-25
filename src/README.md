# Source Guide

This folder keeps the core scripts from the original working directory with minimal changes, so the modeling logic remains faithful to the competition version.

## Main entrypoints

- `clean_mcm26_c_data.py`
  - Cleans the raw competition dataset and exports the processed CSV used by all later stages.
- `q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py`
  - Core Bayesian inverse model for reconstructing hidden fan-vote share.
- `q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed.py`
  - Rule simulator and sensitivity-analysis engine for the proposed mechanism.
- `run_q1_v6_q4_v2_pipeline_serial.ps1`
  - Windows-friendly orchestration script for end-to-end runs.

## Supporting scripts

- `plots/`
  - Figure generation and counterfactual analysis scripts used in the paper.
- `diagnostics/`
  - MCMC diagnostics and synthetic-recovery validation scripts.

## Why the original filenames are preserved

The filenames remain close to the original project version so that the code still matches the produced result artifacts and the paper references. Explanatory documentation is added in `README.md` and `docs/` rather than aggressively renaming research scripts after the fact.
