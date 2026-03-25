# Paper To Repository Map

This document connects the structure of the paper to the main files in the repository so a reviewer can move quickly from theory to implementation.

## Section 4: Data Description and Preprocessing

Paper focus:
- clean the original competition data
- parse elimination timing
- normalize judge score structure

Repository files:
- `data/raw/2026_MCM_Problem_C_Data.csv`
- `data/processed/2026_MCM_Problem_C_Data_clean.csv`
- `data/processed/data_quality_report.json`
- `src/clean_mcm26_c_data.py`

## Section 5: PRISM / Hidden Vote Reconstruction

Paper focus:
- infer latent fan-vote share from elimination outcomes
- align inference with historical rule eras
- validate the model through internal checks

Repository files:
- `src/q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py`
- `artifacts/summaries/q1/q1_fan_share_estimates.csv`
- `artifacts/summaries/q1/q1_entropy_by_week.csv`
- `artifacts/summaries/q1/q1_lambda_by_week.csv`
- `artifacts/summaries/q1/q1_internal_validity_summary.json`
- `artifacts/summaries/q1/q1_internal_validity_metrics.csv`
- `artifacts/summaries/q1/transparency_report.json`

## Section 5.4: Internal Validation and Stress Testing

Paper focus:
- posterior predictive checks
- convergence and diagnostics
- synthetic-recovery style evidence

Repository files:
- `src/diagnostics/mcm_trace_diagnostics.py`
- `src/diagnostics/plot_mcmc_diag.py`
- `src/diagnostics/plot_synthetic_recovery_scatter.py`
- `src/diagnostics/synthetic_recovery_build_and_refit.py`
- `artifacts/summaries/q1/q1_internal_validity_metrics.csv`

## Section 6: H.E.R.O. Auditor / Historical Rule Analysis

Paper focus:
- identify structural weaknesses in the historical mechanism
- study controversial seasons and elimination paths

Repository files:
- `src/plots/counterfactual_bobby_trajectory.py`
- `src/plots/figure16_corrected_history_s27.py`
- `artifacts/figures/fig6_2_bobby_counterfactual.png`
- `artifacts/figures/fig6_2_bobby_counterfactual_story.png`
- `artifacts/figures/fig16_corrected_history_s27.png`

## Section 7: E-APM Mechanism Design

Paper focus:
- adapt judge weight using entropy
- preserve suspense while improving fairness
- implement a constrained judge-save logic

Repository files:
- `src/q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed.py`
- `artifacts/summaries/q4/baseline_q4_config.json`
- `artifacts/summaries/q4/baseline_q4_summary.json`

## Section 7.4 and Section 8: Pareto Analysis and Sensitivity Analysis

Paper focus:
- compare fairness versus excitement
- test robustness under parameter changes

Repository files:
- `src/plots/figure14_pareto.py`
- `src/plots/figure14_pareto_two_plots.py`
- `artifacts/summaries/q4/sa_summary_table.csv`
- `artifacts/summaries/q4/sa_sorted_by_hit_rate.csv`

## Best Reviewer Path

If a reviewer only has five minutes:

1. open `README.md`
2. read `docs/mcm_project_explanation_zh.md`
3. inspect `artifacts/summaries/q4/baseline_q4_summary.json`
4. inspect `artifacts/summaries/q1/q1_internal_validity_summary.json`
5. view `artifacts/figures/fig6_2_bobby_counterfactual_story.png`
6. open `paper/2613860.pdf`
