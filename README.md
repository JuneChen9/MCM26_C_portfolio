# 2026 MCM Problem C Portfolio

Team Control Number: `2613860`

Repository URL: `https://github.com/JuneChen9/MCM26_C_portfolio`

This repository is a cleaned portfolio version of the 2026 MCM/ICM Problem C project, built around the paper **"Silence the Noise, Amplify the Pulse: Correcting Structural Inversion via Dynamic Entropy Regulation."** It packages the final paper, reproducible core code, curated result artifacts, and interview-friendly documentation in a GitHub-ready structure.

## Project Overview

The project studies *Dancing with the Stars* as a mixed decision system where judges represent technical merit and audience voting represents popularity. The hard part is that the public vote is not directly observed. The repository therefore tackles two linked tasks:

1. Reconstruct the hidden weekly fan-vote share using a rule-consistent Bayesian inverse model.
2. Design and test an improved voting mechanism that preserves suspense while reducing unfair eliminations.

## Core Methodology

### Question 1: PRISM / RC-HBF Reconstruction

- Inputs: elimination outcomes, judge scores, contestant features, and historical rule regimes.
- Model: a hierarchical Bayesian fan-vote model with season-aware likelihoods.
- Rule alignment:
  - seasons 1-2: rank aggregation
  - seasons 3-27: percentage aggregation
  - seasons 28+: bottom-two with judge save
- Main outputs:
  - posterior fan-share estimates
  - entropy by week
  - lambda by week
  - internal-validity and transparency summaries

### Question 4: E-APM Style Mechanism Evaluation

- Uses entropy to adapt judge weight dynamically.
- Adds a constrained judge-save trigger only when disagreement is extreme.
- Evaluates fairness and excitement jointly through historical replay and sensitivity analysis.

## Headline Results From Included Artifacts

The curated artifact set in `artifacts/` contains the summary files used below.

- Q1 internal-validity summary over `264` evaluable weeks:
  - `main_hit_rate = 0.3674`
  - `mean_p_set = 0.4632`
  - `mean_ppc_hit_rate = 0.2899`
- Q4 baseline rule summary:
  - `pred_judge_pct_mean = 0.9776`
  - `actual_judge_pct_mean = 0.7779`
  - `tech_strong_elim_rate_pred = 0.0000`
  - `tech_strong_elim_rate_actual = 0.0644`
  - `avg_deltaD = 0.0337`

These numbers support the main project claim: the proposed rule sharply improves fairness while keeping week-to-week suspense in a similar range.

## Repository Layout

- `paper/`: final submitted PDF.
- `data/`: raw and cleaned competition data.
- `src/`: core modeling, pipeline, plotting, and diagnostics scripts.
- `artifacts/`: lightweight summary outputs and representative figures suitable for GitHub.
- `docs/`: Chinese interview notes, project explanation, and file guide.

## Quick Start

### Create environment

```bash
conda env create -f environment.yml
conda activate mcm26
```

### Clean the raw dataset

```bash
python .\src\clean_mcm26_c_data.py ^
  --in_csv .\data\raw\2026_MCM_Problem_C_Data.csv ^
  --out_csv .\data\processed\2026_MCM_Problem_C_Data_clean.csv ^
  --report_json .\data\processed\data_quality_report.json
```

### Run the main pipeline

```powershell
.\src\run_q1_v6_q4_v2_pipeline_serial.ps1 `
  -Data ".\data\processed\2026_MCM_Problem_C_Data_clean.csv" `
  -RootOut ".\results_pipeline" `
  -RunSmoke 0 -RunFull 1 -RunSweep 0 `
  -Draws 450 -Tune 450 -Chains 4 -Cores 4 `
  -TargetAccept 0.98 -MaxTreedepth 15 `
  -RunRollingEval 1 -RunCrossSeason 1 `
  -IfExists "Overwrite"
```

## Interview-Focused Reading Order

1. Read `docs/mcm_project_explanation_zh.md`.
2. Open `paper/2613860.pdf`.
3. Review the lightweight result summaries in `artifacts/summaries/q1` and `artifacts/summaries/q4`.
4. Use `docs/repository_guide_zh.md` to find the exact script behind each modeling step.

## Notes

- Large intermediate sampling outputs and local virtual environments are intentionally excluded to keep the repository compact and easy to review.
- The original working directory contained multi-gigabyte experiment folders; this portfolio version keeps only the files needed for explanation, demonstration, and lightweight reproduction.
