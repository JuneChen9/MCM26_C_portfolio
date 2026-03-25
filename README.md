<div align="center">

# 2026 MCM Problem C Portfolio

**Silence the Noise, Amplify the Pulse**

Portfolio-ready repository for Team Control Number `2613860`

[![Repository](https://img.shields.io/badge/GitHub-MCM26__C__portfolio-181717?logo=github)](https://github.com/JuneChen9/MCM26_C_portfolio)
![Year](https://img.shields.io/badge/MCM-2026-0F766E)
![Topic](https://img.shields.io/badge/Topic-Bayesian%20Inference-1D4ED8)
![Topic](https://img.shields.io/badge/Topic-Mechanism%20Design-B45309)
![Topic](https://img.shields.io/badge/Domain-DWTS-7C3AED)

</div>

## Why This Repository Exists

This repository is a cleaned and interview-ready version of a 2026 MCM/ICM Problem C project. The original working directory contained the paper, raw code, large experiment outputs, local environments, and temporary diagnostics. This version keeps the parts that matter for review:

- the final paper
- the core modeling code
- lightweight evidence files
- representative figures
- clear documentation for interview discussion

Repository URL: `https://github.com/JuneChen9/MCM26_C_portfolio`

## One-Minute Summary

This project studies *Dancing with the Stars* as a decision system that mixes professional judges with hidden audience voting. The public vote is not directly observed, so the main technical challenge is an inverse problem:

1. reconstruct latent weekly fan-vote share from elimination outcomes, judge scores, and contestant features
2. use the reconstructed vote distributions to design a better rule that improves fairness without destroying suspense

The repository therefore combines Bayesian inference, rule-aware simulation, historical replay, and sensitivity analysis in one end-to-end workflow.

## What The Paper Claims

The paper argues that controversial eliminations are not random accidents. They emerge from structural weaknesses in the voting mechanism, especially when noisy popularity signals overwhelm technical merit. The proposed fix is an entropy-adaptive mechanism that changes the influence of judges when public consensus becomes weak.

## Headline Results

### Question 1: Hidden Vote Reconstruction

Based on [`artifacts/summaries/q1/q1_internal_validity_summary.json`](./artifacts/summaries/q1/q1_internal_validity_summary.json):

| Metric | Value | Interpretation |
| --- | ---: | --- |
| evaluable weeks | 264 | historical replay points used for validation |
| `main_hit_rate` | 0.3674 | exact-set hit rate using posterior means |
| `mean_p_set` | 0.4632 | probability mass assigned to the actual elimination set |
| `mean_ppc_hit_rate` | 0.2899 | posterior predictive recovery strength |

### Question 4: Improved Mechanism

Based on [`artifacts/summaries/q4/baseline_q4_summary.json`](./artifacts/summaries/q4/baseline_q4_summary.json):

| Metric | Historical | Proposed | Why it matters |
| --- | ---: | ---: | --- |
| eliminated contestant judge percentile | 0.7779 | 0.9776 | more technically weak contestants are removed |
| strong-technician elimination rate | 0.0644 | 0.0000 | the proposed rule protects top technical performers |
| suspense proxy `avg_deltaD` | not materially worsened | 0.0337 | fairness improves without flattening weekly drama |

These results support the central paper claim: the proposed mechanism makes eliminations more merit-aligned while preserving audience excitement.

## Visual Evidence

### Counterfactual Bobby Bones Case

![Bobby counterfactual](./artifacts/figures/fig6_2_bobby_counterfactual_story.png)

### Corrected Season 27 History

![Season 27 corrected history](./artifacts/figures/fig16_corrected_history_s27.png)

## Repository Map

| Folder | Purpose |
| --- | --- |
| `paper/` | final submitted PDF |
| `data/raw/` | original problem dataset |
| `data/processed/` | cleaned data and quality report |
| `src/` | core scripts for data cleaning, Q1, Q4, figures, and diagnostics |
| `artifacts/summaries/` | lightweight CSV and JSON evidence files |
| `artifacts/figures/` | representative visuals for discussion |
| `docs/` | Chinese interview explanation, repository guide, and paper mapping |

## Paper To Code Map

The most useful bridge between the paper and the repository is here:

- [`docs/paper_to_repo_map.md`](./docs/paper_to_repo_map.md)
- [`docs/mcm_project_explanation_zh.md`](./docs/mcm_project_explanation_zh.md)
- [`docs/repository_guide_zh.md`](./docs/repository_guide_zh.md)

## Key Scripts

| Script | Role |
| --- | --- |
| `src/clean_mcm26_c_data.py` | clean the raw competition data into a modeling-ready CSV |
| `src/q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py` | reconstruct latent fan-vote share with a rule-consistent Bayesian model |
| `src/q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed.py` | simulate improved rules and run sensitivity analysis |
| `src/run_q1_v6_q4_v2_pipeline_serial.ps1` | orchestrate end-to-end Windows runs |

## Quick Start

### Environment

```bash
conda env create -f environment.yml
conda activate mcm26
```

### Clean The Raw Data

```bash
python .\src\clean_mcm26_c_data.py ^
  --in_csv .\data\raw\2026_MCM_Problem_C_Data.csv ^
  --out_csv .\data\processed\2026_MCM_Problem_C_Data_clean.csv ^
  --report_json .\data\processed\data_quality_report.json
```

### Run The Main Pipeline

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

## Best Reading Order For Reviewers

1. Read [`docs/mcm_project_explanation_zh.md`](./docs/mcm_project_explanation_zh.md) for the interview version.
2. Open [`paper/2613860.pdf`](./paper/2613860.pdf) for the full submission.
3. Check [`docs/paper_to_repo_map.md`](./docs/paper_to_repo_map.md) to connect sections of the paper to files.
4. Review the evidence files in [`artifacts/summaries/q1`](./artifacts/summaries/q1) and [`artifacts/summaries/q4`](./artifacts/summaries/q4).
5. Inspect the core scripts in [`src/`](./src/).

## Why The Repository Is Compact

The original workspace contained multi-gigabyte posterior traces, virtual environments, compilation caches, and exploratory runs. Those are intentionally excluded here so the repository stays:

- readable
- portable
- easy to review
- appropriate for interviews and portfolio sharing
