# 仓库文件导览

## 论文与说明

- `paper/2613860.pdf`
  - 最终论文原文。
- `docs/mcm_project_explanation_zh.md`
  - 面试用详细中文讲解。
- `README.md`
  - GitHub 首页说明，适合快速浏览。

## 数据

- `data/raw/2026_MCM_Problem_C_Data.csv`
  - 原始题目数据。
- `data/processed/2026_MCM_Problem_C_Data_clean.csv`
  - 清洗后的建模数据。
- `data/processed/data_quality_report.json`
  - 数据质量检查摘要。

## 核心建模代码

- `src/clean_mcm26_c_data.py`
  - 原始数据清洗脚本。
- `src/q1_hb_mrsp_rchbf_v6_nanfix_SA_fixed.py`
  - Q1 主模型，负责反推 latent fan vote share。
- `src/q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA_fixed.py`
  - Q4 主机制脚本，负责规则模拟与敏感性分析。
- `src/run_q1_v6_q4_v2_pipeline_serial.ps1`
  - PowerShell 串行总入口。

## 图表与补充分析

- `src/plots/figure14_pareto.py`
  - Pareto 前沿绘图脚本。
- `src/plots/figure14_pareto_two_plots.py`
  - 双版本 Pareto 图绘制脚本。
- `src/plots/figure16_corrected_history_s27.py`
  - Season 27 历史修正图。
- `src/plots/counterfactual_bobby_trajectory.py`
  - Bobby Bones 反事实轨迹分析。

## 诊断与稳健性

- `src/diagnostics/mcm_trace_diagnostics.py`
  - MCMC 轨迹与收敛诊断。
- `src/diagnostics/plot_mcmc_diag.py`
  - MCMC 可视化。
- `src/diagnostics/plot_synthetic_recovery_scatter.py`
  - 合成恢复实验散点图。
- `src/diagnostics/synthetic_recovery_build_and_refit.py`
  - 合成数据构造与 refit 验证。

## 结果摘要

- `artifacts/summaries/q1/`
  - Q1 的 fan share、entropy、lambda、透明度报告与内部有效性结果。
- `artifacts/summaries/q4/`
  - Q4 的敏感性分析表、基线机制配置与汇总指标。
- `artifacts/figures/`
  - 代表性图表，适合直接在面试中展示。

## 为什么没有把所有结果都上传

原工作目录里有大量 `.nc` 后验采样文件、临时结果目录、缓存和虚拟环境，总体积接近 10GB，不适合 GitHub 展示。这个仓库刻意保留了：

- 能解释项目方法的核心代码
- 能证明项目结论的轻量摘要
- 能直接展示的图表和论文

这样既专业，也更适合作为作品集。
