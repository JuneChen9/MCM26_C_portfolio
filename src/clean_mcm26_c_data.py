#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean the raw MCM Problem C dataset into a modeling-ready CSV."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SCORE_RE = re.compile(r"^week(\d+)_judge(\d+)_score$")

def parse_elim_week(results: str):
    m = re.search(r"Eliminated Week (\d+)", str(results))
    return int(m.group(1)) if m else np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--report_json", required=True)
    args = ap.parse_args()

    in_csv = Path(args.in_csv)
    out_csv = Path(args.out_csv)
    report_json = Path(args.report_json)

    df = pd.read_csv(in_csv)

    report = {
        "in_csv": str(in_csv),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "issues": [],
    }

    # 1) 字符列去空格
    text_cols = [
        "celebrity_name",
        "ballroom_partner",
        "celebrity_industry",
        "celebrity_homestate",
        "celebrity_homecountry/region",
        "results",
    ]
    for c in text_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    # 2) 解析淘汰周
    if "results" in df.columns:
        df["elim_week"] = df["results"].apply(parse_elim_week)
    else:
        df["elim_week"] = np.nan
        report["issues"].append({"type": "missing_results_column"})

    # 3) 评委分列转数值；0 视为缺失（此题语境下 0 基本是“未参赛/缺失”）
    score_cols = [c for c in df.columns if SCORE_RE.match(c)]
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    zeros_before = int((df[score_cols] == 0).sum().sum())
    df[score_cols] = df[score_cols].replace(0, np.nan)
    if zeros_before > 0:
        report["issues"].append({"type": "score_zero_as_missing", "count": zeros_before})
    report["zeros_replaced_as_nan"] = zeros_before

    # 4) 年龄范围检查
    if "celebrity_age_during_season" in df.columns:
        age = pd.to_numeric(df["celebrity_age_during_season"], errors="coerce")
        bad = int(((age < 10) | (age > 100)).sum())
        if bad > 0:
            report["issues"].append({"type": "bad_age_out_of_range", "count": bad})
        report["bad_age_count"] = bad

    # 5) 生成每周总分与评委数量（后续建模必需）
    max_week = 0
    for c in score_cols:
        m = SCORE_RE.match(c)
        if m:
            max_week = max(max_week, int(m.group(1)))

    for w in range(1, max_week + 1):
        cols = [f"week{w}_judge{k}_score" for k in range(1, 5)]
        cols = [c for c in cols if c in df.columns]
        tot = df[cols].sum(axis=1, skipna=True)
        cnt = df[cols].notna().sum(axis=1)
        tot[cnt == 0] = np.nan
        df[f"week{w}_judge_total"] = tot
        df[f"week{w}_judge_count"] = cnt

    # 6) 关键一致性：标注淘汰周，但该周总分缺失
    miss_rows = []
    if "elim_week" in df.columns:
        for idx, r in df[df["elim_week"].notna()].iterrows():
            ew = int(r["elim_week"])
            col = f"week{ew}_judge_total"
            if col in df.columns and pd.isna(r[col]):
                miss_rows.append(int(idx))
    if miss_rows:
        report["issues"].append({
            "type": "elim_week_missing_judges",
            "count": len(miss_rows),
            "example_row_idx": miss_rows[:10],
        })
    report["elim_week_missing_judges_rows"] = len(miss_rows)

    # 7) 列名规范：斜杠改下划线（兼容性更好）
    if "celebrity_homecountry/region" in df.columns:
        df = df.rename(columns={"celebrity_homecountry/region": "celebrity_homecountry_region"})

    report["needs_cleaning"] = bool(report["issues"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("✅ Done")
    print(f"needs_cleaning = {report['needs_cleaning']}")
    print(f"Cleaned CSV : {out_csv}")
    print(f"Report JSON : {report_json}")
    if report["issues"]:
        print("Issues:")
        for it in report["issues"]:
            print(" -", it)

if __name__ == "__main__":
    main()
