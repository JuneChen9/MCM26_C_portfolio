#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""q4_decision_hooks_v5_entropy_zfuse_strata_cli_SA.py

Q4 v5-SA：在 v5（entropy-weighted wj + judge-save z-fuse + disagreement strata table）基础上，
合并 v2_SA 的“敏感度分析证据输出”，并新增参数网格扫（SA grid）。

你要的 SA 证据字段（每周 + 汇总）：
- pred_judge_pct：预测被淘汰者在当周评委总分的百分位（0=最好，1=最差）
- actual_judge_pct：真实被淘汰者在当周评委总分的百分位（同上）
- tech_strong_elim_rate_pred / tech_strong_elim_rate_actual：淘汰“技术强者（前 1/3）”比例
- deltaD：危险度最差与倒数第二差的差值（越小越“悬念/刺激”）
- avg_deltaD / avg_gap：你论文里需要的敏感性证据（稳健性 + 审计）

补齐你之前提的 judge-save 触发条件（避免“评委永远否决观众”的指控）：
--judge_save_trigger always|zgap|gap|jdiff
- zgap：bottom2 的评委 z-score 差距 >= judge_save_zdelta 才启用 judge-save
- gap：当周“评委 vs 观众”分歧度 gap >= judge_save_gap_thr 才启用
- jdiff：bottom2 的评委总分差 >= judge_save_jdiff_thr 才启用

新增 SA 网格扫：
--sa_mode none|grid
配合若干 *_list 参数做笛卡尔积，输出 SA/sa_summary_table.csv（每一行一个配置）。

⚠️关键风险提醒（别自我安慰）：
v5 原版用 min-max 归一化去融合 judge_good / fan_good。对 percent-era（题面“百分比合成”）来说，
min-max 不是同一回事，可能改变权重的“比例意义”。
本版默认使用 raw 融合（更贴合 percent-era 的线性加权），同时保留 --danger_norm=minmax 复现 v5 行为。
"""

from __future__ import annotations

import os
import re
import json
import time
import math
import argparse
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd


# -----------------------------
# basic utils
# -----------------------------
def _now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _normalize_name(x: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "", str(x).strip().lower())
    return s

def _post_webhook(url: str, text: str, timeout: float = 8.0) -> None:
    # 仅用标准库，避免引入 requests
    import urllib.request
    import urllib.error
    payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            _ = resp.read()
    except urllib.error.URLError:
        # 静默：通知失败不应阻断主流程
        return

def notify(args: argparse.Namespace, msg: str) -> None:
    if int(getattr(args, "notify_local", 1)) == 1:
        print(f"[notify] {msg}", flush=True)
    url = os.environ.get("MCM_WEBHOOK_URL", "").strip()
    if int(getattr(args, "notify_webhook", 0)) == 1 and url:
        _post_webhook(url, msg, timeout=float(getattr(args, "notify_timeout", 8.0)))


# -----------------------------
# math & scoring utils
# -----------------------------
def entropy(p: np.ndarray) -> float:
    p = np.clip(p.astype(float), 1e-15, 1.0)
    p = p / (p.sum() + 1e-15)
    return float(-(p * np.log(p)).sum())

def adaptive_wj_from_entropy(p_active: np.ndarray, wj_min: float, wj_max: float) -> float:
    p = np.clip(p_active.astype(float), 1e-15, 1.0)
    p = p / (p.sum() + 1e-15)
    n = int(p.size)
    if n <= 1:
        return float(wj_max)
    H = entropy(p)
    Hmax = math.log(n)
    u = float(H / (Hmax + 1e-12))
    u = min(1.0, max(0.0, u))
    return float(wj_min + (wj_max - wj_min) * u)

def rankscore_from_scores(scores: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """返回 [0,1] goodness：1=最好，0=最差。"""
    rs = np.zeros_like(scores, dtype=float)
    idx = np.where(active_mask)[0]
    if idx.size == 0:
        return rs
    s = scores[idx].astype(float)
    order = np.argsort(-s)  # desc
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, idx.size + 1, dtype=float)  # 1 best
    denom = float(max(1, idx.size - 1))
    rs[idx] = (idx.size - ranks) / denom
    return rs

def kendall_tau_a_from_scores(a: np.ndarray, b: np.ndarray, active_mask: np.ndarray) -> float:
    """Kendall tau-a（不处理 ties）；够用来做分歧度指标。"""
    idx = np.where(active_mask)[0]
    n = int(idx.size)
    if n <= 1:
        return 0.0
    aa = a[idx].astype(float)
    bb = b[idx].astype(float)

    order_a = np.argsort(-aa)
    order_b = np.argsort(-bb)

    rank_a = np.empty(n, dtype=int)
    rank_b = np.empty(n, dtype=int)
    rank_a[order_a] = np.arange(1, n + 1, dtype=int)
    rank_b[order_b] = np.arange(1, n + 1, dtype=int)

    C = 0
    D = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = rank_a[i] - rank_a[j]
            db = rank_b[i] - rank_b[j]
            s = da * db
            if s > 0:
                C += 1
            elif s < 0:
                D += 1
    denom = n * (n - 1) / 2.0
    return float((C - D) / denom) if denom > 0 else 0.0

def gap_from_tau(tau: float) -> float:
    """把 tau∈[-1,1] 映射到 gap∈[0,1]：0=一致，1=完全相反。"""
    return float(min(1.0, max(0.0, (1.0 - float(tau)) / 2.0)))

def popularity_dampening_np(p: np.ndarray, gamma: float) -> np.ndarray:
    p = np.clip(p.astype(float), 1e-15, 1.0)
    q = np.power(p, float(gamma))
    q = q / (q.sum() + 1e-15)
    return q

def _norm01_active(x: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    y = x.astype(float).copy()
    idx = np.where(active_mask)[0]
    if idx.size == 0:
        return y
    vals = y[idx]
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-9:
        y[idx] = 0.5
    else:
        y[idx] = (vals - vmin) / (vmax - vmin)
    y[~active_mask] = 0.0
    return y

def compose_danger_np(
    judge_good: np.ndarray,
    fan_good: np.ndarray,
    wj: float,
    active_mask: np.ndarray,
    danger_norm: str = "raw",
) -> np.ndarray:
    """
    返回 D（危险度）：越大越危险（越可能被淘汰）
    danger_norm:
      - raw:   D = 1 - (wj*judge_good + (1-wj)*fan_good)   （更贴近 percent-era 线性合成）
      - minmax:先各自 min-max 到 [0,1] 再合成（复现 v5 行为）
    """
    wj = float(wj)
    wf = float(1.0 - wj)
    if str(danger_norm).lower().strip() == "minmax":
        jn = _norm01_active(judge_good, active_mask)
        fn = _norm01_active(fan_good, active_mask)
        goodness = wj * jn + wf * fn
    else:
        goodness = wj * judge_good.astype(float) + wf * fan_good.astype(float)

    D = np.zeros_like(goodness, dtype=float)
    D[active_mask] = 1.0 - goodness[active_mask]
    return D

def pick_bottom_m(D: np.ndarray, active_mask: np.ndarray, m: int) -> List[int]:
    idx = np.where(active_mask)[0]
    if idx.size == 0 or m <= 0:
        return []
    worst = np.argsort(-D[idx])[:min(m, idx.size)]
    return [int(idx[i]) for i in worst]

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    z = np.exp(x[~pos])
    out[~pos] = z / (1.0 + z)
    return out

def judge_z_sigmoid(
    J_total_week: np.ndarray, active_mask: np.ndarray, eps: float, tauJ: float
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    z = np.zeros_like(J_total_week, dtype=float)
    sJ = np.zeros_like(J_total_week, dtype=float)

    idx = np.where(active_mask)[0]
    if idx.size == 0:
        return z, sJ, float("nan"), float("nan")

    vals = J_total_week[idx].astype(float)
    mu = float(np.mean(vals))
    sigma = float(np.std(vals, ddof=0))
    denom = sigma + float(eps)

    z[idx] = (vals - mu) / denom
    z_scaled = z / max(1e-9, float(tauJ))
    sJ[idx] = sigmoid(z_scaled[idx])
    return z, sJ, mu, sigma

def judge_percentile(J_total_week: np.ndarray, active_mask: np.ndarray, i: int) -> float:
    """0=最好，1=最差。"""
    if not bool(active_mask[i]):
        return float("nan")
    idx = np.where(active_mask)[0]
    s = J_total_week[idx].astype(float)
    n = int(idx.size)
    if n <= 1:
        return 0.0
    order = np.argsort(-s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    loc = int(np.where(idx == i)[0][0])
    r = float(ranks[loc])
    return float((r - 1.0) / (n - 1.0))

def normalize_to_distribution(x: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    idx = np.where(active_mask)[0]
    if idx.size == 0:
        return y
    v = x[idx].astype(float)
    v = np.clip(v, 0.0, None)
    s = float(v.sum())
    if s <= 1e-15:
        y[idx] = 1.0 / float(idx.size)
    else:
        y[idx] = v / s
    return y

def l1_tv_percent(p: np.ndarray, q: np.ndarray, active_mask: np.ndarray) -> float:
    idx = np.where(active_mask)[0]
    if idx.size == 0:
        return float("nan")
    pp = p[idx].astype(float)
    qq = q[idx].astype(float)
    tv = 0.5 * float(np.sum(np.abs(pp - qq)))
    tv = min(1.0, max(0.0, tv))
    return 100.0 * tv


# -----------------------------
# disagreement strata table (v5)
# -----------------------------
def _summarize_group(g: pd.DataFrame) -> Dict[str, Optional[float]]:
    if g.shape[0] == 0:
        return {
            "n_weeks": 0,
            "hit_rate": None,
            "pred_judge_pct_mean": None,
            "actual_judge_pct_mean": None,
            "tech_strong_elim_rate_pred": None,
            "tech_strong_elim_rate_actual": None,
            "avg_deltaD": None,
            "avg_gap": None,
            "avg_fan_entropy": None,
            "avg_wj": None,
            "avg_zgap_bottom2": None,
            "avg_jdiff_bottom2": None,
            "judgesave_trigger_rate": None,
            "judgesave_used_rate": None,
        }

    pred_j = pd.to_numeric(g["pred_judge_pct"], errors="coerce")
    act_j = pd.to_numeric(g["actual_judge_pct"], errors="coerce")
    deltaD = pd.to_numeric(g["deltaD"], errors="coerce")
    gap = pd.to_numeric(g["gap"], errors="coerce")
    ent = pd.to_numeric(g["fan_entropy"], errors="coerce")
    wj = pd.to_numeric(g["wj"], errors="coerce")
    zg = pd.to_numeric(g["zgap_bottom2"], errors="coerce")
    jd = pd.to_numeric(g["jdiff_bottom2"], errors="coerce")

    tech_strong_rate_pred = float((pred_j <= 0.33).mean()) if pred_j.notna().any() else None
    tech_strong_rate_act = float((act_j <= 0.33).mean()) if act_j.notna().any() else None

    def _mean(x: pd.Series) -> Optional[float]:
        x = x.dropna()
        return float(x.mean()) if x.shape[0] else None

    return {
        "n_weeks": int(g.shape[0]),
        "hit_rate": float(pd.to_numeric(g["hit_set"], errors="coerce").mean()),
        "pred_judge_pct_mean": _mean(pred_j),
        "actual_judge_pct_mean": _mean(act_j),
        "tech_strong_elim_rate_pred": tech_strong_rate_pred,
        "tech_strong_elim_rate_actual": tech_strong_rate_act,
        "avg_deltaD": _mean(deltaD),
        "avg_gap": _mean(gap),
        "avg_fan_entropy": _mean(ent),
        "avg_wj": _mean(wj),
        "avg_zgap_bottom2": _mean(zg),
        "avg_jdiff_bottom2": _mean(jd),
        "judgesave_trigger_rate": float(pd.to_numeric(g["judgesave_triggered"], errors="coerce").mean()),
        "judgesave_used_rate": float(pd.to_numeric(g["judgesave_used"], errors="coerce").mean()),
    }

def build_disagreement_strata_table(out_df: pd.DataFrame, thr20: float = 20.0, thr30: float = 30.0) -> pd.DataFrame:
    df = out_df.copy()
    l1 = pd.to_numeric(df["l1_tv_pct"], errors="coerce")
    df["_l1"] = l1

    low = df[df["_l1"] < thr20]
    mid = df[(df["_l1"] >= thr20) & (df["_l1"] < thr30)]
    high = df[df["_l1"] >= thr30]

    rows = []
    for name, g in [("low(<20%)", low), ("mid(20-30%)", mid), ("high(>=30%)", high)]:
        r = {"stratum": name, "l1_range": name}
        r.update(_summarize_group(g))
        rows.append(r)

    return pd.DataFrame(rows)


# -----------------------------
# data packing (support wide & long)
# -----------------------------
@dataclass
class SeasonPack:
    season: int
    contestants: pd.DataFrame
    max_week: int
    active: np.ndarray
    J_total: np.ndarray
    J_obs: np.ndarray
    J_percent: np.ndarray
    J_rankscore: np.ndarray
    elim_sets: Dict[int, List[int]]

def elim_week_from_results(s: str) -> Optional[int]:
    ss = str(s)
    m = re.search(r"Week\s*(\d+)", ss, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

def build_season_pack_wide(df: pd.DataFrame, season: int) -> SeasonPack:
    d = df[df["season"] == season].copy()
    if d.shape[0] == 0:
        raise ValueError(f"no rows for season={season}")
    if "celebrity_name" not in d.columns:
        raise ValueError("wide data missing celebrity_name column")

    week_cols_all = [c for c in d.columns if re.match(r"^week\d+_judge_total$", str(c))]
    if not week_cols_all:
        raise ValueError("wide data missing weekX_judge_total columns")
    week_cols_all = sorted(week_cols_all, key=lambda x: int(str(x).split("_")[0][4:]))

    # Determine per-season maximum week from non-missing judge totals.
    max_week = 0
    for col in week_cols_all:
        w = int(str(col).split("_")[0][4:])
        if pd.to_numeric(d[col], errors="coerce").notna().any():
            max_week = max(max_week, w)
    if max_week <= 0:
        max_week = len(week_cols_all)

    week_cols = [c for c in week_cols_all if int(str(c).split("_")[0][4:]) <= max_week]

    N = int(d.shape[0])
    T = int(max_week)

    # Raw judge totals (keep NaN so we can distinguish missingness from inactivity).
    J_total_raw = np.full((T, N), np.nan, dtype=float)
    for t, col in enumerate(week_cols):
        J_total_raw[t, :] = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)

    J_obs = np.isfinite(J_total_raw)

    # Infer last active week:
    # - If results says "Eliminated Week k": last_week = k (inclusive)
    # - If withdrew: last_week = last observed judge_total week
    # - Else: last_week = last observed judge_total week (typically T for finalists)
    last_non_na = np.zeros(N, dtype=int)
    for i in range(N):
        ok = np.where(np.isfinite(J_total_raw[:, i]))[0]
        last_non_na[i] = int(ok.max() + 1) if ok.size else int(T)

    results = d.get("results", pd.Series([""] * N)).fillna("").astype(str)
    elim_weeks: List[Optional[int]] = [elim_week_from_results(x) for x in results.tolist()]
    withdrew_mask = results.str.contains(r"withdrew|withdraw", case=False, regex=True, na=False)

    last_week = last_non_na.copy()
    for i, ew in enumerate(elim_weeks):
        if ew is not None and (not bool(withdrew_mask.iloc[i])):
            last_week[i] = int(np.clip(ew, 1, T))
        else:
            last_week[i] = int(np.clip(last_non_na[i], 1, T))

    active = np.zeros((T, N), dtype=bool)
    for w in range(1, T + 1):
        active[w - 1, :] = (w <= last_week)

    # Impute missing among active with week mean (keeps the simulation stable).
    J_total = J_total_raw.copy()
    for t in range(T):
        ok_mask = active[t] & np.isfinite(J_total[t])
        mu = float(np.nanmean(J_total[t, ok_mask])) if ok_mask.sum() >= 2 else 0.0
        miss = active[t] & ~np.isfinite(J_total[t])
        J_total[t, miss] = mu
        J_total[t, ~active[t]] = 0.0

    # Judge percent
    J_percent = np.zeros_like(J_total, dtype=float)
    for t in range(T):
        am = active[t]
        denom = float(np.sum(J_total[t, am])) if bool(np.any(am)) else 0.0
        if denom <= 1e-15:
            if am.sum() > 0:
                J_percent[t, am] = 1.0 / float(am.sum())
        else:
            J_percent[t, am] = J_total[t, am] / denom

    # Judge rankscore
    J_rankscore = np.zeros_like(J_total, dtype=float)
    for t in range(T):
        J_rankscore[t, :] = rankscore_from_scores(J_total[t, :], active[t, :])

    # Elimination sets from results (exclude withdrawals)
    elim_sets: Dict[int, List[int]] = {}
    for i, ew in enumerate(elim_weeks):
        if ew is None:
            continue
        if bool(withdrew_mask.iloc[i]):
            continue
        if 1 <= int(ew) <= T:
            elim_sets.setdefault(int(ew), []).append(int(i))

    contestants = d.reset_index(drop=True).copy()
    return SeasonPack(
        season=int(season),
        contestants=contestants,
        max_week=int(max_week),
        active=active.astype(bool),
        J_total=J_total,
        J_obs=J_obs.astype(bool),
        J_percent=J_percent,
        J_rankscore=J_rankscore,
        elim_sets=elim_sets,
    )

def build_season_pack_long(df: pd.DataFrame, season: int) -> SeasonPack:
    d = df[df["season"] == season].copy()
    if d.shape[0] == 0:
        raise ValueError(f"no rows for season={season}")

    need = {"week", "celebrity_name", "judge_total"}
    if not need.issubset(set(d.columns)):
        raise ValueError(f"long data missing {need}")

    d["week"] = pd.to_numeric(d["week"], errors="coerce").astype(int)
    max_week = int(d["week"].max())

    contestants = d[["celebrity_name"]].drop_duplicates().reset_index(drop=True).copy()
    names = contestants["celebrity_name"].astype(str).tolist()
    N = int(len(names))
    name_to_i = {str(n): i for i, n in enumerate(names)}
    T = int(max_week)

    J_total = np.zeros((T, N), dtype=float)
    for _, r in d.iterrows():
        w = int(r["week"])
        nm = str(r["celebrity_name"])
        i = name_to_i.get(nm, None)
        if i is None or w < 1 or w > T:
            continue
        J_total[w - 1, i] = float(pd.to_numeric(r["judge_total"], errors="coerce") or 0.0)

    active = J_total > 0.0
    J_obs = active.copy()

    J_percent = np.zeros_like(J_total, dtype=float)
    for t in range(T):
        am = active[t]
        s = float(np.sum(J_total[t, am])) if bool(np.any(am)) else 0.0
        if s <= 1e-15:
            if am.sum() > 0:
                J_percent[t, am] = 1.0 / float(am.sum())
        else:
            J_percent[t, am] = J_total[t, am] / s

    J_rankscore = np.zeros_like(J_total, dtype=float)
    for t in range(T):
        J_rankscore[t, :] = rankscore_from_scores(J_total[t, :], active[t, :])

    elim_sets: Dict[int, List[int]] = {}
    if "eliminated" in d.columns:
        dd = d[pd.to_numeric(d["eliminated"], errors="coerce").fillna(0).astype(int) == 1]
        for w, gg in dd.groupby("week"):
            ids = []
            for nm in gg["celebrity_name"].astype(str).tolist():
                if nm in name_to_i:
                    ids.append(int(name_to_i[nm]))
            if ids:
                elim_sets[int(w)] = ids

    return SeasonPack(
        season=int(season),
        contestants=contestants,
        max_week=int(max_week),
        active=active.astype(bool),
        J_total=J_total,
        J_obs=J_obs.astype(bool),
        J_percent=J_percent,
        J_rankscore=J_rankscore,
        elim_sets=elim_sets,
    )

def build_season_pack_flexible(df: pd.DataFrame, season: int) -> SeasonPack:
    if "week" in df.columns:
        return build_season_pack_long(df, season)
    return build_season_pack_wide(df, season)


# -----------------------------
# rules
# -----------------------------
def season_rule_mode(season: int) -> str:
    if season <= 2:
        return "rank"
    if 3 <= season <= 27:
        return "percent"
    return "rank_judgesave"

def system_to_rule(system: str, season: int) -> str:
    s = str(system).lower().strip()
    if s == "era":
        return season_rule_mode(int(season))
    if s == "unified_percent":
        return "percent"
    return "rank"


# -----------------------------
# SA grid helpers
# -----------------------------
def _parse_num_list(s: str, typ=float) -> List[Any]:
    ss = str(s).strip()
    if not ss:
        return []
    out = []
    for tok in ss.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(typ(tok))
    return out

def _cartesian_product(grids: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(grids.keys())
    if not keys:
        return [{}]
    acc = [{}]
    for k in keys:
        vals = grids[k]
        if not vals:
            continue
        new_acc = []
        for base in acc:
            for v in vals:
                d = dict(base)
                d[k] = v
                new_acc.append(d)
        acc = new_acc
    return acc


# -----------------------------
# simulation core
# -----------------------------
def simulate_once(
    packs: Dict[int, SeasonPack],
    seasons: List[int],
    fan_agg: pd.DataFrame,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:

    rows: List[Dict[str, Any]] = []
    disagree20: List[Tuple[int, int, float]] = []
    disagree30: List[Tuple[int, int, float]] = []

    system = str(cfg.get("system", "era"))
    pop_gamma = float(cfg.get("pop_gamma", 0.65))
    wj_min = float(cfg.get("wj_min", 0.35))
    wj_max = float(cfg.get("wj_max", 0.75))
    min_obs_rate = float(cfg.get("min_obs_rate", 0.70))
    wj_fuse_cap = float(cfg.get("wj_fuse_cap", 0.45))
    eps = float(cfg.get("eps", 1e-6))
    tauJ = float(cfg.get("tauJ", 1.0))
    deterministic = bool(int(cfg.get("deterministic", 1)))
    judge_save_delta = float(cfg.get("judge_save_delta", 3.0))
    judge_save_trigger = str(cfg.get("judge_save_trigger", "zgap")).lower().strip()
    judge_save_zdelta = float(cfg.get("judge_save_zdelta", 1.0))
    judge_save_gap_thr = float(cfg.get("judge_save_gap_thr", 0.35))
    judge_save_jdiff_thr = float(cfg.get("judge_save_jdiff_thr", 5.0))
    disagree_thr20 = float(cfg.get("disagree_thr20", 20.0))
    disagree_thr30 = float(cfg.get("disagree_thr30", 30.0))
    danger_norm = str(cfg.get("danger_norm", "raw")).lower().strip()

    for s in seasons:
        pack = packs[int(s)]
        names_raw = pack.contestants["celebrity_name"].astype(str).tolist()
        names_norm = [_normalize_name(x) for x in names_raw]
        name_to_i = {names_norm[i]: i for i in range(len(names_norm))}

        rule = system_to_rule(system, int(s))

        for w, elim_actual in sorted(pack.elim_sets.items()):
            t = int(w) - 1
            if t < 0 or t >= pack.max_week:
                continue

            active_mask = pack.active[t].copy()
            idx_act = np.where(active_mask)[0]
            if idx_act.size == 0:
                continue

            fd = fan_agg[(fan_agg["season"] == int(s)) & (fan_agg["week"] == int(w))]
            p = np.zeros(len(names_norm), dtype=float)
            if fd.shape[0] > 0:
                for _, r in fd.iterrows():
                    nm = str(r["celebrity_name_norm"])
                    if nm in name_to_i:
                        p[name_to_i[nm]] = float(r["fan_share_mean"])

            if p.sum() <= 0:
                p[active_mask] = 1.0 / max(1, idx_act.size)
            else:
                p[~active_mask] = 0.0
                p = p / (p.sum() + 1e-15)

            p_damped = popularity_dampening_np(p, gamma=pop_gamma)

            # 关键：entropy 用原始 p（别把自己 dampening 后的人为抹平当成“观众更不确定”）
            wj = adaptive_wj_from_entropy(p[active_mask], wj_min, wj_max)

            obs_rate = float((pack.J_obs[t] & active_mask).sum() / max(1, active_mask.sum()))
            fused = False
            if obs_rate < min_obs_rate:
                wj = min(float(wj), float(wj_fuse_cap))
                fused = True

            zJ, sJ, muJ, sigmaJ = judge_z_sigmoid(
                pack.J_total[t].copy(), active_mask, eps=eps, tauJ=tauJ
            )

            if rule == "percent":
                judge_good = pack.J_percent[t].copy()
                fan_good = p_damped.copy()
            else:
                judge_good = pack.J_rankscore[t].copy()
                fan_good = rankscore_from_scores(p_damped, active_mask)

            D = compose_danger_np(judge_good, fan_good, wj, active_mask, danger_norm=danger_norm)

            tau = kendall_tau_a_from_scores(judge_good, fan_good, active_mask)
            gap = gap_from_tau(tau)

            pj = normalize_to_distribution(judge_good if danger_norm == "raw" else _norm01_active(judge_good, active_mask), active_mask)
            pf = normalize_to_distribution(fan_good if danger_norm == "raw" else _norm01_active(fan_good, active_mask), active_mask)
            l1_pct = l1_tv_percent(pj, pf, active_mask)

            if (not math.isnan(l1_pct)) and (l1_pct >= disagree_thr20):
                disagree20.append((int(s), int(w), float(l1_pct)))
            if (not math.isnan(l1_pct)) and (l1_pct >= disagree_thr30):
                disagree30.append((int(s), int(w), float(l1_pct)))

            m = int(len(elim_actual))
            pred: List[int] = []
            bottom2_names = ""
            judgesave_used = False
            judgesave_triggered = False
            zgap_val = None
            jdiff_val = None

            if (rule == "rank_judgesave") and (m == 1) and idx_act.size >= 2:
                bottom2 = pick_bottom_m(D, active_mask, 2)
                bottom2_names = " | ".join([names_raw[i] for i in bottom2])

                a, b = int(bottom2[0]), int(bottom2[1])
                zgap_val = float(abs(zJ[a] - zJ[b]))
                jdiff_val = float(abs(float(pack.J_total[t, a]) - float(pack.J_total[t, b])))

                do_save = True
                if judge_save_trigger == "zgap":
                    do_save = bool(zgap_val >= judge_save_zdelta)
                elif judge_save_trigger == "gap":
                    do_save = bool(gap >= judge_save_gap_thr)
                elif judge_save_trigger == "jdiff":
                    do_save = bool(jdiff_val >= judge_save_jdiff_thr)
                elif judge_save_trigger == "always":
                    do_save = True
                else:
                    do_save = bool(zgap_val >= judge_save_zdelta)

                judgesave_triggered = bool(do_save)

                if do_save:
                    judgesave_used = True
                    if deterministic:
                        elim_pred = int(a if zJ[a] <= zJ[b] else b)
                    else:
                        k = float(judge_save_delta)
                        x = k * float(zJ[b] - zJ[a])
                        if x >= 0:
                            p_elim_a = 1.0 / (1.0 + math.exp(-x))
                        else:
                            ex = math.exp(x)
                            p_elim_a = ex / (1.0 + ex)
                        elim_pred = int(a if rng.random() < p_elim_a else b)
                    pred = [elim_pred]
                else:
                    elim_pred = int(a if D[a] >= D[b] else b)
                    pred = [elim_pred]
            else:
                pred = pick_bottom_m(D, active_mask, m)

            hit = int(set(pred) == set(elim_actual))

            deltaD = float("nan")
            if idx_act.size >= 2:
                D_act = D[idx_act]
                worst2 = np.argsort(-D_act)[:2]
                if worst2.size == 2:
                    d1 = float(D_act[worst2[0]])
                    d2 = float(D_act[worst2[1]])
                    deltaD = float(abs(d1 - d2))

            pred_judge_pct = float("nan")
            actual_judge_pct = float("nan")
            if len(pred) == 1:
                pred_judge_pct = judge_percentile(pack.J_total[t], active_mask, int(pred[0]))
            if len(elim_actual) == 1:
                actual_judge_pct = judge_percentile(pack.J_total[t], active_mask, int(elim_actual[0]))

            rows.append({
                "season": int(s),
                "week": int(w),
                "rule_mode": str(rule),
                "system": system,

                "wj": float(wj),
                "wj_min": wj_min,
                "wj_max": wj_max,
                "pop_gamma": pop_gamma,
                "danger_norm": danger_norm,
                "judge_obs_rate": float(obs_rate),
                "fused": int(fused),

                "gap": float(gap),
                "l1_tv_pct": float(l1_pct) if not math.isnan(l1_pct) else None,

                "judge_mu": float(muJ) if not math.isnan(muJ) else None,
                "judge_sigma": float(sigmaJ) if not math.isnan(sigmaJ) else None,
                "tauJ": tauJ,

                "zgap_bottom2": float(zgap_val) if zgap_val is not None else None,
                "jdiff_bottom2": float(jdiff_val) if jdiff_val is not None else None,

                "judge_save_trigger": str(judge_save_trigger),
                "judge_save_zdelta": judge_save_zdelta,
                "judge_save_gap_thr": judge_save_gap_thr,
                "judge_save_jdiff_thr": judge_save_jdiff_thr,
                "judgesave_triggered": int(judgesave_triggered),
                "judgesave_used": int(judgesave_used),
                "judge_save_delta": judge_save_delta,
                "deterministic": int(deterministic),

                "deltaD": float(deltaD) if not math.isnan(deltaD) else None,
                "pred_judge_pct": float(pred_judge_pct) if not math.isnan(pred_judge_pct) else None,
                "actual_judge_pct": float(actual_judge_pct) if not math.isnan(actual_judge_pct) else None,
                "fan_entropy": float(entropy(p[active_mask])),
                "elim_count": int(m),

                "actual_set": " | ".join([names_raw[i] for i in elim_actual]),
                "pred_set": " | ".join([names_raw[i] for i in pred]),
                "hit_set": int(hit),
                "bottom2_if_any": bottom2_names,
            })

    out_df = pd.DataFrame(rows)
    strata = build_disagreement_strata_table(out_df, thr20=disagree_thr20, thr30=disagree_thr30)

    pred_j = pd.to_numeric(out_df["pred_judge_pct"], errors="coerce")
    act_j = pd.to_numeric(out_df["actual_judge_pct"], errors="coerce")
    deltaD_series = pd.to_numeric(out_df["deltaD"], errors="coerce")
    gap_series = pd.to_numeric(out_df["gap"], errors="coerce")
    l1_series = pd.to_numeric(out_df["l1_tv_pct"], errors="coerce")

    summary = {
        "n_weeks": int(out_df.shape[0]),
        "hit_rate": float(pd.to_numeric(out_df["hit_set"], errors="coerce").mean()) if out_df.shape[0] else None,

        "pred_judge_pct_mean": float(pred_j.mean()) if pred_j.notna().any() else None,
        "actual_judge_pct_mean": float(act_j.mean()) if act_j.notna().any() else None,

        "tech_strong_elim_rate_pred": float((pred_j <= 0.33).mean()) if pred_j.notna().any() else None,
        "tech_strong_elim_rate_actual": float((act_j <= 0.33).mean()) if act_j.notna().any() else None,

        "avg_deltaD": float(deltaD_series.mean()) if deltaD_series.notna().any() else None,
        "avg_gap": float(gap_series.mean()) if gap_series.notna().any() else None,
        "avg_l1_tv_pct": float(l1_series.mean()) if l1_series.notna().any() else None,

        "n_l1_ge_20": int(np.sum(l1_series >= disagree_thr20)) if l1_series.notna().any() else 0,
        "n_l1_ge_30": int(np.sum(l1_series >= disagree_thr30)) if l1_series.notna().any() else 0,

        "judge_save_trigger": str(judge_save_trigger),
        "judge_save_zdelta": judge_save_zdelta,
        "judge_save_gap_thr": judge_save_gap_thr,
        "judge_save_jdiff_thr": judge_save_jdiff_thr,
        "judgesave_trigger_rate": float(pd.to_numeric(out_df["judgesave_triggered"], errors="coerce").mean()) if out_df.shape[0] else None,
        "judgesave_used_rate": float(pd.to_numeric(out_df["judgesave_used"], errors="coerce").mean()) if out_df.shape[0] else None,

        "wj_min": wj_min,
        "wj_max": wj_max,
        "pop_gamma": pop_gamma,
        "danger_norm": danger_norm,
        "min_obs_rate": min_obs_rate,
        "wj_fuse_cap": wj_fuse_cap,
        "tauJ": tauJ,
    }

    return out_df, strata, summary, disagree20, disagree30


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="raw cleaned data (wide or long)")
    ap.add_argument("--q1_outdir", required=True, help="directory containing q1_fan_share_estimates.csv")
    ap.add_argument("--outdir", default="", help="default=<q1_outdir>/q4_v5_SA")

    ap.add_argument("--system", default="era", choices=["era", "unified_percent", "unified_rank"])

    ap.add_argument("--wj_min", type=float, default=0.35)
    ap.add_argument("--wj_max", type=float, default=0.75)
    ap.add_argument("--pop_gamma", type=float, default=0.65)

    ap.add_argument("--danger_norm", default="raw", choices=["raw", "minmax"], help="raw 更贴合 percent-era；minmax 复现 v5")
    ap.add_argument("--min_obs_rate", type=float, default=0.70)
    ap.add_argument("--wj_fuse_cap", type=float, default=0.45)

    ap.add_argument("--judge_save_trigger", default="zgap", choices=["always", "zgap", "gap", "jdiff"])
    ap.add_argument("--judge_save_zdelta", type=float, default=1.0)
    ap.add_argument("--judge_save_gap_thr", type=float, default=0.35)
    ap.add_argument("--judge_save_jdiff_thr", type=float, default=5.0)
    ap.add_argument("--judge_save_delta", type=float, default=3.0)
    ap.add_argument("--tauJ", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--deterministic", type=int, default=1, help="1 deterministic judge choice, 0 stochastic logistic")

    ap.add_argument("--disagree_thr20", type=float, default=20.0)
    ap.add_argument("--disagree_thr30", type=float, default=30.0)

    ap.add_argument("--notify_webhook", type=int, default=0)
    ap.add_argument("--notify_timeout", type=float, default=8.0)
    ap.add_argument("--notify_local", type=int, default=1)

    ap.add_argument("--sa_mode", default="none", choices=["none", "grid"])
    ap.add_argument("--sa_save_weekly", type=int, default=0, help="grid mode 下是否保存每个配置的 weekly csv (占空间)")
    ap.add_argument("--sa_limit", type=int, default=0, help=">0 则最多跑这么多个组合（防止你手滑爆炸）")

    ap.add_argument("--wj_min_list", default="")
    ap.add_argument("--wj_max_list", default="")
    ap.add_argument("--pop_gamma_list", default="")
    ap.add_argument("--danger_norm_list", default="")
    ap.add_argument("--min_obs_rate_list", default="")
    ap.add_argument("--wj_fuse_cap_list", default="")
    ap.add_argument("--tauJ_list", default="")
    ap.add_argument("--judge_save_trigger_list", default="")
    ap.add_argument("--judge_save_zdelta_list", default="")
    ap.add_argument("--judge_save_gap_thr_list", default="")
    ap.add_argument("--judge_save_jdiff_thr_list", default="")

    return ap.parse_args()


# -----------------------------
# main
# -----------------------------
def main_logic(args: argparse.Namespace) -> None:
    q1_out = Path(args.q1_outdir)
    fan_csv = q1_out / "q1_fan_share_estimates.csv"
    if not fan_csv.exists():
        raise FileNotFoundError(f"Missing: {fan_csv}")

    df = pd.read_csv(Path(args.data))
    # Column normalization: BOM / whitespace / slash names
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if ("celebrity_homecountry/region" in df.columns) and ("celebrity_homecountry_region" not in df.columns):
        df = df.rename(columns={"celebrity_homecountry/region": "celebrity_homecountry_region"})
    if "season" not in df.columns or "celebrity_name" not in df.columns:
        raise ValueError("data must contain at least: season, celebrity_name")

    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype(int)
    seasons = sorted(df["season"].dropna().unique().tolist())

    packs = {int(s): build_season_pack_flexible(df, int(s)) for s in seasons}

    fan_df = pd.read_csv(fan_csv)
    need_cols = {"season", "week", "celebrity_name", "fan_share_mean"}
    if not need_cols.issubset(set(fan_df.columns)):
        raise ValueError(f"fan csv missing {need_cols}, got {fan_df.columns.tolist()}")

    fan_df["season"] = pd.to_numeric(fan_df["season"], errors="coerce").astype(int)
    fan_df["week"] = pd.to_numeric(fan_df["week"], errors="coerce").astype(int)
    fan_df["celebrity_name_norm"] = fan_df["celebrity_name"].astype(str).map(_normalize_name)
    fan_df["fan_share_mean"] = pd.to_numeric(fan_df["fan_share_mean"], errors="coerce").fillna(0.0)
    fan_agg = fan_df.groupby(["season", "week", "celebrity_name_norm"], as_index=False)["fan_share_mean"].mean()

    outdir = Path(args.outdir) if str(args.outdir).strip() else (q1_out / "q4_v5_SA")
    _safe_mkdir(outdir)

    base_cfg = {
        "system": args.system,
        "pop_gamma": args.pop_gamma,
        "wj_min": args.wj_min,
        "wj_max": args.wj_max,
        "min_obs_rate": args.min_obs_rate,
        "wj_fuse_cap": args.wj_fuse_cap,
        "eps": args.eps,
        "tauJ": args.tauJ,
        "deterministic": args.deterministic,
        "judge_save_delta": args.judge_save_delta,
        "judge_save_trigger": args.judge_save_trigger,
        "judge_save_zdelta": args.judge_save_zdelta,
        "judge_save_gap_thr": args.judge_save_gap_thr,
        "judge_save_jdiff_thr": args.judge_save_jdiff_thr,
        "disagree_thr20": args.disagree_thr20,
        "disagree_thr30": args.disagree_thr30,
        "danger_norm": args.danger_norm,
        "wj_fuse_cap": args.wj_fuse_cap,
    }

    rng = np.random.default_rng(2026)

    if args.sa_mode == "none":
        notify(args, f"[Q4 v5-SA] start single run -> {outdir}")
        out_df, strata, summary, disagree20, disagree30 = simulate_once(
            packs=packs, seasons=seasons, fan_agg=fan_agg, cfg=base_cfg, rng=rng
        )
        out_df.to_csv(outdir / "q4_v5_sa_sim_results.csv", index=False)
        strata.to_csv(outdir / "disagreement_strata_table.csv", index=False)

        with open(outdir / "q4_v5_sa_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        if disagree20:
            pd.DataFrame(disagree20, columns=["season", "week", "l1_tv_pct"]).to_csv(
                outdir / "weeks_l1_ge_20.csv", index=False
            )
        if disagree30:
            pd.DataFrame(disagree30, columns=["season", "week", "l1_tv_pct"]).to_csv(
                outdir / "weeks_l1_ge_30.csv", index=False
            )

        notify(args, f"[Q4 v5-SA] done single run | hit_rate={summary.get('hit_rate')} | out={outdir}")
        return

    _safe_mkdir(outdir / "SA")
    notify(args, f"[Q4 v5-SA] start SA grid -> {outdir/'SA'}")

    grids: Dict[str, List[Any]] = {}
    if str(args.wj_min_list).strip():
        grids["wj_min"] = _parse_num_list(args.wj_min_list, float)
    if str(args.wj_max_list).strip():
        grids["wj_max"] = _parse_num_list(args.wj_max_list, float)
    if str(args.pop_gamma_list).strip():
        grids["pop_gamma"] = _parse_num_list(args.pop_gamma_list, float)
    if str(args.danger_norm_list).strip():
        grids["danger_norm"] = [s.strip() for s in str(args.danger_norm_list).split(",") if s.strip()]
    if str(args.min_obs_rate_list).strip():
        grids["min_obs_rate"] = _parse_num_list(args.min_obs_rate_list, float)
    if str(args.wj_fuse_cap_list).strip():
        grids["wj_fuse_cap"] = _parse_num_list(args.wj_fuse_cap_list, float)
    if str(args.tauJ_list).strip():
        grids["tauJ"] = _parse_num_list(args.tauJ_list, float)
    if str(args.judge_save_trigger_list).strip():
        grids["judge_save_trigger"] = [s.strip() for s in str(args.judge_save_trigger_list).split(",") if s.strip()]
    if str(args.judge_save_zdelta_list).strip():
        grids["judge_save_zdelta"] = _parse_num_list(args.judge_save_zdelta_list, float)
    if str(args.judge_save_gap_thr_list).strip():
        grids["judge_save_gap_thr"] = _parse_num_list(args.judge_save_gap_thr_list, float)
    if str(args.judge_save_jdiff_thr_list).strip():
        grids["judge_save_jdiff_thr"] = _parse_num_list(args.judge_save_jdiff_thr_list, float)

    combos = _cartesian_product(grids)
    if int(args.sa_limit) > 0:
        combos = combos[: int(args.sa_limit)]
    if not combos:
        combos = [{}]

    notify(args, f"[Q4 v5-SA] grid size = {len(combos)} (after sa_limit)")

    master_rows: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, ov in enumerate(combos, start=1):
        run_id = f"run{i:04d}"
        run_dir = outdir / "SA" / run_id
        _safe_mkdir(run_dir)

        cfg = dict(base_cfg)
        cfg.update(ov)

        if float(cfg.get("wj_min", 0.0)) > float(cfg.get("wj_max", 1.0)):
            cfg["wj_min"], cfg["wj_max"] = float(cfg["wj_max"]), float(cfg["wj_min"])

        out_df, strata, summary, _, _ = simulate_once(
            packs=packs,
            seasons=seasons,
            fan_agg=fan_agg,
            cfg=cfg,
            rng=np.random.default_rng(2026 + i),
        )

        with open(run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        strata.to_csv(run_dir / "disagreement_strata_table.csv", index=False)
        if int(args.sa_save_weekly) == 1:
            out_df.to_csv(run_dir / "weekly.csv", index=False)

        row = dict(cfg)
        for k in [
            "n_weeks",
            "hit_rate",
            "pred_judge_pct_mean",
            "actual_judge_pct_mean",
            "tech_strong_elim_rate_pred",
            "tech_strong_elim_rate_actual",
            "avg_deltaD",
            "avg_gap",
            "avg_l1_tv_pct",
            "judgesave_trigger_rate",
            "judgesave_used_rate",
        ]:
            row[k] = summary.get(k)
        row["run_id"] = run_id
        master_rows.append(row)

        if i % 10 == 0 or i == len(combos):
            notify(args, f"[Q4 v5-SA] grid progress {i}/{len(combos)}")

    master = pd.DataFrame(master_rows)
    master.to_csv(outdir / "SA" / "sa_summary_table.csv", index=False)

    if master.shape[0] > 0:
        m2 = master.copy()
        m2["hit_rate_num"] = pd.to_numeric(m2["hit_rate"], errors="coerce")
        m2.sort_values(["hit_rate_num"], ascending=False).drop(columns=["hit_rate_num"]).to_csv(
            outdir / "SA" / "sa_sorted_by_hit_rate.csv", index=False
        )

    dt = time.time() - t0
    notify(args, f"[Q4 v5-SA] done SA grid | runs={len(combos)} | seconds={dt:.1f} | out={outdir/'SA'}")


def main() -> None:
    args = parse_args()
    try:
        main_logic(args)
    except Exception as e:
        tb = traceback.format_exc()
        notify(args, f"[Q4 v5-SA] ERROR: {e}\n{tb}")
        raise

if __name__ == "__main__":
    main()
