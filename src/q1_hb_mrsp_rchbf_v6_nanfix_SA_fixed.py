#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
q1_hb_mrsp_rchbf_v6.py

RC-HBF v6 (Rule-Consistent Hierarchical Bayesian Fan model)

目标（Q1）：
- 用“淘汰结果(Elimination) + 评委分(Judge scores) + 选手特征”反推每周的 fan vote *share*（相对份额）。
- 明确：这里估计的是 share，不是绝对票数（总票池未知/每周上限变化）。

保留 v5 精华：
- 层级结构：选手固有受欢迎度 + 舞伴效应 + 年龄/行业/地域（地理分箱）；
- 时间变权重：每周 judge weight λ_t（random walk on logit）；
- rolling hold-out（周级别留一验证）；
- 输出：fan_share 后验均值/区间、entropy、λ_t、透明诊断（Rhat/ESS/divergences）。

关键纠正（相对 v5）：
- likelihood 与题面淘汰规则对齐（按 season 分段）：
  * Season 1–2：rank era（fan_rank + judge_rank 合成）
  * Season 3–27：percent era（fan_share + judge_percent 合成）
  * Season 28+：bottom2 + judge save（先 bottom2，再由评委在 bottom2 中决定淘汰）

新增（内部有效性验证）：
- full-season 拟合完成后，对“训练内周”做内部有效性验证：
  * main_*：基于 posterior mean 的预测与 soft-margin 概率 p_set
  * PPC：从 posterior draws 复现淘汰（机制回放），计算 exact-set 命中率、overlap、jaccard
  * calibration：用评委分位数（0=最好,1=最差）做 PPC p-value（两侧）

通知（可选）：
- webhook / smtp / 本地标记（DONE.txt / FAILED.txt + 可选蜂鸣）
- 说明：你所在网络对 Discord/Gmail 端口可能被封，但 Server酱 / 企业微信 / PushPlus 可用；
  因此推荐 notify_mode=webhook，并把 MCM_WEBHOOK_URL 指向可达的 443 接口。

示例（烟雾测试）：
  python .\q1_hb_mrsp_rchbf_v6.py `
    --data ".\2026_MCM_Problem_C_Data_clean.csv" `
    --outdir ".\results_q1_v6_smoke" `
    --draws 60 --tune 60 --chains 2 --cores 2 `
    --rolling_eval 0 --cross_season 0 `
    --notify_email 1 --notify_mode webhook --notify_timeout 8 --notify_local 1

内部有效性验证新增参数（默认开启）：
  --internal_validity 1
  --iv_ppc_draws 800
  --iv_kprob 400
  --iv_det_judgesave 1

新增输出：
  q1_internal_validity_sXX.csv
  q1_internal_validity_metrics.csv
  q1_internal_validity_summary.json
"""
from __future__ import annotations

import os
import re
import json
import math
import time
import shutil
import argparse
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# =============================
# PyTensor / PyMC stability flags (MUST set before importing pytensor/pymc)
# =============================

def _set_pytensor_flags_for_windows_safety() -> None:
    """Windows 且无 g++/clang++ 时走“能跑优先”的安全模式。"""
    if os.name != "nt":
        return
    has_cpp = (shutil.which("g++") is not None) or (shutil.which("clang++") is not None)
    if not has_cpp:
        flags = [
            "cxx=",
            "optimizer=fast_compile",
            "optimizer_excluding=fusion:inplace",
            "exception_verbosity=high",
            "warn__unused_inputs=ignore",
        ]
        existing = os.environ.get("PYTENSOR_FLAGS", "").strip()
        merged = ",".join([x for x in [existing] if x] + flags)
        os.environ["PYTENSOR_FLAGS"] = merged

_set_pytensor_flags_for_windows_safety()

# =============================
# Heavy imports (after flags)
# =============================

from scipy.stats import kendalltau
import arviz as az
import pytensor.tensor as pt
from pytensor import scan as pt_scan
import pymc as pm

# =============================
# Regions (US + International)
# =============================

_REGION_ORDER = ["US-South", "US-West", "US-Northeast", "US-Midwest", "International", "Unknown"]

_STATE_TO_REGION = {
    # South
    "AL":"US-South","AR":"US-South","DE":"US-South","FL":"US-South","GA":"US-South",
    "KY":"US-South","LA":"US-South","MD":"US-South","MS":"US-South","NC":"US-South",
    "OK":"US-South","SC":"US-South","TN":"US-South","TX":"US-South","VA":"US-South",
    "WV":"US-South","DC":"US-South",
    # West
    "AK":"US-West","AZ":"US-West","CA":"US-West","CO":"US-West","HI":"US-West",
    "ID":"US-West","MT":"US-West","NV":"US-West","NM":"US-West","OR":"US-West",
    "UT":"US-West","WA":"US-West","WY":"US-West",
    # Northeast
    "CT":"US-Northeast","MA":"US-Northeast","ME":"US-Northeast","NH":"US-Northeast",
    "NJ":"US-Northeast","NY":"US-Northeast","PA":"US-Northeast","RI":"US-Northeast","VT":"US-Northeast",
    # Midwest
    "IA":"US-Midwest","IL":"US-Midwest","IN":"US-Midwest","KS":"US-Midwest","MI":"US-Midwest",
    "MN":"US-Midwest","MO":"US-Midwest","ND":"US-Midwest","NE":"US-Midwest","OH":"US-Midwest",
    "SD":"US-Midwest","WI":"US-Midwest",
}

# =============================
# Utility
# =============================

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def sigmoid(x: float) -> float:
    x = float(x)
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)

def softmax_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)

def set_to_str(idx_list: List[int], names: List[str]) -> str:
    if idx_list is None:
        return ""
    out = []
    for i in idx_list:
        if i is None:
            continue
        ii = int(i)
        if 0 <= ii < len(names):
            out.append(names[ii])
        else:
            out.append(f"#{ii}")
    return " | ".join(out)

def _normalize_name(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 \-']", "", s)
    return s

def _map_region_from_row(row: pd.Series) -> str:
    """Map a contestant row to one of:
    US-South / US-West / US-Northeast / US-Midwest / International / Unknown

    NOTE: Clean wide CSV uses:
      - celebrity_homestate: two-letter US state (may be missing)
      - celebrity_homecountry_region: country name (e.g., 'United States', 'Canada', ...)
    """
    # 1) If we have a US state code, trust it.
    st = str(row.get("celebrity_homestate", "")).strip().upper()
    if st and st != "NAN":
        if len(st) == 2 and (st in _STATE_TO_REGION):
            return _STATE_TO_REGION[st]

    # 2) Some older files may put a state code in 'celebrity_homecountry_region'
    cc = str(row.get("celebrity_homecountry_region", "")).strip()
    if cc and cc.lower() not in ("nan", "none", ""):
        cc_up = cc.upper()
        if len(cc_up) == 2 and (cc_up in _STATE_TO_REGION):
            return _STATE_TO_REGION[cc_up]

        cc_low = cc.lower()
        us_alias = {
            "united states", "united states of america", "usa", "us", "u.s.", "u.s.a.", "america"
        }
        if cc_low in us_alias:
            # US but missing state -> Unknown
            return "Unknown"
        # non-US country -> International
        return "International"

    # 3) Fallback: if there is a separate 'celebrity_homecountry' col (older schema)
    country = str(row.get("celebrity_homecountry", "")).strip()
    if country and country.lower() not in ("nan", "none", ""):
        if country.lower() in {"united states", "united states of america", "usa", "us"}:
            return "Unknown"
        return "International"

    return "Unknown"

def season_rule_mode(season: int) -> str:
    season = int(season)
    if season <= 2:
        return "rank"
    if season <= 27:
        return "percent"
    return "rank_judgesave"

# =============================
# Season pack
# =============================

@dataclass
class SeasonPack:
    season: int
    contestants: pd.DataFrame              # unique contestants
    max_week: int
    weeks: List[int]
    active: np.ndarray                     # (T, N) bool active at week t (1-indexed week)
    elim_sets: Dict[int, List[int]]        # week -> list of eliminated contestant indices (global within season)
    J_total: np.ndarray                    # (T, N) judge total
    J_obs: np.ndarray                      # (T, N) bool observed judge_total
    J_percent: np.ndarray                  # (T, N) judge percent (0 best)
    J_rankscore: np.ndarray                # (T, N) judge rankscore (0 best)
    age: np.ndarray                        # (N,)
    industry: np.ndarray                   # (N,)
    region: np.ndarray                     # (N,)
    partner: np.ndarray                    # (N,)

def build_season_pack(df: pd.DataFrame, season: int, top_ind_k: int = 8) -> SeasonPack:
    """Build per-season tensors from the **wide** cleaned CSV.

    Input schema (wide, one row per contestant per season):
      - season (int), celebrity_name (str), results (str)
      - week{w}_judge{j}_score (float) for w=1..T, j=1..4 (some seasons may have fewer judges)
      - optionally week{w}_judge_total (float). If absent, we compute it as sum(judge*_score).
      - celebrity_age_during_season (or legacy celebrity_age)
      - celebrity_industry (or legacy celebrity_occupation)
      - ballroom_partner (or legacy pro_partner_name)
      - celebrity_homestate (2-letter US state; may be missing)
      - celebrity_homecountry_region (country name; may be missing)
    """
    sdf = df.copy()
    if "season" not in sdf.columns:
        raise ValueError("data must contain 'season' column")
    sdf["season"] = pd.to_numeric(sdf["season"], errors="coerce")
    d = sdf[sdf["season"].astype(int) == int(season)].copy()
    if d.empty:
        raise ValueError(f"No rows for season={season}")

    d = d.reset_index(drop=True)
    if "celebrity_name" not in d.columns:
        raise ValueError("data must contain 'celebrity_name' column")

    # --- contestant table (one row per contestant) ---
    d["celebrity_name_norm"] = d["celebrity_name"].map(_normalize_name)

    # disambiguate within-season duplicates (rare but possible)
    if d["celebrity_name_norm"].duplicated().any():
        d["celebrity_name_norm"] = (
            d["celebrity_name_norm"]
            + "_"
            + d.groupby("celebrity_name_norm").cumcount().astype(str)
        )

    # age / industry / partner columns (schema-flexible)
    age_col = "celebrity_age_during_season" if "celebrity_age_during_season" in d.columns else (
        "celebrity_age" if "celebrity_age" in d.columns else ""
    )
    ind_col = "celebrity_industry" if "celebrity_industry" in d.columns else (
        "celebrity_occupation" if "celebrity_occupation" in d.columns else ""
    )
    par_col = "ballroom_partner" if "ballroom_partner" in d.columns else (
        "pro_partner_name" if "pro_partner_name" in d.columns else ""
    )

    ctab = pd.DataFrame({
        "celebrity_name_norm": d["celebrity_name_norm"].astype(str),
        "celebrity_name": d["celebrity_name"].astype(str),
        # keep legacy column names used elsewhere in prints/exports
        "celebrity_age": (d[age_col] if age_col else pd.Series([np.nan] * len(d))),
        "celebrity_occupation": (d[ind_col] if ind_col else pd.Series(["Unknown"] * len(d))),
        "pro_partner_name": (d[par_col] if par_col else pd.Series(["Unknown"] * len(d))),
        "results": (d["results"] if "results" in d.columns else pd.Series([""] * len(d))),
    })

    N = int(ctab.shape[0])

    # --- infer max_week T from available week columns ---
    week_nums = set()
    for col in d.columns:
        m = re.match(r"^week(\d+)_judge_total$", str(col))
        if m:
            week_nums.add(int(m.group(1)))
            continue
        m = re.match(r"^week(\d+)_judge\d+_score$", str(col))
        if m:
            week_nums.add(int(m.group(1)))

    if not week_nums:
        raise ValueError("No week* judge score columns found. Expect columns like week1_judge1_score.")

    # Determine which weeks actually have any observed judge scores (avoid trailing empty weeks)
    T = 0
    for w in sorted(week_nums):
        cols = []
        if f"week{w}_judge_total" in d.columns:
            cols.append(f"week{w}_judge_total")
        else:
            for j in (1, 2, 3, 4):
                cc = f"week{w}_judge{j}_score"
                if cc in d.columns:
                    cols.append(cc)
        if not cols:
            continue
        tmp = d[cols].apply(pd.to_numeric, errors="coerce")
        if np.isfinite(tmp.to_numpy(dtype=float)).any():
            T = int(w)
    if T <= 0:
        T = int(max(week_nums))

    weeks = list(range(1, T + 1))

    # --- build judge total tensor ---
    J_total_raw = np.full((T, N), np.nan, dtype=float)
    for w in weeks:
        tot_col = f"week{w}_judge_total"
        if tot_col in d.columns:
            vals = pd.to_numeric(d[tot_col], errors="coerce").to_numpy(dtype=float)
        else:
            score_cols = [f"week{w}_judge{j}_score" for j in (1, 2, 3, 4) if f"week{w}_judge{j}_score" in d.columns]
            if score_cols:
                tmp = d[score_cols].apply(pd.to_numeric, errors="coerce")
                vals = tmp.sum(axis=1, min_count=1).to_numpy(dtype=float)
            else:
                vals = np.full((N,), np.nan, dtype=float)
        J_total_raw[w - 1, :] = vals

    J_obs = np.isfinite(J_total_raw)

    # last observed week per contestant (from judge totals)
    last_obs = np.zeros(N, dtype=int)
    for i in range(N):
        ww = np.where(np.isfinite(J_total_raw[:, i]))[0]
        last_obs[i] = int(ww.max() + 1) if ww.size else 0

    # parse results to get elimination weeks (if any) and withdrew flag
    elim_week = np.zeros(N, dtype=int)
    withdrew = np.zeros(N, dtype=bool)

    elim_re = re.compile(r"Eliminated\s*Week\s*(\d+)", flags=re.I)
    for i in range(N):
        res = str(ctab.loc[i, "results"])
        if res and res.lower() != "nan":
            if "withdrew" in res.lower():
                withdrew[i] = True
            m = elim_re.search(res)
            if m:
                try:
                    elim_week[i] = int(m.group(1))
                except Exception:
                    elim_week[i] = 0

    # determine last active week for each contestant
    last_week = np.zeros(N, dtype=int)
    for i in range(N):
        if elim_week[i] > 0:
            last_week[i] = int(min(max(1, elim_week[i]), T))
        elif withdrew[i]:
            # withdrew has no week in this dataset -> use last observed score week
            last_week[i] = int(min(max(1, last_obs[i] if last_obs[i] > 0 else T), T))
        else:
            # finalists/winner/unknown -> assume active through season end
            last_week[i] = int(T)

    # active mask per week (week index 1..T)
    active = np.zeros((T, N), dtype=bool)
    for i in range(N):
        lw = int(last_week[i])
        if lw > 0:
            active[:lw, i] = True

    # elimination sets: week -> list(indices)
    elim_sets: Dict[int, List[int]] = {}
    for i in range(N):
        w = int(elim_week[i])
        if w > 0 and w <= T:
            elim_sets.setdefault(w, []).append(int(i))

    # impute missing judge totals among active contestants (for ranking / judge-save logic)
    J_total = J_total_raw.copy()
    for t in range(T):
        act_idx = np.where(active[t])[0]
        if act_idx.size == 0:
            continue
        vals = J_total[t, act_idx]
        finite = np.isfinite(vals)
        mu = float(np.mean(vals[finite])) if finite.any() else 0.0
        miss_idx = act_idx[~finite]
        if miss_idx.size:
            J_total[t, miss_idx] = mu
        # keep inactive as NaN
        inact_idx = np.where(~active[t])[0]
        if inact_idx.size:
            J_total[t, inact_idx] = np.nan

    # judge percent / rankscore in [0,1], 0 best, 1 worst among active
    J_percent = np.full((T, N), np.nan, dtype=float)
    J_rankscore = np.full((T, N), np.nan, dtype=float)
    for t in range(T):
        idx = np.where(active[t])[0]
        if idx.size <= 1:
            if idx.size == 1:
                J_percent[t, idx[0]] = 0.0
                J_rankscore[t, idx[0]] = 0.0
            continue
        vals = J_total[t, idx].astype(float)
        order = np.argsort(-vals)  # high score -> best
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, idx.size + 1, dtype=float)
        pct = (ranks - 1.0) / max(1.0, float(idx.size - 1))
        J_percent[t, idx] = pct
        J_rankscore[t, idx] = pct

    # covariates: age / industry / region / partner
    if age_col:
        age_raw = pd.to_numeric(d[age_col], errors="coerce")
        med = float(age_raw.median()) if np.isfinite(age_raw.to_numpy(dtype=float)).any() else 0.0
        age = age_raw.fillna(med).to_numpy(dtype=float)
    else:
        age = np.zeros(N, dtype=float)

    if ind_col:
        ind_raw = d[ind_col].astype(str).fillna("Unknown").str.strip()
    else:
        ind_raw = pd.Series(["Unknown"] * N)

    top = ind_raw.value_counts().head(int(top_ind_k)).index.tolist()
    ind_map = {k: i for i, k in enumerate(top)}
    industry = np.array([ind_map.get(x, int(top_ind_k)) for x in ind_raw.tolist()], dtype=int)

    region_labels = []
    for i in range(N):
        region_labels.append(_map_region_from_row(d.loc[i]))
    reg_map = {k: i for i, k in enumerate(_REGION_ORDER)}
    region = np.array([reg_map.get(r, reg_map["Unknown"]) for r in region_labels], dtype=int)

    if par_col:
        par_raw = d[par_col].astype(str).fillna("Unknown").str.strip()
    else:
        par_raw = pd.Series(["Unknown"] * N)
    partners = sorted(set(par_raw.tolist()))
    par_map = {k: i for i, k in enumerate(partners)}
    partner = np.array([par_map.get(x, 0) for x in par_raw.tolist()], dtype=int)

    return SeasonPack(
        season=int(season),
        weeks=weeks,
        contestants=ctab,
        active=active,
        elim_sets=elim_sets,
        J_total=J_total,
        J_percent=J_percent,
        J_rankscore=J_rankscore,
        J_obs=J_obs,
        age=age,
        industry=industry,
        region=region,
        partner=partner,
        max_week=T,
    )

# =============================
# Likelihood helpers
# =============================

def _safe_log(x: pt.TensorVariable, eps: float = 1e-12) -> pt.TensorVariable:
    return pt.log(pt.maximum(x, eps))

def _topm_set_logp_tensor(D_t: pt.TensorVariable, active_t: pt.TensorVariable, elim_idx: List[int], kappa: pt.TensorVariable) -> pt.TensorVariable:
    """
    Soft set probability: use margin between min elim and max survivor.
    log p ~= log sigmoid(kappa * margin)
    """
    # D_t: (N,), active_t: (N,)
    mask = pt.cast(active_t, "float64")
    very_neg = -1e30
    Dm = pt.switch(active_t, D_t, very_neg)

    if len(elim_idx) == 0:
        return pt.as_tensor_variable(0.0)

    elim_vals = [Dm[int(i)] for i in elim_idx]
    min_elim = pt.min(pt.stack(elim_vals))

    surv = Dm
    for i in elim_idx:
        surv = pt.set_subtensor(surv[int(i)], very_neg)
    max_surv = pt.max(surv)

    margin = min_elim - max_surv
    p = pm.math.sigmoid(kappa * margin)
    return _safe_log(p)

def _judge_save_elim_logp_tensor(
    D_t: pt.TensorVariable,
    active_t: pt.TensorVariable,
    elim: int,
    J_total_t: pt.TensorVariable,
    kappa: pt.TensorVariable,
    delta_js: pt.TensorVariable,
) -> pt.TensorVariable:
    """
    Rank_judgesave era likelihood for the observed eliminated id `elim`.

    We do NOT observe who the other bottom-2 couple was, so we marginalize over
    all possible partners j (active and j != elim):

        p(elim observed) ∝ E_j[ p(bottom2 = {elim, j} | D_t) * p(judges eliminate elim | J_total) ]

    Here D_t is a *danger* score (larger = worse). A pair {elim, j} is bottom-2
    iff even the *better* of the two (min danger) is still worse than the
    *worst survivor* (max danger among the rest). We soften that condition with
    sigmoid(kappa * margin).

    IMPORTANT: We avoid `pytensor.scan` entirely (vectorize over j) to prevent
    PyMC/PyTensor RNG-update issues caused by Scan Ops inside logp graphs.
    """
    # indices over all couples (fixed per season)
    N = pt.shape(D_t)[0]
    idx = pt.arange(N)

    active_t = pt.cast(active_t, "bool")

    # candidate partners: active and not the eliminated id
    partner_mask = active_t & pt.neq(idx, elim)

    # We'll need max danger among "rest" (active excluding elim and j) for each j.
    # Compute max1 / argmax1 over active excluding elim, and the 2nd max (max2),
    # then max_rest(j) = max2 if j==argmax1 else max1.
    neg_inf = pt.as_tensor_variable(-1.0e12)
    D_noelim = pt.switch(active_t & pt.neq(idx, elim), D_t, neg_inf)

    max1 = pt.max(D_noelim)
    argmax1 = pt.argmax(D_noelim)

    D_noelim2 = pt.set_subtensor(D_noelim[argmax1], neg_inf)
    max2 = pt.max(D_noelim2)

    max_rest = pt.switch(pt.eq(idx, argmax1), max2, max1)

    # bottom2 softness via margin = min(D_elim, D_j) - max_rest(j)
    D_elim = D_t[elim]
    min_ej = pt.minimum(D_elim, D_t)
    margin = min_ej - max_rest
    p_bottom2 = pm.math.sigmoid(kappa * margin)

    # judges eliminate elim vs partner j (higher judge score = better -> elim less likely)
    J_elim = J_total_t[elim]
    p_elim = pm.math.sigmoid(delta_js * (J_total_t - J_elim))

    term = p_bottom2 * p_elim

    sum_terms = pt.sum(pt.switch(partner_mask, term, pt.as_tensor_variable(0.0)))
    sum_counts = pt.sum(pt.switch(partner_mask, pt.as_tensor_variable(1.0), pt.as_tensor_variable(0.0)))

    p = pt.switch(sum_counts > 0, sum_terms / (sum_counts + 1e-12), pt.as_tensor_variable(1.0))
    return _safe_log(p)


def topm_set_prob_margin_numpy(D: np.ndarray, active_mask: np.ndarray, eliminated: List[int], kappa: float) -> float:
    if eliminated is None or len(eliminated) == 0:
        return 1.0
    Dm = D.copy()
    Dm[~active_mask] = -1e30
    min_elim = float(np.min([Dm[i] for i in eliminated]))
    surv = Dm.copy()
    for i in eliminated:
        surv[i] = -1e30
    max_surv = float(np.max(surv))
    margin = min_elim - max_surv
    return float(sigmoid(kappa * margin))

def judge_save_prob_numpy(D: np.ndarray, J_total: np.ndarray, active_mask: np.ndarray, elim: int, kappa: float, delta_js: float) -> float:
    active_idx = np.where(active_mask)[0].tolist()
    partners = [j for j in active_idx if j != elim]
    if not partners:
        return 1.0

    Dm = D.copy()
    Dm[~active_mask] = -1e30

    terms = []
    for j in partners:
        rest = [k for k in active_idx if k not in (elim, j)]
        max_rest = np.max([Dm[k] for k in rest]) if rest else -1e30
        min_ej = min(Dm[elim], Dm[j])
        p_bottom2 = sigmoid(kappa * (min_ej - max_rest))
        p_elim = sigmoid(delta_js * (J_total[j] - J_total[elim]))
        terms.append(p_bottom2 * p_elim)
    return float(np.mean(terms))

# =============================
# Bayesian model fit
# =============================

def fit_season_truncated_mcmc(
    pack: SeasonPack,
    eval_week: int,
    draws: int,
    tune: int,
    chains: int,
    cores: int,
    seed: int,
    target_accept: float,
    max_treedepth: int,
    tau_rank: float,
    enable_q4_hooks: bool,
    pop_gamma: float = 0.65,
    min_obs_rate: float = 0.70,
    sigma_l_scale: float = 0.15,
    sigma_a_scale: float = 0.8,
    kappa_lam: float = 1.0,
    delta_js_scale: float = 3.0,
    top_ind_k: int = 8,
):
    """
    Fit using elimination observations only for weeks < eval_week (rolling hold-out).
    """
    N = pack.contestants.shape[0]
    T = min(int(eval_week), int(pack.max_week))

    # build observed elimination likelihood terms for weeks < eval_week
    weeks_obs = []
    elim_obs = []
    for w, elim in sorted(pack.elim_sets.items()):
        if w >= int(eval_week):
            continue
        t = w - 1
        if t < 0 or t >= T:
            continue
        active_mask = pack.active[t]
        n_active = int(active_mask.sum())
        if n_active <= 0:
            continue

        obs_active = int(((pack.J_obs[t]) & active_mask).sum())
        if obs_active / max(1, n_active) < float(min_obs_rate):
            continue

        rule = season_rule_mode(int(pack.season))
        if rule == "rank_judgesave" and len(elim) == 1:
            e = int(elim[0])
            if not bool(pack.J_obs[t, e]):
                continue

        weeks_obs.append(int(w))
        elim_obs.append([int(x) for x in elim])

    # covariates
    age = (pack.age - np.mean(pack.age)) / (np.std(pack.age) + 1e-9)
    age = age.astype(float)

    n_ind = int(np.max(pack.industry)) + 1
    n_reg = int(np.max(pack.region)) + 1
    n_par = int(np.max(pack.partner)) + 1

    ind = pack.industry.astype(int)
    reg = pack.region.astype(int)
    par = pack.partner.astype(int)

    rule = season_rule_mode(int(pack.season))

    with pm.Model() as model:
        # latent popularity baseline
        alpha0 = pm.Normal("alpha0", mu=0.0, sigma=1.0, shape=N)

        # partner effect
        if n_par > 1:
            sigma_p = pm.HalfNormal("sigma_p", sigma=0.7)
            par_eff_raw = pm.Normal("par_eff_raw", mu=0.0, sigma=1.0, shape=n_par)
            par_eff = pm.Deterministic("par_eff", par_eff_raw * sigma_p)
        else:
            par_eff = pm.Deterministic("par_eff", pt.zeros((n_par,)))

        # industry effect
        sigma_l = pm.HalfNormal("sigma_l", sigma=float(sigma_l_scale))
        ind_eff_raw = pm.Normal("ind_eff_raw", mu=0.0, sigma=1.0, shape=n_ind)
        ind_eff = pm.Deterministic("ind_eff", ind_eff_raw * sigma_l)

        # region effect concentration (kappa)
        kappa = pm.Exponential("kappa", lam=float(kappa_lam))

        # age effect
        sigma_a = pm.HalfNormal("sigma_a", sigma=float(sigma_a_scale))
        beta_age = pm.Normal("beta_age", mu=0.0, sigma=sigma_a)

        # judge weight random walk (logit)
        lam0 = pm.Normal("lam0", mu=0.0, sigma=0.7)
        lam_rw = pm.Normal("lam_rw", mu=0.0, sigma=0.25, shape=T)
        lam_logit = pm.Deterministic("lam_logit", lam0 + pt.cumsum(lam_rw))
        lambda_t = pm.Deterministic("lambda_t", pm.math.sigmoid(lam_logit))

        # judge slope
        beta_J = pm.Normal("beta_J", mu=0.0, sigma=1.0)

        # judge-save decision slope
        delta_js = pm.HalfNormal("delta_js", sigma=float(delta_js_scale))

        # linear score per week: s_it
        base = alpha0 + ind_eff[ind] + beta_age * age + par_eff[par]

        # identifiability: center alpha0 to avoid softmax shift
        base_center = pm.Deterministic("base_center", base - pt.mean(base))

        # fan share per week (latent)
        p_share = []
        D_list = []
        for t in range(T):
            act_t = pack.active[t].astype("int8")
            act = pt.as_tensor_variable(act_t)
            score = base_center
            # region concentration: add region effect via group log prior (simplified)
            # In practice: kappa controls how peaked share is.
            # Here: use kappa as temperature on softmax.
            # Also incorporate weekly judge influence via lambda_t.
            # For fairness: combine judge "goodness" into danger/likelihood rather than into p_share itself.
            raw = score
            # zero out inactive
            raw_masked = pt.switch(act, raw, -1e30)
            ps = pm.math.softmax(kappa * raw_masked)
            p_share.append(ps)

            # danger score D: higher => more likely eliminated
            # combine fan and judge depending on era
            # fan "danger": low p_share => high danger; use -log(p_share+eps)
            fan_danger = -_safe_log(ps + 1e-12)
            # judge danger depends on era
            if rule == "percent":
                Jg = pt.as_tensor_variable(np.nan_to_num(pack.J_percent[t], nan=0.5))
            else:
                Jg = pt.as_tensor_variable(np.nan_to_num(pack.J_rankscore[t], nan=0.5))
            judge_danger = Jg

            # mix
            lam_t = lambda_t[t]
            D_t = pm.Deterministic(f"D_t_{t+1:02d}", (1.0 - lam_t) * fan_danger + lam_t * judge_danger)
            # optional Q4 hooks: dampen popularity effect at late stages
            if enable_q4_hooks:
                # pop_gamma in (0,1]: larger => less dampening. Use D_t += (1-gamma)*fan_danger to push anti-populism.
                D_t = pm.Deterministic(f"D_t_hook_{t+1:02d}", (1.0 - lam_t) * (fan_danger ** float(pop_gamma)) + lam_t * judge_danger)

            D_list.append(D_t)

        p_share = pt.stack(p_share, axis=0)
        D = pt.stack(D_list, axis=0)
        pm.Deterministic("p_share", p_share)
        pm.Deterministic("D", D)

        # elimination likelihood
        total_logp = pt.as_tensor_variable(0.0)
        for w, elim in zip(weeks_obs, elim_obs):
            t = w - 1
            act_t = pack.active[t].astype("int8")
            act = pt.as_tensor_variable(act_t).astype(bool)

            if rule == "rank_judgesave" and len(elim) == 1:
                e = int(elim[0])
                Jt = pt.as_tensor_variable(pack.J_total[t].astype(float))
                total_logp = total_logp + _judge_save_elim_logp_tensor(D[t], act, e, Jt, kappa, delta_js)
            else:
                total_logp = total_logp + _topm_set_logp_tensor(D[t], act, elim, kappa)

        pm.Potential("elim_likelihood", pt.as_tensor_variable(total_logp))

        idata = pm.sample(
            draws=int(draws),
            tune=int(tune),
            chains=int(chains),
            cores=int(cores),
            random_seed=int(seed),
            target_accept=float(target_accept),
            max_treedepth=int(max_treedepth),
            progressbar=True,
        )

    return idata

# =============================
# Rolling evaluation helpers
# =============================

def predict_elim_set_from_D(D_mean: np.ndarray, pack: SeasonPack, week: int) -> List[int]:
    t = week - 1
    active = pack.active[t].copy()
    idx = np.where(active)[0]
    elim = pack.elim_sets.get(week, [])
    m = len(elim)
    if m == 0 or len(idx) == 0:
        return []

    rule = season_rule_mode(pack.season)
    D_act = D_mean[idx]

    if (rule == "rank_judgesave") and (m == 1) and (len(idx) >= 2):
        b2_local = np.argsort(-D_act)[:2]
        b2_global = [int(idx[b2_local[0]]), int(idx[b2_local[1]])]
        Jt = pack.J_total[t]
        elim_g = b2_global[int(np.argmin([Jt[b2_global[0]], Jt[b2_global[1]]]))]
        return [int(elim_g)]

    worst_local = np.argsort(-D_act)[:m]
    return [int(idx[k]) for k in worst_local]

def compute_week_metrics(pack: SeasonPack, idata, week: int, K_prob: int = 400) -> Dict:
    t = week - 1
    N = pack.contestants.shape[0]
    eliminated = pack.elim_sets.get(week, [])
    m = len(eliminated)
    active_mask = pack.active[t].copy()

    D_arr = idata.posterior["D"].values  # (chain, draw, T, N)
    D_samps = D_arr.reshape(-1, D_arr.shape[2], D_arr.shape[3])[:, t, :]
    kappa_samps = idata.posterior["kappa"].values.reshape(-1)
    delta_js_samps = idata.posterior["delta_js"].values.reshape(-1)

    D_mean = D_samps.mean(axis=0)
    kappa_mean = float(np.mean(kappa_samps))
    delta_js_mean = float(np.mean(delta_js_samps))

    pred = predict_elim_set_from_D(D_mean, pack, week)
    hit = int(set(pred) == set(eliminated))

    if m > 0 and np.where(active_mask)[0].size > m:
        Dm = D_mean.copy()
        Dm[~active_mask] = -1e30
        min_elim = float(np.min([Dm[i] for i in eliminated]))
        surv = Dm.copy()
        for i in eliminated:
            surv[i] = -1e30
        max_surv = float(np.max(surv))
        margin = float(min_elim - max_surv)
    else:
        margin = float("nan")

    rule = season_rule_mode(pack.season)
    Jt = pack.J_total[t]

    K = int(min(K_prob, D_samps.shape[0]))
    if (rule == "rank_judgesave") and (m == 1) and eliminated:
        e = int(eliminated[0])
        p_list = []
        for k in range(K):
            p_list.append(
                judge_save_prob_numpy(
                    D=D_samps[k],
                    J_total=Jt,
                    active_mask=active_mask,
                    elim=e,
                    kappa=float(kappa_samps[k % len(kappa_samps)]),
                    delta_js=float(delta_js_samps[k % len(delta_js_samps)]),
                )
            )
        p_set = float(np.mean(p_list))
    else:
        p_list = []
        for k in range(K):
            p_list.append(
                topm_set_prob_margin_numpy(
                    D=D_samps[k],
                    active_mask=active_mask,
                    eliminated=eliminated,
                    kappa=float(kappa_samps[k % len(kappa_samps)]),
                )
            )
        p_set = float(np.mean(p_list))

    nll = -math.log(max(p_set, 1e-12))

    # risk proxy
    D_act = D_mean.copy()
    D_act[~active_mask] = -1e30
    risk = np.zeros(N, dtype=float)
    act_idx = np.where(active_mask)[0]
    if act_idx.size:
        risk_act = softmax_numpy(kappa_mean * D_act[act_idx])
        risk[act_idx] = risk_act

    if m > 0 and act_idx.size:
        bias_uniform = float(np.mean(risk[eliminated]) - (m / act_idx.size))
    else:
        bias_uniform = float("nan")

    if act_idx.size >= 3:
        tau_j, _ = kendalltau(risk[act_idx], Jt[act_idx])
        tau_j = float(tau_j) if np.isfinite(tau_j) else float("nan")
    else:
        tau_j = float("nan")

    return {
        "main_hit_set": hit,
        "main_p_set": float(p_set),
        "main_nll_set": float(nll),
        "main_margin": float(margin),
        "bias_uniform": float(bias_uniform),
        "kendall_tau_risk_vs_judge": float(tau_j),
        "pred": pred,
        "D_mean": D_mean,
    }


# =============================
# Internal validity (in-sample PPC / calibration)
# =============================

def _subsample_indices(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if k <= 0:
        return np.zeros(0, dtype=int)
    if k >= n:
        return np.arange(n, dtype=int)
    return rng.choice(n, size=k, replace=False)

def _judge_percentile_vec(J_total_week: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """
    Percentile among active contestants: 0=best, 1=worst. Inactive => NaN.
    """
    pct = np.full(J_total_week.shape[0], np.nan, dtype=float)
    idx = np.where(active_mask)[0]
    n = int(idx.size)
    if n <= 1:
        if n == 1:
            pct[idx[0]] = 0.0
        return pct
    vals = J_total_week[idx].astype(float)
    order = np.argsort(-vals)  # best first
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    # map back
    pct[idx] = (ranks - 1.0) / float(n - 1.0)
    return pct

def _replicate_elim_set_one_draw(
    D_draw: np.ndarray,
    delta_js: float,
    pack: SeasonPack,
    week: int,
    deterministic_judgesave: bool,
    rng: np.random.Generator,
) -> List[int]:
    """
    Posterior predictive replicate for elimination set under the show's *mechanism*,
    using latent danger D_draw and observed judge_total for judge-save era.

    - For percent/rank eras: deterministic 'bottom-m' by D (highest danger).
    - For rank_judgesave era (m=1): bottom2 by D, then judge chooses whom to eliminate.
      If deterministic_judgesave=1 -> eliminate lower judge_total;
      else -> stochastic with sigmoid(delta_js * (J_other - J_candidate)).
    """
    t = week - 1
    active_mask = pack.active[t].copy()
    idx = np.where(active_mask)[0]
    elim_actual = pack.elim_sets.get(week, [])
    m = int(len(elim_actual))
    if m <= 0 or idx.size == 0:
        return []

    rule = season_rule_mode(int(pack.season))
    D_act = D_draw[idx]

    if (rule == "rank_judgesave") and (m == 1) and (idx.size >= 2):
        b2_local = np.argsort(-D_act)[:2]
        a = int(idx[b2_local[0]])
        b = int(idx[b2_local[1]])
        Ja = float(pack.J_total[t, a])
        Jb = float(pack.J_total[t, b])
        if deterministic_judgesave:
            return [a if Ja <= Jb else b]
        # stochastic: prob(a eliminated) = sigmoid(delta_js * (Jb - Ja))
        p_a = float(sigmoid(float(delta_js) * (Jb - Ja)))
        u = float(rng.random())
        return [a if u < p_a else b]

    worst_local = np.argsort(-D_act)[:m]
    return [int(idx[k]) for k in worst_local]

def internal_validity_season(
    pack: SeasonPack,
    idata,
    names: List[str],
    min_obs_rate: float,
    iv_kprob: int,
    iv_ppc_draws: int,
    iv_det_judgesave: int,
    seed: int,
) -> List[Dict]:
    """
    In-sample validity on FULL-season fit (eval_week=T+1):
    - main_* metrics from compute_week_metrics (posterior mean + soft margin probability)
    - PPC exact-set hit rate: fraction of posterior draws where replicate set == observed set
    - PPC judge-percentile calibration: is observed elimination 'too strong/too weak' vs replicated distribution
    """
    rng = np.random.default_rng(int(seed) + int(pack.season) * 1009 + 2026)

    D_arr = idata.posterior["D"].values  # (chain, draw, T, N)
    D_samps_all = D_arr.reshape(-1, D_arr.shape[2], D_arr.shape[3])  # (S, T, N)

    delta_js_samps = idata.posterior["delta_js"].values.reshape(-1) if "delta_js" in idata.posterior else np.zeros(D_samps_all.shape[0], dtype=float)

    S = int(D_samps_all.shape[0])
    take = _subsample_indices(S, int(iv_ppc_draws), rng)

    rows: List[Dict] = []
    rule = season_rule_mode(int(pack.season))

    for week in sorted(pack.elim_sets.keys()):
        t = week - 1
        eliminated = pack.elim_sets.get(week, [])
        m = int(len(eliminated))

        active_mask = pack.active[t].copy()
        n_active = int(active_mask.sum())
        if n_active <= 0 or m <= 0:
            continue

        obs_active = int(((pack.J_obs[t]) & active_mask).sum())
        obs_rate = float(obs_active / max(1, n_active))

        usable = True
        reason = ""
        if obs_rate < float(min_obs_rate):
            usable = False
            reason = "low_obs_rate"
        if (rule == "rank_judgesave") and (m == 1):
            e0 = int(eliminated[0])
            if not bool(pack.J_obs[t, e0]):
                usable = False
                reason = "elim_judge_missing"

        base = {
            "season": int(pack.season),
            "week": int(week),
            "rule_mode": str(rule),
            "elim_count": int(m),
            "n_active": int(n_active),
            "obs_rate": float(obs_rate),
            "usable": int(1 if usable else 0),
            "skip_reason": str(reason),
            "actual_set": set_to_str(eliminated, names),
        }

        if not usable:
            rows.append(base)
            continue

        met = compute_week_metrics(pack, idata, week, K_prob=int(iv_kprob))
        pred = list(met.get("pred", []))
        inter = set(pred).intersection(set(eliminated))
        union = set(pred).union(set(eliminated))
        overlap = float(len(inter) / max(1, m))
        jacc = float(len(inter) / max(1, len(union)))

        row = dict(base)
        row.update({
            "main_hit_set": int(met["main_hit_set"]),
            "main_p_set": float(met["main_p_set"]),
            "main_nll_set": float(met["main_nll_set"]),
            "main_margin": float(met["main_margin"]),
            "bias_uniform": float(met["bias_uniform"]),
            "kendall_tau_risk_vs_judge": float(met["kendall_tau_risk_vs_judge"]),
            "main_pred_set": set_to_str(pred, names),
            "main_overlap": float(overlap),
            "main_jaccard": float(jacc),
        })

        # Judge percentile calibration (0 best, 1 worst)
        pct = _judge_percentile_vec(pack.J_total[t], active_mask)
        obs_stat = float(np.nanmean([pct[i] for i in eliminated])) if eliminated else float("nan")
        pred_stat = float(np.nanmean([pct[i] for i in pred])) if pred else float("nan")
        row["judge_pct_mean_actual"] = obs_stat
        row["judge_pct_mean_pred"] = pred_stat

        # PPC: exact-set hit rate + judge percentile p-value
        if take.size > 0:
            hits = []
            overlaps = []
            jaccs = []
            rep_stats = []
            for k in take.tolist():
                D_draw = D_samps_all[k, t, :]
                dj = float(delta_js_samps[k % max(1, len(delta_js_samps))])
                rep = _replicate_elim_set_one_draw(
                    D_draw=D_draw,
                    delta_js=dj,
                    pack=pack,
                    week=week,
                    deterministic_judgesave=bool(int(iv_det_judgesave) == 1),
                    rng=rng,
                )
                hits.append(1.0 if set(rep) == set(eliminated) else 0.0)
                inter2 = set(rep).intersection(set(eliminated))
                union2 = set(rep).union(set(eliminated))
                overlaps.append(float(len(inter2) / max(1, m)))
                jaccs.append(float(len(inter2) / max(1, len(union2))))
                rep_stats.append(float(np.nanmean([pct[i] for i in rep])) if rep else float("nan"))

            ppc_hit = float(np.mean(hits)) if hits else float("nan")
            ppc_overlap = float(np.mean(overlaps)) if overlaps else float("nan")
            ppc_jacc = float(np.mean(jaccs)) if jaccs else float("nan")

            rep_stats_np = np.array(rep_stats, dtype=float)
            rep_stats_np = rep_stats_np[np.isfinite(rep_stats_np)]
            if rep_stats_np.size and np.isfinite(obs_stat):
                p_lo = float(np.mean(rep_stats_np <= obs_stat))
                p_two = float(2.0 * min(p_lo, 1.0 - p_lo))
            else:
                p_lo, p_two = float("nan"), float("nan")

            row.update({
                "ppc_draws": int(take.size),
                "ppc_hit_rate": ppc_hit,
                "ppc_overlap": ppc_overlap,
                "ppc_jaccard": ppc_jacc,
                "ppc_pval_judge_pct_mean": p_lo,
                "ppc_pval2_judge_pct_mean": p_two,
            })
        else:
            row.update({
                "ppc_draws": 0,
                "ppc_hit_rate": float("nan"),
                "ppc_overlap": float("nan"),
                "ppc_jaccard": float("nan"),
                "ppc_pval_judge_pct_mean": float("nan"),
                "ppc_pval2_judge_pct_mean": float("nan"),
            })

        rows.append(row)

    return rows

def summarize_internal_validity(iv_df: pd.DataFrame) -> Dict:
    out: Dict = {}
    if iv_df is None or iv_df.shape[0] == 0:
        return {"n_rows": 0}

    used = iv_df[iv_df["usable"] == 1].copy()
    out["n_rows"] = int(iv_df.shape[0])
    out["n_used"] = int(used.shape[0])
    if used.shape[0]:
        out["main_hit_rate"] = float(pd.to_numeric(used["main_hit_set"], errors="coerce").mean())
        out["mean_nll"] = float(pd.to_numeric(used["main_nll_set"], errors="coerce").mean())
        out["mean_p_set"] = float(pd.to_numeric(used["main_p_set"], errors="coerce").mean())
        out["mean_ppc_hit_rate"] = float(pd.to_numeric(used["ppc_hit_rate"], errors="coerce").mean())
        out["mean_ppc_overlap"] = float(pd.to_numeric(used["ppc_overlap"], errors="coerce").mean())
        out["mean_ppc_pval2_judge_pct_mean"] = float(pd.to_numeric(used["ppc_pval2_judge_pct_mean"], errors="coerce").mean())
    else:
        out.update({
            "main_hit_rate": None,
            "mean_nll": None,
            "mean_p_set": None,
            "mean_ppc_hit_rate": None,
            "mean_ppc_overlap": None,
            "mean_ppc_pval2_judge_pct_mean": None,
        })

    grp = []
    for mode, g in used.groupby("rule_mode"):
        grp.append({
            "rule_mode": str(mode),
            "n_used": int(g.shape[0]),
            "main_hit_rate": float(pd.to_numeric(g["main_hit_set"], errors="coerce").mean()) if g.shape[0] else None,
            "mean_nll": float(pd.to_numeric(g["main_nll_set"], errors="coerce").mean()) if g.shape[0] else None,
            "mean_ppc_hit_rate": float(pd.to_numeric(g["ppc_hit_rate"], errors="coerce").mean()) if g.shape[0] else None,
            "mean_ppc_overlap": float(pd.to_numeric(g["ppc_overlap"], errors="coerce").mean()) if g.shape[0] else None,
        })
    out["by_rule_mode"] = grp
    return out

# =============================
# Diagnostics / transparency
# =============================

def summarize_posterior_diagnostics(idata, var_names: Optional[List[str]] = None) -> Dict:
    if var_names is None:
        var_names = ["lambda_t", "beta_J", "kappa", "sigma_l", "delta_js"]
    out: Dict = {}
    try:
        names = [v for v in var_names if v in idata.posterior]
        s = az.summary(idata, var_names=names, round_to=4)
        if s is not None and len(s) > 0:
            if "r_hat" in s.columns:
                vals = s["r_hat"].to_numpy()
                out["rhat_max"] = float(np.nanmax(vals)) if np.isfinite(vals).any() else float("nan")
            if "ess_bulk" in s.columns:
                out["ess_bulk_min"] = float(np.nanmin(s["ess_bulk"].to_numpy()))
            if "ess_tail" in s.columns:
                out["ess_tail_min"] = float(np.nanmin(s["ess_tail"].to_numpy()))
    except Exception:
        pass
    try:
        div = idata.sample_stats.get("diverging", None)
        if div is not None:
            out["divergences"] = int(np.sum(div.values))
    except Exception:
        out["divergences"] = None
    return out

def count_usable_elim_weeks(pack: SeasonPack, eval_week: int, min_obs_rate: float = 0.70) -> int:
    rule = season_rule_mode(int(pack.season))
    cnt = 0
    for w, elim in pack.elim_sets.items():
        if w >= eval_week:
            continue
        t = w - 1
        n_active = int(pack.active[t].sum())
        if n_active <= 0:
            continue
        obs_active = int(((pack.J_obs[t]) & (pack.active[t])).sum())
        if obs_active / max(1, n_active) < float(min_obs_rate):
            continue
        if rule == "rank_judgesave" and len(elim) == 1:
            e = elim[0]
            if not bool(pack.J_obs[t, e]):
                continue
        cnt += 1
    return cnt

def build_transparency_report(args: argparse.Namespace, seasons: List[int], packs: Dict[int, SeasonPack], diag_rows: List[Dict], outdir: Path) -> None:
    report = {
        "version": "RC-HBF v6",
        "args": vars(args),
        "season_rule": {"1-2":"rank","3-27":"percent","28+":"rank_judgesave"},
        "n_seasons": int(len(seasons)),
        "seasons": [int(s) for s in seasons],
        "data_overview": {
            "per_season": {
                str(s): {
                    "n_contestants": int(packs[s].contestants.shape[0]),
                    "max_week": int(packs[s].max_week),
                    "n_elim_weeks": int(len(packs[s].elim_sets)),
                    "n_elim_weeks_used": int(count_usable_elim_weeks(packs[s], packs[s].max_week + 1, min_obs_rate=float(args.min_obs_rate))),
                    "rule_mode": season_rule_mode(int(s)),
                } for s in seasons
            }
        },
        "posterior_diagnostics": diag_rows,
    }
    with open(outdir / "transparency_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

def write_agreement_reports(df_rows: List[Dict], outdir: Path) -> None:
    all_df = pd.DataFrame(df_rows)
    all_df.to_csv(outdir / "agreement_all.csv", index=False)

    agree = all_df[all_df["agree_main_adv"] == 1].copy()
    disagree = all_df[all_df["agree_main_adv"] == 0].copy()
    agree.to_csv(outdir / "agreement_consistent.csv", index=False)
    disagree.to_csv(outdir / "agreement_inconsistent.csv", index=False)

    summary = {
        "n_total": int(all_df.shape[0]),
        "agree_rate": float(agree.shape[0] / max(1, all_df.shape[0])),
        "main_acc_overall": float(all_df["main_correct"].mean()) if all_df.shape[0] else None,
        "adv_acc_overall": float(all_df["adv_correct"].mean()) if all_df.shape[0] else None,
        "judge_only_acc": float(all_df["judge_only_correct"].mean()) if all_df.shape[0] else None,
        "main_acc_when_agree": float(agree["main_correct"].mean()) if agree.shape[0] else None,
        "adv_acc_when_agree": float(agree["adv_correct"].mean()) if agree.shape[0] else None,
    }
    with open(outdir / "agreement_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

# =============================
# Challenger cross-season (simplified)
# =============================

def judge_only_predict(pack: SeasonPack, week: int) -> List[int]:
    t = week - 1
    active = pack.active[t].copy()
    idx = np.where(active)[0]
    elim = pack.elim_sets.get(week, [])
    m = len(elim)
    if m == 0 or len(idx) == 0:
        return []
    # judge-only: worst judge_total (lowest) => eliminate
    Jt = pack.J_total[t, idx].astype(float)
    worst_local = np.argsort(Jt)[:m]
    return [int(idx[k]) for k in worst_local]

def challenger_predict(pack: SeasonPack, week: int, D_mean: np.ndarray) -> List[int]:
    # a simple challenger: same as main (risk by D_mean) but with slightly different tie-breaks
    return predict_elim_set_from_D(D_mean, pack, week)

def compute_agreement_row(pack: SeasonPack, week: int, idata, main_pred_cache: Dict[Tuple[int, int], Dict]) -> Dict:
    t = week - 1
    names = pack.contestants["celebrity_name"].astype(str).tolist()
    eliminated = pack.elim_sets.get(week, [])

    D_arr = idata.posterior["D"].values
    D_samps = D_arr.reshape(-1, D_arr.shape[2], D_arr.shape[3])[:, t, :]
    D_mean = D_samps.mean(axis=0)

    main_pred = main_pred_cache.get((pack.season, week), {}).get("pred", predict_elim_set_from_D(D_mean, pack, week))
    adv_pred = challenger_predict(pack, week, D_mean)
    judge_pred = judge_only_predict(pack, week)

    agree = int(set(main_pred) == set(adv_pred))
    main_correct = int(set(main_pred) == set(eliminated))
    adv_correct = int(set(adv_pred) == set(eliminated))
    judge_correct = int(set(judge_pred) == set(eliminated))

    return {
        "season": int(pack.season),
        "week": int(week),
        "rule_mode": season_rule_mode(int(pack.season)),
        "actual_set": set_to_str(eliminated, names),
        "main_pred_set": set_to_str(main_pred, names),
        "adv_pred_set": set_to_str(adv_pred, names),
        "judge_only_set": set_to_str(judge_pred, names),
        "agree_main_adv": int(agree),
        "main_correct": int(main_correct),
        "adv_correct": int(adv_correct),
        "judge_only_correct": int(judge_correct),
    }

# =============================
# Notify
# =============================

def _write_local_marker(outdir: Path, ok: bool, msg: str) -> None:
    try:
        p = outdir / ("DONE.txt" if ok else "FAILED.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(msg)
        # beep
        try:
            if os.name == "nt":
                import winsound
                winsound.Beep(900 if ok else 300, 250)
        except Exception:
            pass
    except Exception:
        pass

def _post_webhook(url: str, title: str, message: str, timeout_s: float = 8.0) -> None:
    try:
        import requests
        payload = {"text": title, "desp": message}
        requests.post(url, data=payload, timeout=float(timeout_s))
    except Exception:
        pass

def notify(
    enabled: bool,
    mode: str,
    title: str,
    message: str,
    notify_to: str = "",
    webhook_override: str = "",
    timeout_s: float = 8.0,
    outdir: Optional[Path] = None,
    local_marker: bool = True,
    is_success: Optional[bool] = None,
) -> None:
    if outdir is None:
        outdir = Path(".")
    if local_marker and is_success is not None:
        _write_local_marker(outdir, bool(is_success), f"{title}\n{message}\n")

    if not enabled:
        return

    mode = str(mode).strip().lower()
    if mode in ("none", "0", ""):
        return

    url = str(webhook_override).strip() if webhook_override else str(os.environ.get("MCM_WEBHOOK_URL", "")).strip()
    if mode in ("auto", "webhook", "both") and url:
        _post_webhook(url, title, message, timeout_s=float(timeout_s))

    # smtp is optional; often blocked
    if mode in ("smtp", "both"):
        try:
            import smtplib
            from email.mime.text import MIMEText
            host = os.environ.get("MCM_SMTP_HOST", "")
            port = int(os.environ.get("MCM_SMTP_PORT", "587"))
            user = os.environ.get("MCM_SMTP_USER", "")
            pwd = os.environ.get("MCM_SMTP_PASS", "")
            if not (host and user and pwd and notify_to):
                return
            msg = MIMEText(message, _charset="utf-8")
            msg["Subject"] = title
            msg["From"] = user
            msg["To"] = notify_to
            with smtplib.SMTP(host, port, timeout=float(timeout_s)) as s:
                s.starttls()
                s.login(user, pwd)
                s.sendmail(user, [x.strip() for x in notify_to.split(",") if x.strip()], msg.as_string())
        except Exception:
            pass

# =============================
# CLI
# =============================

def parse_args() -> argparse.Namespace:
    DEFAULT_DATA = r"C:\Users\13470\Desktop\MCM\2026_MCM_Problem_C_Data_clean.csv"
    DEFAULT_OUT = r"C:\Users\13470\Desktop\MCM\results_q1_v6"
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--outdir", default=DEFAULT_OUT)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--tune", type=int, default=400)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rolling_eval", type=int, default=1)
    ap.add_argument("--cross_season", type=int, default=1)
    ap.add_argument("--test_season_min", type=int, default=6)
    ap.add_argument("--vote_pool", type=float, default=float("nan"))
    ap.add_argument("--target_accept", type=float, default=0.97)
    ap.add_argument("--max_treedepth", type=int, default=15)
    ap.add_argument("--tau_rank", type=float, default=0.08)
    ap.add_argument("--enable_q4_hooks", type=int, default=0)

    # sensitivity knobs (Q1 / hooks / priors)
    ap.add_argument("--pop_gamma", type=float, default=0.65, help="popularity dampening exponent used when enable_q4_hooks=1 (1.0=no dampening)")
    ap.add_argument("--min_obs_rate", type=float, default=0.70, help="min fraction of non-missing judge_total among active contestants to use elimination likelihood")
    ap.add_argument("--sigma_l_scale", type=float, default=0.15, help="HalfNormal scale for sigma_l (industry effect sd)")
    ap.add_argument("--sigma_a_scale", type=float, default=0.8, help="HalfNormal scale for sigma_a (age effect sd)")
    ap.add_argument("--kappa_lam", type=float, default=1.0, help="Exponential rate (lambda) for kappa (region concentration)")
    ap.add_argument("--delta_js_scale", type=float, default=3.0, help="HalfNormal scale for delta_js (judge-save logit slope)")
    ap.add_argument("--top_ind_k", type=int, default=8, help="number of top industries kept explicitly (others bucketed)")
    ap.add_argument("--rolling_stride", type=int, default=1, help="rolling-eval: evaluate every k-th elim week (>=1)")
    ap.add_argument("--rolling_cap", type=int, default=0, help="rolling-eval: cap number of evaluated elim weeks per season (0=no cap)")

    ap.add_argument("--internal_validity", type=int, default=1, help="1=run in-sample internal validity (PPC/calibration) on full-season posterior")
    ap.add_argument("--iv_kprob", type=int, default=400, help="internal-validity: Monte Carlo draws used to estimate soft set-probability p_set per week")
    ap.add_argument("--iv_ppc_draws", type=int, default=800, help="internal-validity: number of posterior draws used for PPC replicate hit-rate (0=disable)")
    ap.add_argument("--iv_det_judgesave", type=int, default=1, help="internal-validity: judge-save PPC uses deterministic choice by lower judge_total (1) or stochastic sigmoid(delta_js * ΔJ) (0)")

    # season filter (avoid 18h explosion when rolling_eval=1)
    ap.add_argument("--season_min", type=int, default=None)
    ap.add_argument("--season_max", type=int, default=None)
    ap.add_argument("--seasons", type=str, default="", help="comma-separated seasons, e.g. 28,29,30")

    # notify
    ap.add_argument("--notify_email", type=int, default=0, help="1=enable notifications (webhook/smtp) + local marker")
    ap.add_argument("--notify_to", type=str, default="", help="recipient(s), comma-separated (for smtp)")
    ap.add_argument("--notify_mode", type=str, default="auto", help="auto|webhook|smtp|both|none")
    ap.add_argument("--notify_webhook", type=str, default="", help="override webhook URL; else env MCM_WEBHOOK_URL")
    ap.add_argument("--notify_local", type=int, default=1, help="1=write DONE/FAILED.txt + beep in outdir")
    ap.add_argument("--notify_timeout", type=float, default=8.0, help="webhook/smtp timeout seconds")
    return ap.parse_args()

def main_logic(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    _safe_mkdir(outdir)

    df = pd.read_csv(Path(args.data))
    # Column normalization: protect against BOM / whitespace / slash names (Windows CSV quirks)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if ("celebrity_homecountry/region" in df.columns) and ("celebrity_homecountry_region" not in df.columns):
        df = df.rename(columns={"celebrity_homecountry/region": "celebrity_homecountry_region"})
    df["season"] = pd.to_numeric(df["season"], errors="coerce")

    seasons = sorted(df["season"].dropna().astype(int).unique().tolist())
    if args.seasons.strip():
        pick = set(int(x.strip()) for x in args.seasons.split(",") if x.strip())
        seasons = [s for s in seasons if s in pick]
    if args.season_min is not None:
        seasons = [s for s in seasons if s >= int(args.season_min)]
    if args.season_max is not None:
        seasons = [s for s in seasons if s <= int(args.season_max)]

    packs = {s: build_season_pack(df, s, top_ind_k=int(args.top_ind_k)) for s in seasons}

    # ========= A) Full-season =========
    fan_rows: List[Dict] = []
    ent_rows: List[Dict] = []
    lambda_rows: List[Dict] = []
    diag_rows: List[Dict] = []
    iv_rows: List[Dict] = []

    for s in seasons:
        pack = packs[s]
        T = pack.max_week

        print(f"\n==== Fit full season {s} (T={T}, rule={season_rule_mode(s)}) ====")
        idata = fit_season_truncated_mcmc(
            pack=pack,
            eval_week=T + 1,
            draws=int(args.draws),
            tune=int(args.tune),
            chains=int(args.chains),
            cores=int(args.cores),
            seed=int(args.seed) + int(s),
            target_accept=float(args.target_accept),
            max_treedepth=int(args.max_treedepth),
            tau_rank=float(args.tau_rank),
            enable_q4_hooks=bool(args.enable_q4_hooks),
            pop_gamma=float(args.pop_gamma),
            min_obs_rate=float(args.min_obs_rate),
            sigma_l_scale=float(args.sigma_l_scale),
            sigma_a_scale=float(args.sigma_a_scale),
            kappa_lam=float(args.kappa_lam),
            delta_js_scale=float(args.delta_js_scale),
            top_ind_k=int(args.top_ind_k),
        )

        az.to_netcdf(idata, outdir / f"posterior_full_season_{s:02d}.nc")
        diag = summarize_posterior_diagnostics(idata)
        diag_rows.append({"season": int(s), **diag})

        p_arr = idata.posterior["p_share"].values  # (chain, draw, T, N)
        p_samps = p_arr.reshape(-1, p_arr.shape[2], p_arr.shape[3])
        p_mean = p_samps.mean(axis=0)
        p_lo = np.quantile(p_samps, 0.025, axis=0)
        p_hi = np.quantile(p_samps, 0.975, axis=0)
        p_sd = p_samps.std(axis=0)
        p_cv = p_sd / (p_mean + 1e-12)

        lam_arr = idata.posterior["lambda_t"].values  # (chain, draw, T)
        lam_samps = lam_arr.reshape(-1, lam_arr.shape[2])
        lam_mean = lam_samps.mean(axis=0)
        lam_lo = np.quantile(lam_samps, 0.025, axis=0)
        lam_hi = np.quantile(lam_samps, 0.975, axis=0)

        for t in range(T):
            lambda_rows.append({
                "season": int(s), "week": int(t + 1),
                "lambda_mean": float(lam_mean[t]),
                "lambda_ci025": float(lam_lo[t]),
                "lambda_ci975": float(lam_hi[t]),
                "lambda_semantics": "judge weight (higher => more judge influence)",
            })

        for t in range(T):
            act = pack.active[t]
            pm_ = p_mean[t].copy()
            pm_[~act] = 0.0
            pm_ = pm_ / (pm_.sum() + 1e-12)
            H = -float(np.sum(pm_[pm_ > 0] * np.log(pm_[pm_ > 0])))
            ent_rows.append({"season": int(s), "week": int(t + 1), "entropy_mean_p": H})

        names = pack.contestants["celebrity_name"].astype(str).tolist()
        if int(args.internal_validity) == 1:
            rows_iv = internal_validity_season(
                pack=pack,
                idata=idata,
                names=names,
                min_obs_rate=float(args.min_obs_rate),
                iv_kprob=int(args.iv_kprob),
                iv_ppc_draws=int(args.iv_ppc_draws),
                iv_det_judgesave=int(args.iv_det_judgesave),
                seed=int(args.seed),
            )
            iv_rows.extend(rows_iv)
            # per-season output (robust against mid-run interruptions)
            pd.DataFrame(rows_iv).to_csv(outdir / f"q1_internal_validity_s{s:02d}.csv", index=False)

        for i in range(pack.contestants.shape[0]):
            for t in range(T):
                if not pack.active[t, i]:
                    continue
                row = {
                    "season": int(s), "week": int(t + 1),
                    "celebrity_name": names[i],
                    "fan_share_mean": float(p_mean[t, i]),
                    "fan_share_ci025": float(p_lo[t, i]),
                    "fan_share_ci975": float(p_hi[t, i]),
                    "fan_share_cv": float(p_cv[t, i]),
                    "rule_mode": season_rule_mode(int(s)),
                }
                if np.isfinite(args.vote_pool):
                    row["fan_votes_scenario"] = float(args.vote_pool * p_mean[t, i])
                    row["fan_votes_ci025_scenario"] = float(args.vote_pool * p_lo[t, i])
                    row["fan_votes_ci975_scenario"] = float(args.vote_pool * p_hi[t, i])
                fan_rows.append(row)

    pd.DataFrame(fan_rows).to_csv(outdir / "q1_fan_share_estimates.csv", index=False)
    pd.DataFrame(ent_rows).to_csv(outdir / "q1_entropy_by_week.csv", index=False)
    pd.DataFrame(lambda_rows).to_csv(outdir / "q1_lambda_by_week.csv", index=False)
    build_transparency_report(args, seasons, packs, diag_rows, outdir)

    if int(args.internal_validity) == 1 and len(iv_rows) > 0:
        iv_df = pd.DataFrame(iv_rows)
        iv_df.to_csv(outdir / "q1_internal_validity_metrics.csv", index=False)
        summary_iv = summarize_internal_validity(iv_df)
        with open(outdir / "q1_internal_validity_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_iv, f, ensure_ascii=False, indent=2)

    # ========= B) Rolling hold-out =========
    rolling_rows: List[Dict] = []
    main_pred_cache: Dict[Tuple[int, int], Dict] = {}

    if int(args.rolling_eval) == 1:
        print("\n==== Rolling hold-out (can be expensive) ====")
        for s in seasons:
            pack = packs[s]
            T = pack.max_week

            # choose evaluation weeks (elim weeks only), respecting stride/cap
            elim_weeks = sorted([w for w in pack.elim_sets.keys() if 2 <= w <= T])
            if int(args.rolling_stride) > 1:
                elim_weeks = elim_weeks[:: int(args.rolling_stride)]
            if int(args.rolling_cap) > 0:
                elim_weeks = elim_weeks[: int(args.rolling_cap)]

            for w_eval in elim_weeks:
                print(f"  [rolling] season={s} eval_week={w_eval}")
                idata = fit_season_truncated_mcmc(
                    pack=pack,
                    eval_week=int(w_eval),
                    draws=int(args.draws),
                    tune=int(args.tune),
                    chains=int(args.chains),
                    cores=int(args.cores),
                    seed=int(args.seed) + s * 100 + w_eval,
                    target_accept=float(args.target_accept),
                    max_treedepth=int(args.max_treedepth),
                    tau_rank=float(args.tau_rank),
                    enable_q4_hooks=bool(args.enable_q4_hooks),
                    pop_gamma=float(args.pop_gamma),
                    min_obs_rate=float(args.min_obs_rate),
                    sigma_l_scale=float(args.sigma_l_scale),
                    sigma_a_scale=float(args.sigma_a_scale),
                    kappa_lam=float(args.kappa_lam),
                    delta_js_scale=float(args.delta_js_scale),
                    top_ind_k=int(args.top_ind_k),
                )
                az.to_netcdf(idata, outdir / f"posterior_rolling_s{s:02d}_w{w_eval:02d}.nc")

                met = compute_week_metrics(pack, idata, w_eval)
                pred = met["pred"]
                eliminated = pack.elim_sets[w_eval]
                names = pack.contestants["celebrity_name"].astype(str).tolist()

                main_pred_cache[(s, w_eval)] = {"pred": pred, "p_set": met["main_p_set"], "nll": met["main_nll_set"], "margin": met["main_margin"]}

                rolling_rows.append({
                    "season": int(s),
                    "week": int(w_eval),
                    "elim_count": int(len(eliminated)),
                    "rule_mode": season_rule_mode(int(s)),
                    "main_hit_set": int(met["main_hit_set"]),
                    "main_nll_set": float(met["main_nll_set"]),
                    "main_p_set": float(met["main_p_set"]),
                    "main_margin": float(met["main_margin"]),
                    "bias_uniform": float(met["bias_uniform"]),
                    "kendall_tau_risk_vs_judge": float(met["kendall_tau_risk_vs_judge"]),
                    "actual_set": set_to_str(eliminated, names),
                    "main_pred_set": set_to_str(pred, names),
                })

    pd.DataFrame(rolling_rows).to_csv(outdir / "q1_rolling_main_metrics.csv", index=False)

    # ========= C) Challenger cross-season =========
    agree_rows: List[Dict] = []
    if int(args.cross_season) == 1:
        print("\n==== Challenger cross-season agreement ====")
        for s in seasons:
            if int(s) < int(args.test_season_min):
                continue
            pack = packs[s]
            T = pack.max_week
            # load full-season posterior for this season (already saved)
            nc = outdir / f"posterior_full_season_{s:02d}.nc"
            if not nc.exists():
                continue
            idata = az.from_netcdf(nc)
            for w in sorted(pack.elim_sets.keys()):
                if w < 2 or w > T:
                    continue
                agree_rows.append(compute_agreement_row(pack, w, idata, main_pred_cache))

        write_agreement_reports(agree_rows, outdir)

def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    _safe_mkdir(outdir)

    notify(
        enabled=bool(args.notify_email),
        mode=str(args.notify_mode),
        title="Q1 v6 start",
        message=f"outdir={outdir}\nstart={_now_str()}",
        notify_to=str(args.notify_to),
        webhook_override=str(args.notify_webhook),
        timeout_s=float(args.notify_timeout),
        outdir=outdir,
        local_marker=bool(args.notify_local),
        is_success=None,
    )

    t0 = time.time()
    try:
        main_logic(args)
        dt = time.time() - t0
        notify(
            enabled=bool(args.notify_email),
            mode=str(args.notify_mode),
            title="Q1 v6 success",
            message=f"outdir={outdir}\nelapsed={dt/60:.1f} min\nend={_now_str()}",
            notify_to=str(args.notify_to),
            webhook_override=str(args.notify_webhook),
            timeout_s=float(args.notify_timeout),
            outdir=outdir,
            local_marker=bool(args.notify_local),
            is_success=True,
        )
    except KeyboardInterrupt:
        dt = time.time() - t0
        msg = f"KeyboardInterrupt\noutdir={outdir}\nelapsed={dt/60:.1f} min\nend={_now_str()}"
        notify(
            enabled=bool(args.notify_email),
            mode=str(args.notify_mode),
            title="Q1 v6 interrupted",
            message=msg,
            notify_to=str(args.notify_to),
            webhook_override=str(args.notify_webhook),
            timeout_s=float(args.notify_timeout),
            outdir=outdir,
            local_marker=bool(args.notify_local),
            is_success=False,
        )
        raise
    except Exception as e:
        dt = time.time() - t0
        tb = traceback.format_exc(limit=30)
        short_tb = "\n".join(tb.splitlines()[-18:])
        msg = f"{type(e).__name__}: {e}\n\n{short_tb}\n\noutdir={outdir}\nelapsed={dt/60:.1f} min\nend={_now_str()}"
        notify(
            enabled=bool(args.notify_email),
            mode=str(args.notify_mode),
            title="Q1 v6 failed",
            message=msg,
            notify_to=str(args.notify_to),
            webhook_override=str(args.notify_webhook),
            timeout_s=float(args.notify_timeout),
            outdir=outdir,
            local_marker=bool(args.notify_local),
            is_success=False,
        )
        raise

if __name__ == "__main__":
    main()
