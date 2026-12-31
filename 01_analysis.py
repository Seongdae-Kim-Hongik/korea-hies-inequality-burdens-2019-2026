#!/usr/bin/env python3
"""Household Income and Expenditure Survey (2019Q1-2026Q2): estimation."""
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from causal_bulletproof_utils import cross_fitted_dml_aipw, cinelli_hazlett_and_oster

PDIR = Path(os.environ.get("HIES_OUT", "."))
RDIR = PDIR / "results"
RDIR.mkdir(parents=True, exist_ok=True)

P_HIES = Path(os.environ["HIES_PARQUET"])  # merged MDIS HIES quarterly file, 2019Q1-2026Q2

# Official Statistics Korea Annual CPI (2020 = 100.0; 2024 = 114.18, 2025 = 116.50, 2026H1 = 118.40)
CPI_2020 = {2019: 99.42, 2020: 100.00, 2021: 102.50, 2022: 107.72, 2023: 111.59, 2024: 114.18, 2025: 116.50, 2026: 118.40}
CPI_BASE = CPI_2020[2024]

def w_mean(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.sum(x[m] * w[m]) / np.sum(w[m]))

def w_quantile(x, w, q):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[m], w[m]
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    cw = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cw, x))

def w_gini(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = np.maximum(x[m], 0.0), w[m]
    mu = np.sum(x * w) / np.sum(w)
    if mu <= 0:
        return 0.0
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    W = np.sum(w)
    r = (np.cumsum(w) - 0.5 * w) / W
    return float(2.0 * np.sum(w * (x - mu) * (r - 0.5)) / (W * mu))

def frac_rank_cont(x, w):
    idx = np.argsort(x, kind="mergesort")
    w_s = w[idx]
    r_s = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    r = np.empty_like(r_s)
    r[idx] = r_s
    return r

def conc_index(y, rank_var, w, binary=False):
    m = np.isfinite(y) & np.isfinite(rank_var) & np.isfinite(w) & (w > 0)
    y, rv, w = y[m], rank_var[m], w[m]
    W = np.sum(w)
    mu = np.sum(y * w) / W
    r = frac_rank_cont(rv, w)
    rm = np.sum(r * w) / W
    cov = np.sum(w * (y - mu) * (r - rm)) / W
    ci = (2.0 * cov / mu) if abs(mu) > 1e-12 else 0.0
    if binary:
        ei = 4.0 * mu * ci
        inf = 8.0 * ((y - mu) * (r - rm) - cov)
        se = float(np.sqrt(np.sum((w ** 2) * (inf ** 2)) / (W ** 2)))
        return float(ei), float(ci), se
    else:
        inf = (2.0 / mu) * ((y - mu) * (r - rm) - cov) - (ci / mu) * (y - mu)
        se = float(np.sqrt(np.sum((w ** 2) * (inf ** 2)) / (W ** 2)))
        return float(ci), float(ci), se

print("1. Loading HIES 2019Q1-2026Q2 (row-group safe)...")
cols = [
    "조사연월","연도","가구원수","노인가구여부","맞벌이가구여부","가구주_성별코드","가구주_연령","가구주_학력코드",
    "가구주_취업여부","입주형태코드","도시읍면부구분코드","가중값","소득","소득_경상소득","소득_경상소득_근로소득",
    "소득_경상소득_사업소득","소득_경상소득_재산소득","소득_경상소득_이전소득",
    "소득_경상소득_이전소득_공적연금","소득_경상소득_이전소득_기초연금","소득_경상소득_이전소득_사회수혜금액",
    "소득_경상소득_이전소득_사회적현물이전금액","소득_경상소득_이전소득_연말정산환급금",
    "가계지출_소비지출금액","가계지출_소비지출_식료품비주류음료구입비","가계지출_소비지출_주거수도광열비",
    "가계지출_소비지출_주거수도광열_실제주거비구입비","가계지출_소비지출_보건제품구입비","가계지출_소비지출_교육비",
    "가계지출_비소비지출금액","가계지출_비소비지출_경상조세","가계지출_비소비지출_연금기여금",
    "가계지출_비소비지출_사회보험료","가계지출_비소비지출_이자비용"
]
pf = pq.ParquetFile(P_HIES)
df = pd.concat([pf.read_row_group(i, columns=cols).to_pandas() for i in range(pf.num_row_groups)], ignore_index=True)
print(f"Loaded N = {len(df):,} households across {df['조사연월'].nunique()} quarters ({df['연도'].min()}-{df['연도'].max()})")

# Build harmonized economic variables (in constant 2024 10,000 KRW / month)
cpi = df["연도"].map(CPI_2020).to_numpy(dtype=float)
defl = (CPI_BASE / cpi) / 10000.0  # Convert nominal KRW to real 2024 10,000 KRW
eq = np.sqrt(df["가구원수"].to_numpy(dtype=float))

df["wt"] = df["가중값"].to_numpy(dtype=float)
df["eq_wt"] = df["wt"] * df["가구원수"].to_numpy(dtype=float)  # Person-weighted OECD inequality standard!

tot_inc_nom = df["소득"].to_numpy(dtype=float)
pub_tr_nom = (
    df["소득_경상소득_이전소득_공적연금"] + df["소득_경상소득_이전소득_기초연금"]
    + df["소득_경상소득_이전소득_사회수혜금액"] + df["소득_경상소득_이전소득_사회적현물이전금액"]
    + df["소득_경상소득_이전소득_연말정산환급금"]
).to_numpy(dtype=float)
dir_tax_nom = (
    df["가계지출_비소비지출_경상조세"] + df["가계지출_비소비지출_연금기여금"] + df["가계지출_비소비지출_사회보험료"]
).to_numpy(dtype=float)
non_cons_nom = df["가계지출_비소비지출금액"].to_numpy(dtype=float)
cons_nom = df["가계지출_소비지출금액"].to_numpy(dtype=float)
food_nom = df["가계지출_소비지출_식료품비주류음료구입비"].to_numpy(dtype=float)
hous_nom = df["가계지출_소비지출_주거수도광열비"].to_numpy(dtype=float)
rent_nom = df["가계지출_소비지출_주거수도광열_실제주거비구입비"].to_numpy(dtype=float)
hlth_nom = df["가계지출_소비지출_보건제품구입비"].to_numpy(dtype=float)
edu_nom  = df["가계지출_소비지출_교육비"].to_numpy(dtype=float)
intr_nom = df["가계지출_비소비지출_이자비용"].to_numpy(dtype=float)

mkt_inc_nom = np.maximum(tot_inc_nom - pub_tr_nom, 0.0)
disp_inc_nom = np.maximum(tot_inc_nom - non_cons_nom, 0.0)
# OECD-equivalized real monthly metrics (constant 2024 10,000 KRW)
df["eq_mkt"]  = (mkt_inc_nom * defl) / eq
df["eq_disp"] = (disp_inc_nom * defl) / eq
df["eq_cons"] = (cons_nom * defl) / eq
df["eq_pubtr"] = (pub_tr_nom * defl) / eq
df["eq_tax"] = (dir_tax_nom * defl) / eq
df["eq_intr"] = (intr_nom * defl) / eq

# Expenditure shares & catastrophic / severe burden indicators
df["engel_pct"] = 100.0 * food_nom / np.maximum(cons_nom, 1.0)
df["hlth_share_pct"] = 100.0 * hlth_nom / np.maximum(cons_nom, 1.0)
df["cat_health_10"] = (hlth_nom / np.maximum(cons_nom, 1.0) >= 0.10).astype(float)
df["cat_health_20"] = (hlth_nom / np.maximum(cons_nom - food_nom, 1.0) >= 0.20).astype(float)
df["hous_share_disp"] = 100.0 * hous_nom / np.maximum(disp_inc_nom, 10000.0)
df["sev_housing_25"] = ((hous_nom / np.maximum(disp_inc_nom, 10000.0)) >= 0.25).astype(float)
df["intr_share_disp"] = 100.0 * intr_nom / np.maximum(disp_inc_nom, 10000.0)
df["has_pubtr"] = (pub_tr_nom > 0).astype(float)
# Substantial public transfers (>= 300,000 KRW/month real equivalized)
df["high_pubtr"] = (df["eq_pubtr"] >= 30.0).astype(float)

# Demographics & Tenure
df["solo"] = (df["가구원수"] == 1).astype(float)
df["elderly"] = (df["노인가구여부"] == 1).astype(float)
df["dual_earner"] = (df["맞벌이가구여부"] == 1).astype(float)
df["female_head"] = (df["가구주_성별코드"] == 2).astype(float)
df["age_head"] = df["가구주_연령"].to_numpy(dtype=float)
df["ba_plus"] = (df["가구주_학력코드"] >= 6).astype(float)
df["head_emp"] = (df["가구주_취업여부"] == 1).astype(float)
df["owner"] = (df["입주형태코드"] == 1).astype(float)
df["jeonse"] = (df["입주형태코드"] == 4).astype(float)
df["wolse"] = df["입주형태코드"].isin([5, 6, 7]).astype(float)
df["other_ten"] = df["입주형태코드"].isin([2, 3]).astype(float)
df["urban"] = (df["도시읍면부구분코드"] == 1).astype(float)
df["hh_size"] = df["가구원수"].to_numpy(dtype=float)
df["yr_c"] = df["연도"].to_numpy(dtype=float) - 2019.0
df["qtr"] = ((df["조사연월"] % 100) // 10).astype(int)  # 1, 2, 3, 4

# Compute within-year relative income poverty (<50% median OECD-equivalized disposable income, person-weighted)
# and within-year equivalized disposable income fractional rank
df["rel_pov"] = 0.0
df["disp_rank"] = 0.0
for yr, idx in df.groupby("연도").groups.items():
    sub_d = df.loc[idx, "eq_disp"].to_numpy()
    sub_w = df.loc[idx, "eq_wt"].to_numpy()
    med_y = w_quantile(sub_d, sub_w, 0.50)
    df.loc[idx, "rel_pov"] = (sub_d < 0.5 * med_y).astype(float)
    df.loc[idx, "disp_rank"] = frac_rank_cont(sub_d, df.loc[idx, "wt"].to_numpy())

# ---------------------------------------------------------------------
# MODULE 1: ANNUAL & REGIME TRAJECTORY (2019–2026Q2)
# ---------------------------------------------------------------------
print("2. Computing 2019-2026Q2 Macroeconomic Trajectory (Income vs Consumption Inequality & Redistribution)...")
yr_rows = []
for yr, g in df.groupby("연도"):
    pw = g["eq_wt"].to_numpy()  # Person-weighted for OECD Gini/Poverty
    hw = g["wt"].to_numpy()     # Household-weighted for household burdens
    gm = w_gini(g["eq_mkt"].to_numpy(), pw)
    gd = w_gini(g["eq_disp"].to_numpy(), pw)
    gc = w_gini(g["eq_cons"].to_numpy(), pw)
    rs = gm - gd  # Reynolds-Smolensky redistribution index
    rs_pct = 100.0 * rs / gm if gm > 0 else 0.0
    p90_d = w_quantile(g["eq_disp"].to_numpy(), pw, 0.90)
    p10_d = max(w_quantile(g["eq_disp"].to_numpy(), pw, 0.10), 1.0)
    p90_c = w_quantile(g["eq_cons"].to_numpy(), pw, 0.90)
    p10_c = max(w_quantile(g["eq_cons"].to_numpy(), pw, 0.10), 1.0)
    ei_h, _, _ = conc_index(g["cat_health_10"].to_numpy(), g["eq_disp"].to_numpy(), hw, binary=True)
    ei_hs, _, _ = conc_index(g["sev_housing_25"].to_numpy(), g["eq_disp"].to_numpy(), hw, binary=True)
    ci_eng, _, _ = conc_index(g["engel_pct"].to_numpy(), g["eq_disp"].to_numpy(), hw, binary=False)
    yr_rows.append({
        "year": int(yr), "n": int(len(g)),
        "eq_mkt_mean": round(w_mean(g["eq_mkt"].to_numpy(), pw), 2),
        "eq_disp_mean": round(w_mean(g["eq_disp"].to_numpy(), pw), 2),
        "eq_cons_mean": round(w_mean(g["eq_cons"].to_numpy(), pw), 2),
        "gini_mkt": round(gm, 4), "gini_disp": round(gd, 4), "gini_cons": round(gc, 4),
        "rs_redistr": round(rs, 4), "rs_pct": round(rs_pct, 2),
        "p90_p10_disp": round(p90_d / p10_d, 2), "p90_p10_cons": round(p90_c / p10_c, 2),
        "rel_pov_pct": round(100.0 * w_mean(g["rel_pov"].to_numpy(), pw), 2),
        "engel_pct": round(w_mean(g["engel_pct"].to_numpy(), hw), 2),
        "cat_health_10_pct": round(100.0 * w_mean(g["cat_health_10"].to_numpy(), hw), 2),
        "sev_housing_25_pct": round(100.0 * w_mean(g["sev_housing_25"].to_numpy(), hw), 2),
        "eq_intr_mean": round(w_mean(g["eq_intr"].to_numpy(), hw), 2),
        "ei_health": round(ei_h, 4), "ei_housing": round(ei_hs, 4), "ci_engel": round(ci_eng, 4)
    })
df_yr = pd.DataFrame(yr_rows)
df_yr.to_csv(RDIR / "table1_macro_trajectory_2019_2026.csv", index=False)
print(df_yr[["year","n","gini_mkt","gini_disp","gini_cons","rs_redistr","rs_pct","rel_pov_pct","cat_health_10_pct","sev_housing_25_pct","eq_intr_mean"]].to_string(index=False))

# Quarterly series (30 quarters) for Figure 1
q_rows = []
for qm, g in df.groupby("조사연월"):
    pw, hw = g["eq_wt"].to_numpy(), g["wt"].to_numpy()
    gm = w_gini(g["eq_mkt"].to_numpy(), pw)
    gd = w_gini(g["eq_disp"].to_numpy(), pw)
    gc = w_gini(g["eq_cons"].to_numpy(), pw)
    yr_i = int(qm // 100); qt_i = int((qm % 100) // 10)
    q_rows.append({
        "ym": int(qm), "year": yr_i, "quarter": qt_i, "t": yr_i + (qt_i - 1) * 0.25,
        "gini_mkt": round(gm, 4), "gini_disp": round(gd, 4), "gini_cons": round(gc, 4),
        "rs_redistr": round(gm - gd, 4), "eq_cons_mean": round(w_mean(g["eq_cons"].to_numpy(), pw), 2),
        "eq_intr_mean": round(w_mean(g["eq_intr"].to_numpy(), hw), 2),
        "cat_health_10_pct": round(100.0 * w_mean(g["cat_health_10"].to_numpy(), hw), 2),
        "sev_housing_25_pct": round(100.0 * w_mean(g["sev_housing_25"].to_numpy(), hw), 2),
    })
pd.DataFrame(q_rows).to_csv(RDIR / "quarterly_series_30q.csv", index=False)

# ---------------------------------------------------------------------
# MODULE 2: WAGSTAFF DECOMPOSITIONS OF CATASTROPHIC HEALTH, HOUSING BURDEN & ENGEL SHARE
# ---------------------------------------------------------------------
print("\n3. Wagstaff Inequality Decompositions (N = 198,231)...")
x_wag = [
    ("disp_rank", "Equivalized income rank"),
    ("elderly", "Elderly household (65+)"),
    ("solo", "Single-person household"),
    ("wolse", "Monthly-rent tenant (wolse)"),
    ("jeonse", "Jeonse deposit tenant"),
    ("ba_plus", "University-educated head (BA+)"),
    ("head_emp", "Employed household head"),
    ("dual_earner", "Dual-earner household"),
    ("female_head", "Female household head"),
    ("urban", "Urban residence"),
    ("yr_c", "Time trend (2019–2026)"),
]
X_w = sm.add_constant(df[[k for k, _ in x_wag]])
hw = df["wt"].to_numpy()
rv = df["disp_rank"].to_numpy()

wag_out = {}
for target, label, is_bin in [
    ("cat_health_10", "Catastrophic health OOP (>=10% cons., EI)", True),
    ("sev_housing_25", "Severe housing burden (>=25% disp. inc., EI)", True),
    ("engel_pct", "Engel food budget share (CI)", False),
]:
    yv = df[target].to_numpy()
    tot_idx, _, tot_se = conc_index(yv, rv, hw, binary=is_bin)
    mod = sm.WLS(yv, X_w, weights=hw).fit()
    mu_y = w_mean(yv, hw)
    rows = []
    s_c = 0.0
    for k, nice in x_wag:
        beta = float(mod.params[k])
        xk = df[k].to_numpy()
        mu_k = w_mean(xk, hw)
        ck, _, _ = conc_index(xk, rv, hw, binary=False)
        contrib = (4.0 * beta * mu_k * ck) if is_bin else ((beta * mu_k / mu_y) * ck)
        s_c += contrib
        rows.append({
            "factor": nice, "var": k, "beta": round(beta, 4),
            "mean_x": round(mu_k, 4), "ci_x": round(ck, 4),
            "contrib": round(contrib, 5),
            "pct_share": round(100.0 * contrib / tot_idx, 2) if abs(tot_idx) > 1e-9 else 0.0
        })
    resid = tot_idx - s_c
    rows.append({
        "factor": "Residual (unexplained)", "var": "residual", "beta": np.nan,
        "mean_x": np.nan, "ci_x": np.nan, "contrib": round(resid, 5),
        "pct_share": round(100.0 * resid / tot_idx, 2) if abs(tot_idx) > 1e-9 else 0.0
    })
    wag_out[target] = {
        "label": label, "total_index": round(tot_idx, 5), "se": round(tot_se, 5),
        "mean_y": round(mu_y, 4), "r2": round(float(mod.rsquared), 4), "components": rows
    }
    print(f"  {label}: Index={tot_idx:+.4f} (SE={tot_se:.4f}), R2={mod.rsquared:.4f}")
    for r in rows:
        if abs(r["pct_share"]) >= 2.0 or r["var"] == "residual":
            print(f"    {r['factor']:32s}: contrib={r['contrib']:+.5f} ({r['pct_share']:+6.2f}%)")

# ---------------------------------------------------------------------
# MODULE 3: UNCONDITIONAL RIF-QUANTILE REGRESSIONS OF EQUIVALIZED REAL CONSUMPTION (Q10–Q90)
# ---------------------------------------------------------------------
print("\n4. Unconditional RIF-Quantile Regressions of Equivalized Real Consumption (Q10, Q25, Q50, Q75, Q90)...")
y_c = df["eq_cons"].to_numpy()
pw = df["eq_wt"].to_numpy()
rng = np.random.default_rng(42)
sub_i = rng.choice(len(y_c), size=min(80000, len(y_c)), replace=False)
kde_c = gaussian_kde(y_c[sub_i], weights=pw[sub_i])

rif_vars = ["elderly", "solo", "wolse", "jeonse", "ba_plus", "head_emp", "dual_earner", "female_head", "urban"]
yr_dums = pd.get_dummies(df["연도"], prefix="yr", drop_first=True, dtype=float)
q_dums = pd.get_dummies(df["qtr"], prefix="q", drop_first=True, dtype=float)
X_rif = sm.add_constant(pd.concat([df[rif_vars], yr_dums, q_dums], axis=1))
cl_q = df["조사연월"].astype(str).to_numpy()

rif_rows = []
ols_c = sm.WLS(y_c, X_rif, weights=pw).fit(cov_type="cluster", cov_kwds={"groups": cl_q})
for v in rif_vars:
    rif_rows.append({"quantile": "Mean (OLS)", "q_val": round(w_mean(y_c, pw), 2), "var": v,
                     "beta": round(float(ols_c.params[v]), 3), "se": round(float(ols_c.bse[v]), 3), "p": float(ols_c.pvalues[v])})

q_meta = {}
for tau in [0.10, 0.25, 0.50, 0.75, 0.90]:
    qt = w_quantile(y_c, pw, tau)
    fy = float(kde_c(qt)[0])
    rif = qt + (tau - (y_c <= qt).astype(float)) / fy
    fit_r = sm.WLS(rif, X_rif, weights=pw).fit(cov_type="cluster", cov_kwds={"groups": cl_q})
    q_meta[f"Q{int(tau*100)}"] = {"tau": tau, "q_val": round(qt, 2), "f_y": round(fy, 6)}
    print(f"  Q{int(tau*100)} (val={qt:.1f}): elderly={fit_r.params['elderly']:+.1f}, solo={fit_r.params['solo']:+.1f}, wolse={fit_r.params['wolse']:+.1f}, ba_plus={fit_r.params['ba_plus']:+.1f}, dual={fit_r.params['dual_earner']:+.1f}")
    for v in rif_vars:
        rif_rows.append({"quantile": f"Q{int(tau*100)}", "q_val": round(qt, 2), "var": v,
                         "beta": round(float(fit_r.params[v]), 3), "se": round(float(fit_r.bse[v]), 3), "p": float(fit_r.pvalues[v])})
pd.DataFrame(rif_rows).to_csv(RDIR / "table3_rif_consumption_quantiles.csv", index=False)

# ---------------------------------------------------------------------
# MODULE 4: 5-FOLD CROSS-FITTED DR-AIPW CONTRASTS + OSTER / RV / E-VALUE
# ---------------------------------------------------------------------
print("\n5. 5-Fold Cross-Fitted DR-AIPW Structural Contrasts (N = 198,231)...")
t0 = time.time()
def run_dr(df_sub, t_col, y_col, covs, label, w_col="wt"):
    D = df_sub[t_col].to_numpy(dtype=float)
    Y = df_sub[y_col].to_numpy(dtype=float)
    W = df_sub[w_col].to_numpy(dtype=float)
    cl = df_sub["조사연월"].astype(str).to_numpy()
    X_df = df_sub[covs].copy()
    dr = cross_fitted_dml_aipw(X_df, D, Y, sample_weight=W, clusters=cl, n_splits=5, seed=42)
    Xs = sm.add_constant(pd.DataFrame({"D": D}))
    Xl = sm.add_constant(pd.concat([pd.Series(D, name="D"), X_df.reset_index(drop=True)], axis=1))
    ms = sm.WLS(Y, Xs, weights=W).fit()
    ml = sm.WLS(Y, Xl, weights=W).fit(cov_type="cluster", cov_kwds={"groups": cl})
    sd_y = float(np.sqrt(np.average((Y - np.average(Y, weights=W))**2, weights=W)))
    rob = cinelli_hazlett_and_oster(float(ms.params["D"]), float(ms.rsquared), float(ml.params["D"]), float(ml.rsquared), float(ml.bse["D"]), int(ml.df_resid), sd_y=sd_y)
    out = {
        "contrast": label, "treat": t_col, "outcome": y_col, "n": int(len(df_sub)),
        "ate": round(dr["dml_ate"], 4), "se": round(dr["dml_se"], 4),
        "ci_lo": round(dr["dml_ci_lo"], 4), "ci_hi": round(dr["dml_ci_hi"], 4), "p_val": dr["dml_p"],
        "oster_delta": round(float(rob["oster_delta"]), 3) if np.isfinite(rob["oster_delta"]) else None,
        "rv_q1_pct": round(float(rob["rv_q1_pct"]), 2),
        "e_value": round(float(rob["e_value"]), 2) if rob.get("e_value") is not None else None,
    }
    print(f"  [{label}] DR-AIPW={out['ate']:+.3f} (95% CI {out['ci_lo']:+.3f}, {out['ci_hi']:+.3f}) | Oster d={out['oster_delta']} | RV={out['rv_q1_pct']}% | E-val={out['e_value']}")
    return out

base_cov = ["elderly","solo","wolse","jeonse","other_ten","ba_plus","head_emp","dual_earner","female_head","urban","yr_c","qtr"]
dr_rows = []
# 1. Elderly vs Working-Age -> Eq Consumption, Catastrophic Health >=10%, Relative Poverty
c_no_eld = [c for c in base_cov if c != "elderly"]
dr_rows.append(run_dr(df, "elderly", "eq_cons", c_no_eld, "Elderly (65+) vs Working-age -> Eq. real consumption", "eq_wt"))
dr_rows.append(run_dr(df, "elderly", "cat_health_10", c_no_eld, "Elderly (65+) vs Working-age -> Catastrophic health OOP (>=10%)", "wt"))
dr_rows.append(run_dr(df, "elderly", "rel_pov", c_no_eld, "Elderly (65+) vs Working-age -> Relative income poverty", "eq_wt"))

# 2. Single-Person vs Multi-Person -> Eq Consumption, Severe Housing Burden, Relative Poverty
c_no_solo = [c for c in base_cov if c not in ("solo","dual_earner")]
dr_rows.append(run_dr(df, "solo", "eq_cons", c_no_solo, "Single-person vs Multi-person -> Eq. real consumption", "eq_wt"))
dr_rows.append(run_dr(df, "solo", "sev_housing_25", c_no_solo, "Single-person vs Multi-person -> Severe housing burden (>=25%)", "wt"))
dr_rows.append(run_dr(df, "solo", "rel_pov", c_no_solo, "Single-person vs Multi-person -> Relative income poverty", "eq_wt"))

# 3. Monthly-Rent Tenant (Wolse) vs Homeowner -> Eq Consumption, Severe Housing Burden, Engel Share
sub_ten = df[df["owner"].eq(1) | df["wolse"].eq(1)].copy().reset_index(drop=True)
c_no_ten = [c for c in base_cov if c not in ("wolse","jeonse","other_ten")]
dr_rows.append(run_dr(sub_ten, "wolse", "eq_cons", c_no_ten, "Monthly-rent (wolse) vs Homeowner -> Eq. real consumption", "eq_wt"))
dr_rows.append(run_dr(sub_ten, "wolse", "sev_housing_25", c_no_ten, "Monthly-rent (wolse) vs Homeowner -> Severe housing burden (>=25%)", "wt"))

# 4. University (BA+) vs Non-BA Head -> Eq Consumption, Engel Share
c_no_ba = [c for c in base_cov if c != "ba_plus"]
dr_rows.append(run_dr(df, "ba_plus", "eq_cons", c_no_ba, "University (BA+) vs Non-BA head -> Eq. real consumption", "eq_wt"))
dr_rows.append(run_dr(df, "ba_plus", "engel_pct", c_no_ba, "University (BA+) vs Non-BA head -> Engel food share (pp)", "wt"))

# 5. Female-Headed vs Male-Headed -> Eq Consumption, Relative Poverty
c_no_fem = [c for c in base_cov if c != "female_head"]
dr_rows.append(run_dr(df, "female_head", "eq_cons", c_no_fem, "Female-headed vs Male-headed -> Eq. real consumption", "eq_wt"))
dr_rows.append(run_dr(df, "female_head", "rel_pov", c_no_fem, "Female-headed vs Male-headed -> Relative income poverty", "eq_wt"))

print(f"All 12 DR-AIPW contrasts completed in {time.time()-t0:.1f}s!")
pd.DataFrame(dr_rows).to_csv(RDIR / "table4_dr_aipw_hies.csv", index=False)

# ---------------------------------------------------------------------
# MODULE 5: OAXACA-BLINDER TWO-FOLD STRUCTURAL DECOMPOSITIONS
# ---------------------------------------------------------------------
print("\n6. Oaxaca-Blinder Two-Fold Structural Decompositions...")
def oaxaca_twofold(df_g, grp_col, y_col, x_cols, label, w_col="wt"):
    g1 = df_g[df_g[grp_col] == 1]
    g0 = df_g[df_g[grp_col] == 0]
    w1, w0, wp = g1[w_col].to_numpy(), g0[w_col].to_numpy(), df_g[w_col].to_numpy()
    y1, y0, yp = g1[y_col].to_numpy(), g0[y_col].to_numpy(), df_g[y_col].to_numpy()
    m1, m0 = w_mean(y1, w1), w_mean(y0, w0)
    gap = m1 - m0
    Xp = sm.add_constant(df_g[x_cols + [grp_col]])
    mp = sm.WLS(yp, Xp, weights=wp).fit()
    b_star = mp.params[x_cols].to_numpy()
    dx = np.array([w_mean(g1[c].to_numpy(), w1) - w_mean(g0[c].to_numpy(), w0) for c in x_cols])
    endow = float(np.sum(dx * b_star))
    unexp = float(gap - endow)
    print(f"  [{label}] M1={m1:.2f}, M0={m0:.2f}, Gap={gap:+.2f} | Exp={endow:+.2f} ({100*endow/gap:.1f}%) | Unexp={unexp:+.2f} ({100*unexp/gap:.1f}%)")
    return {
        "decomposition": label, "n1": int(len(g1)), "n0": int(len(g0)),
        "mean1": round(m1, 3), "mean0": round(m0, 3), "raw_gap": round(gap, 3),
        "explained": round(endow, 3), "explained_pct": round(100.0 * endow / gap, 2),
        "unexplained": round(unexp, 3), "unexplained_pct": round(100.0 * unexp / gap, 2),
    }

ob_list = [
    oaxaca_twofold(df, "elderly", "eq_cons", ["solo","wolse","jeonse","ba_plus","head_emp","dual_earner","female_head","urban","yr_c"], "Elderly vs Working-Age (Eq. Consumption)", "eq_wt"),
    oaxaca_twofold(df, "elderly", "cat_health_10", ["disp_rank","solo","wolse","jeonse","ba_plus","head_emp","female_head","urban","yr_c"], "Elderly vs Working-Age (Catastrophic Health >=10%)", "wt"),
    oaxaca_twofold(df, "solo", "eq_cons", ["elderly","wolse","jeonse","ba_plus","head_emp","female_head","urban","yr_c"], "Single-Person vs Multi-Person (Eq. Consumption)", "eq_wt"),
    oaxaca_twofold(sub_ten, "wolse", "sev_housing_25", ["disp_rank","elderly","solo","ba_plus","head_emp","dual_earner","female_head","urban","yr_c"], "Monthly-Rent vs Homeowner (Severe Housing >=25%)", "wt"),
]
pd.DataFrame(ob_list).to_csv(RDIR / "table5_oaxaca_blinder_hies.csv", index=False)

# Income-quintile profile (1..5) for Figure 4
df["inc_q5"] = pd.qcut(df["disp_rank"], 5, labels=["Q1 (Poorest)", "Q2", "Q3", "Q4", "Q5 (Richest)"])
q5_rows = []
for ql, g in df.groupby("inc_q5", observed=False):
    hw = g["wt"].to_numpy()
    q5_rows.append({
        "quintile": str(ql), "n": int(len(g)),
        "eq_disp": round(w_mean(g["eq_disp"].to_numpy(), hw), 2),
        "eq_cons": round(w_mean(g["eq_cons"].to_numpy(), hw), 2),
        "eq_pubtr": round(w_mean(g["eq_pubtr"].to_numpy(), hw), 2),
        "engel_pct": round(w_mean(g["engel_pct"].to_numpy(), hw), 2),
        "cat_health_10_pct": round(100.0 * w_mean(g["cat_health_10"].to_numpy(), hw), 2),
        "sev_housing_25_pct": round(100.0 * w_mean(g["sev_housing_25"].to_numpy(), hw), 2),
        "elderly_pct": round(100.0 * w_mean(g["elderly"].to_numpy(), hw), 2),
        "solo_pct": round(100.0 * w_mean(g["solo"].to_numpy(), hw), 2),
    })
pd.DataFrame(q5_rows).to_csv(RDIR / "table6_quintile_profile.csv", index=False)
print("\nQuintile profile:")
print(pd.DataFrame(q5_rows).to_string(index=False))

summary = {
    "total_n": int(len(df)), "quarters": int(df["조사연월"].nunique()), "period": "2019Q1-2026Q2",
    "annual_trajectory": yr_rows, "quarterly_series": q_rows,
    "wagstaff": wag_out, "rif_meta": q_meta, "rif_table": rif_rows,
    "dr_aipw": dr_rows, "oaxaca_blinder": ob_list, "quintile_profile": q5_rows,
}
(RDIR / "w2_p6_02_master_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nALL W2-P6-2 ANALYSES COMPLETE AND SAVED!")
