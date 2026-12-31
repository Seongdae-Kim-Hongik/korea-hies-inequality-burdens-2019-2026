#!/usr/bin/env python3
"""Household Income and Expenditure Survey (2019Q1-2026Q2): figures."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PDIR = Path(os.environ.get("HIES_OUT", "."))
RDIR = PDIR / "results"
FDIR = PDIR / "figures"
FDIR.mkdir(parents=True, exist_ok=True)

res = json.loads((RDIR / "w2_p6_02_master_results.json").read_text(encoding="utf-8"))
df_q = pd.DataFrame(res["quarterly_series"])
df_yr = pd.DataFrame(res["annual_trajectory"])
df_rif = pd.DataFrame(res["rif_table"])
df_dr = pd.DataFrame(res["dr_aipw"])
df_ob = pd.DataFrame(res["oaxaca_blinder"])
df_q5 = pd.DataFrame(res["quintile_profile"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.4,
    "axes.titleweight": "bold", "axes.labelsize": 9.4, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linestyle": "--", "figure.facecolor": "white", "axes.facecolor": "white",
})
NAVY, TEAL, CRIMSON, AMBER, SLATE, PURPLE = "#1B365D", "#007A87", "#B22222", "#D97706", "#475569", "#6D28D9"

# =========================================================================
# FIGURE 1: 30-Quarter Macroeconomic Trajectory (2019Q1-2026Q2, N=198,231)
# Panel A: Market vs Disposable vs Consumption Gini (Annualized + Quarterly)
# Panel B: Fiscal Redistribution (Reynolds-Smolensky %) & Real Interest Shock
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
yrs = df_yr["year"].to_numpy()

ax1.axvspan(2019.75, 2021.5, color="#DBEAFE", alpha=0.45, zorder=0)
ax1.axvspan(2021.5, 2024.5, color="#FEF3C7", alpha=0.45, zorder=0)
ax1.plot(yrs, df_yr["gini_mkt"], color=CRIMSON, lw=2.4, marker="o", ms=5.0, label="Market-income Gini (pre-tax/transfer)")
ax1.plot(yrs, df_yr["gini_disp"], color=NAVY, lw=2.4, marker="s", ms=4.8, label="Disposable-income Gini (post-tax/transfer)")
ax1.plot(yrs, df_yr["gini_cons"], color=TEAL, lw=2.3, marker="D", ms=4.5, label="Consumption-expenditure Gini")
ax1.fill_between(yrs, df_yr["gini_disp"], df_yr["gini_mkt"], color=CRIMSON, alpha=0.10, label="Reynolds–Smolensky fiscal redistribution")

ax1.text(2020.6, 0.415, "COVID Transfers\n(2020–21)", ha="center", va="top", fontsize=7.9, color="#1D4ED8", fontweight="bold")
ax1.text(2023.0, 0.415, "Inflation & Rate Hike\n(2022–24)", ha="center", va="top", fontsize=7.9, color="#B45309", fontweight="bold")
ax1.annotate(f"{df_yr['gini_mkt'].iloc[-1]:.3f}", xy=(2026, df_yr["gini_mkt"].iloc[-1]), xytext=(2026.18, df_yr["gini_mkt"].iloc[-1]), fontsize=8.3, fontweight="bold", color=CRIMSON, va="center")
ax1.annotate(f"{df_yr['gini_disp'].iloc[-1]:.3f}", xy=(2026, df_yr["gini_disp"].iloc[-1]), xytext=(2026.18, df_yr["gini_disp"].iloc[-1]), fontsize=8.3, fontweight="bold", color=NAVY, va="center")
ax1.annotate(f"{df_yr['gini_cons'].iloc[-1]:.3f}", xy=(2026, df_yr["gini_cons"].iloc[-1]), xytext=(2026.18, df_yr["gini_cons"].iloc[-1]), fontsize=8.3, fontweight="bold", color=TEAL, va="center")

ax1.set_title("A. Market Income, Disposable Income, and Consumption Gini", pad=10, loc="left")
ax1.set_xlabel("Year (2026 = H1 / Q1–Q2)")
ax1.set_ylabel("OECD-Equivalized Gini Coefficient")
ax1.set_xlim(2018.7, 2027.0)
ax1.set_ylim(0.24, 0.425)
ax1.set_xticks(yrs)
ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=7.8)

# Panel B: Fiscal Redistribution (%) & Real Monthly Debt-Interest Payments
ax2.axvspan(2019.75, 2021.5, color="#DBEAFE", alpha=0.45, zorder=0)
ax2.axvspan(2021.5, 2024.5, color="#FEF3C7", alpha=0.45, zorder=0)
l1, = ax2.plot(yrs, df_yr["rs_pct"], color=NAVY, lw=2.4, marker="o", ms=5.0, label="Fiscal Gini reduction, % (left)")
ax2.set_ylabel("Reynolds–Smolensky Reduction (% of Market Gini)", color=NAVY)
ax2.set_ylim(8.0, 21.5)
ax2.set_xlim(2018.7, 2026.5)
ax2.set_xticks(yrs)
ax2.set_xlabel("Year (2026 = H1 / Q1–Q2)")
ax2.set_title("B. Fiscal Redistribution and Debt-Interest Payments", pad=10, loc="left")

ax2b = ax2.twinx()
ax2b.spines["top"].set_visible(False)
ax2b.spines["right"].set_color(CRIMSON)
ax2b.grid(False)
l2, = ax2b.plot(yrs, df_yr["eq_intr_mean"], color=CRIMSON, lw=2.3, ls="--", marker="s", ms=4.8, label="Real debt interest, 10,000 KRW/mo (right)")
ax2b.set_ylabel("Real Monthly Debt Interest (2024 10,000 KRW)", color=CRIMSON)
ax2b.tick_params(axis="y", colors=CRIMSON)
ax2b.set_ylim(4.5, 11.2)

ax2.annotate("11.9%", xy=(2019, 11.85), xytext=(2019.05, 10.1), fontsize=8.1, fontweight="bold", color=NAVY)
ax2.annotate("18.2%", xy=(2026, 18.16), xytext=(2025.65, 19.35), fontsize=8.2, fontweight="bold", color=NAVY)
ax2b.annotate("+51.5%\n(9.09)", xy=(2026, 9.09), xytext=(2025.15, 7.25), arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0), fontsize=8.1, fontweight="bold", color=CRIMSON, ha="center")

lines = [l1, l2]
ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=8.0)

fig.suptitle("Income vs. Consumption Inequality, Fiscal Redistribution, and Debt-Interest Payments (2019Q1–2026Q2)",
             fontsize=11.3, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FDIR / "Fig1_Income_Consumption_Gini_Redistribution_2019_2026.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 2: Unconditional RIF-Quantile Consumption Profile + Wagstaff Decompositions
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
q_ord = ["Q10", "Q25", "Q50", "Q75", "Q90"]
xp = np.arange(len(q_ord))
rif_items = [
    ("ba_plus", "University-educated head (BA+)", NAVY, "o"),
    ("dual_earner", "Dual-earner household", TEAL, "s"),
    ("wolse", "Monthly-rent tenant (wolse)", AMBER, "^"),
    ("solo", "Single-person household", PURPLE, "D"),
    ("elderly", "Elderly household (65+)", CRIMSON, "v"),
]
ax1.axhline(0, color="#334155", lw=0.9, ls="--")
for v, lbl, col, mk in rif_items:
    sub = df_rif[(df_rif["var"] == v) & (df_rif["quantile"].isin(q_ord))].set_index("quantile").loc[q_ord]
    ax1.errorbar(xp, sub["beta"], yerr=1.96 * sub["se"], color=col, lw=2.1, marker=mk, ms=5.4, capsize=3.5, label=lbl)

ax1.set_xticks(xp)
ax1.set_xticklabels(["Q10\n(89.4)", "Q25\n(123.9)", "Q50\n(171.8)", "Q75\n(235.2)", "Q90\n(316.2)"])
ax1.set_xlabel("Unconditional Equivalized Consumption Quantile (2024 10,000 KRW)")
ax1.set_ylabel("RIF coefficient (2024 10,000 KRW / month)")
ax1.set_ylim(-82, 92)
ax1.set_title("A. Unconditional RIF-Quantile Coefficients for Real Consumption", pad=10, loc="left")
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=7.9)

# Panel B: Wagstaff Decomposition across Catastrophic Health, Severe Housing, and Engel Share
w_hlth = {r["var"]: r["pct_share"] for r in res["wagstaff"]["cat_health_10"]["components"]}
w_hous = {r["var"]: r["pct_share"] for r in res["wagstaff"]["sev_housing_25"]["components"]}
w_eng  = {r["var"]: r["pct_share"] for r in res["wagstaff"]["engel_pct"]["components"]}

cats = [
    ("Equivalized\nincome rank", "disp_rank"),
    ("Elderly\nhousehold (65+)", "elderly"),
    ("Head\nemployment", "head_emp"),
    ("University\nhead (BA+)", "ba_plus"),
    ("Single-person\nhousehold", "solo"),
    ("Monthly-rent\ntenant (wolse)", "wolse"),
]
yi = np.arange(len(cats))
bh = 0.26
vh = [w_hlth[k] for _, k in cats]
vr = [w_hous[k] for _, k in cats]
ve = [w_eng[k]  for _, k in cats]

b1 = ax2.barh(yi - bh, vh, height=bh, color=CRIMSON, label="Health spending (EI = -0.117)")
b2 = ax2.barh(yi,      vr, height=bh, color=NAVY,    label="Severe housing burden (EI = -0.334)")
b3 = ax2.barh(yi + bh, ve, height=bh, color=TEAL,    label="Engel food share (CI = -0.116)")
ax2.axvline(0, color="#334155", lw=0.9)

for bars, col in [(b1, CRIMSON), (b2, NAVY), (b3, TEAL)]:
    for bar in bars:
        val = bar.get_width()
        ha = "left" if val >= 0 else "right"
        off = 1.2 if val >= 0 else -1.2
        ax2.text(val + off, bar.get_y() + bar.get_height()/2, f"{val:+.1f}%", va="center", ha=ha, fontsize=7.4, fontweight="bold", color=col)

ax2.set_yticks(yi)
ax2.set_yticklabels([c[0] for c in cats], fontsize=8.6)
ax2.invert_yaxis()
ax2.set_xlim(-28, 102)
ax2.set_xlabel("Share of Pro-Poor Concentration (%)")
ax2.set_title("B. Wagstaff Decomposition of Necessity Burdens", pad=10, loc="left")
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)

fig.suptitle("RIF-Quantile Coefficients and Wagstaff Decomposition of Necessity Burdens",
             fontsize=11.3, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FDIR / "Fig2_RIF_Consumption_and_Wagstaff_Burdens.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 3: 5-Fold DR-AIPW Contrasts (Consumption + Binary Risks) & Oaxaca-Blinder
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

# Panel A: DR-AIPW Binary Burden/Poverty Contrasts (in percentage points)
bin_dr = df_dr[df_dr["outcome"].isin(["cat_health_10", "sev_housing_25", "rel_pov"])].copy()
lbl_map = {
    "Elderly (65+) vs Working-age -> Catastrophic health OOP (>=10%)": "Elderly (65+)\n→ Catastrophic health",
    "Monthly-rent (wolse) vs Homeowner -> Severe housing burden (>=25%)": "Monthly-rent (wolse)\n→ Severe housing burden",
    "Elderly (65+) vs Working-age -> Relative income poverty": "Elderly (65+)\n→ Relative poverty",
    "Single-person vs Multi-person -> Severe housing burden (>=25%)": "Single-person HH\n→ Severe housing burden",
    "Single-person vs Multi-person -> Relative income poverty": "Single-person HH\n→ Relative poverty",
    "Female-headed vs Male-headed -> Relative income poverty": "Female-headed HH\n→ Relative poverty",
}
bin_dr["lbl"] = bin_dr["contrast"].map(lbl_map)
bin_dr = bin_dr.sort_values("ate", ascending=True).reset_index(drop=True)
yp = np.arange(len(bin_dr))
ax1.axvline(0, color="#334155", lw=0.9, ls="--")
for i, r in bin_dr.iterrows():
    ate, lo, hi = r["ate"]*100, r["ci_lo"]*100, r["ci_hi"]*100
    col = CRIMSON if ate >= 15 else (NAVY if ate >= 6 else TEAL)
    ax1.errorbar(ate, i, xerr=[[ate-lo], [hi-ate]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, ms=6.5)
    ax1.text(hi + 0.6, i, f"+{ate:.1f} pp (RV={r['rv_q1_pct']:.1f}%)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)
ax1.set_yticks(yp)
ax1.set_yticklabels(bin_dr["lbl"], fontsize=8.6)
ax1.set_xlim(-1.5, 36.5)
ax1.set_xlabel("5-Fold DR-AIPW Adjusted Difference (Percentage Points)")
ax1.set_title("A. Adjusted Differences in Burdens and Poverty", pad=10, loc="left")

# Panel B: Oaxaca-Blinder Two-Fold (% Share of Raw Gap: Explained vs Unexplained)
ob_lbls = [
    "Elderly vs. Working-Age\nCatastrophic Health\n(Gap = +28.5 pp)",
    "Monthly-Rent vs. Owner\nSevere Housing Burden\n(Gap = +23.2 pp)",
    "Elderly vs. Working-Age\nEq. Consumption\n(Gap = -81.7)",
    "Single vs. Multi-Person\nEq. Consumption\n(Gap = -39.5)",
]
ob_sel = [df_ob.iloc[1], df_ob.iloc[3], df_ob.iloc[0], df_ob.iloc[2]]
yo = np.arange(len(ob_sel))
exp_p = [r["explained_pct"] for r in ob_sel]
unx_p = [r["unexplained_pct"] for r in ob_sel]

ax2.barh(yo, exp_p, height=0.52, color=TEAL, label="Explained by observed characteristics (%)")
ax2.barh(yo, unx_p, left=exp_p, height=0.52, color=CRIMSON, label="Unexplained (%)")
for i, (ep, up) in enumerate(zip(exp_p, unx_p)):
    if ep >= 14:
        ax2.text(ep/2, i, f"{ep:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(ep + up/2, i, f"{up:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
ax2.set_yticks(yo)
ax2.set_yticklabels(ob_lbls, fontsize=8.4)
ax2.set_ylim(4.15, -0.55)
ax2.set_xlim(0, 104)
ax2.set_xlabel("Share of Raw Group Disparity (%)")
ax2.set_title("B. Oaxaca–Blinder Two-Fold Decompositions", pad=10, loc="left")
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.0)

fig.suptitle("Cross-Fitted DR-AIPW Contrasts and Oaxaca–Blinder Decompositions",
             fontsize=11.3, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FDIR / "Fig3_DR_AIPW_and_Oaxaca_Blinder_Hardship.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 4: Income Quintile Gradient — Consumption Smoothing vs Triple Necessity Squeeze
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
xq = np.arange(len(df_q5))
w = 0.26

ax1.bar(xq - w, df_q5["eq_disp"], width=w, color=NAVY, label="Eq. disposable income")
ax1.bar(xq,     df_q5["eq_cons"], width=w, color=TEAL, label="Eq. real consumption")
ax1.bar(xq + w, df_q5["eq_pubtr"], width=w, color=AMBER, label="Eq. public transfers")
for i, r in df_q5.iterrows():
    ax1.text(i - w, r["eq_disp"] + 7, f"{r['eq_disp']:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    ax1.text(i,     r["eq_cons"] + 7, f"{r['eq_cons']:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
ax1.set_xticks(xq)
ax1.set_xticklabels(df_q5["quintile"], fontsize=8.8)
ax1.set_ylim(0, 610)
ax1.set_ylabel("Constant 2024 10,000 KRW / month (OECD-Equivalized)")
ax1.set_title("A. Income, Consumption, and Public Transfers by Quintile", pad=10, loc="left")
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=8.1)

ax2.plot(xq, df_q5["sev_housing_25_pct"], color=CRIMSON, lw=2.4, marker="o", ms=6.2, label="Severe housing burden (≥25% disp. inc.)")
ax2.plot(xq, df_q5["cat_health_10_pct"],  color=NAVY,    lw=2.4, marker="s", ms=6.0, label="Health spending (≥10% cons.)")
ax2.plot(xq, df_q5["engel_pct"],          color=TEAL,    lw=2.3, marker="D", ms=5.8, label="Engel food budget share (% of cons.)")

for i, r in df_q5.iterrows():
    # Red (severe housing): above at Q1, Q3, Q4, Q5; cleanly below at Q2
    dy_r = -3.7 if i == 1 else 2.2
    ax2.text(i, r["sev_housing_25_pct"] + dy_r, f"{r['sev_housing_25_pct']:.1f}%", ha="center", fontsize=7.9, fontweight="bold", color=CRIMSON)
    ax2.text(i, r["cat_health_10_pct"] + 2.0, f"{r['cat_health_10_pct']:.1f}%", ha="center", fontsize=7.9, fontweight="bold", color=NAVY)
    # Teal (Engel food): above at Q2 (cleanly between 21.3 and 27.8), below elsewhere
    dy_t = 1.9 if i == 1 else -3.5
    ax2.text(i, r["engel_pct"] + dy_t, f"{r['engel_pct']:.1f}%", ha="center", fontsize=7.9, fontweight="bold", color=TEAL)

ax2.set_xticks(xq)
ax2.set_xticklabels(df_q5["quintile"], fontsize=8.8)
ax2.set_ylim(-2, 58)
ax2.set_ylabel("Prevalence / Budget Share (%)")
ax2.set_title("B. Necessity Burdens Across Income Quintiles", pad=10, loc="left")
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=8.0)

fig.suptitle("Income, Consumption, and Necessity Burdens by Income Quintile (2019Q1–2026Q2)",
             fontsize=11.3, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FDIR / "Fig4_Quintile_Smoothing_and_Triple_Squeeze.png", dpi=300)
plt.close(fig)
print("ALL 4 W2-P6-2 FIGURES GENERATED SUCCESSFULLY!")
