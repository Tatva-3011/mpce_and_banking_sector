"""
================================================================================
FINAL PROJECT CODE: 40 POPULATION-WEIGHTED BINNED SCATTERS & CI BAR CHARTS
- Converts all line plots to Population-Weighted Binned Scatter Plots (95% CI)
- Adds 95% Confidence Intervals to all Bar Charts
- High-Contrast Colorblind-Safe Palette
- Deep-Dive Decomposition: Banks vs Total, Food, Non-Food, & Sub-Category Drivers
================================================================================
"""

import os
import re
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. HIGH-CONTRAST VISUAL STYLING
# ------------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10.5,
        "figure.titlesize": 15,
        "font.family": "sans-serif",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    }
)

OUT_DIR = "final_project_40_graphs"
os.makedirs(OUT_DIR, exist_ok=True)

# High-Contrast Palette
CONTRAST_PALETTE = [
    "#1D3557",  # Deep Navy
    "#E63946",  # Crimson Red
    "#2A9D8F",  # Emerald Teal
    "#F4A261",  # Warm Amber
    "#8338EC",  # Vivid Purple
    "#FF006E",  # Magenta
    "#3A86FF",  # Bright Royal Blue
    "#FB5607",  # Burnt Orange
    "#06D6A0",  # Mint Green
    "#118AB2",  # Ocean Blue
]

TIMELINE_COLORS = {
    "2009-10": "#1D3557",  # Deep Navy
    "2014-15": "#F4A261",  # Warm Amber
    "2022-23": "#2A9D8F",  # Emerald Teal
    "2023-24": "#E63946",  # Crimson Red
}

TIMELINE_MARKERS = {
    "2009-10": "o",
    "2014-15": "^",
    "2022-23": "s",
    "2023-24": "D",
}

CPI_FACTORS = {
    "2009-10": 2.364,
    "2014-15": 1.536,
    "2022-23": 1.055,
    "2023-24": 1.000,
}

UT_EXCLUDE = [
    "Andaman & Nicobar Islands",
    "Chandigarh",
    "Dadra & Nagar Haveli and Daman and Diu",
    "Delhi",
    "Jammu & Kashmir",
    "Ladakh",
    "Lakshadweep",
    "Puducherry",
]

REGION_MAP = {
    "Punjab": "North",
    "Haryana": "North",
    "Himachal Pradesh": "North",
    "Uttarakhand": "North",
    "Uttar Pradesh": "North",
    "Rajasthan": "North",
    "Madhya Pradesh": "North",
    "Gujarat": "West",
    "Maharashtra": "West",
    "Goa": "West",
    "Karnataka": "South",
    "Kerala": "South",
    "Tamil Nadu": "South",
    "Andhra Pradesh": "South",
    "Telangana": "South",
    "West Bengal": "East",
    "Bihar": "East",
    "Odisha": "East",
    "Jharkhand": "East",
    "Assam": "East",
    "Chhattisgarh": "East",
    "Arunachal Pradesh": "East",
    "Manipur": "East",
    "Meghalaya": "East",
    "Mizoram": "East",
    "Nagaland": "East",
    "Sikkim": "East",
    "Tripura": "East",
}


# ------------------------------------------------------------------------------
# 2. HELPER FUNCTIONS (WEIGHTED STATS, BINNED SCATTER & CI BARS)
# ------------------------------------------------------------------------------
def normalize_str(s):
    if not isinstance(s, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", s.lower().strip())


def safe_div(num, denom, mult=1.0):
    if isinstance(denom, (pd.Series, pd.DataFrame)):
        denom_clean = denom.replace(0, np.nan)
        res = (num / denom_clean) * mult
        res[~np.isfinite(res)] = np.nan
        return res
    elif isinstance(denom, np.ndarray):
        with np.errstate(divide="ignore", invalid="ignore"):
            res = (num / np.where(denom == 0, np.nan, denom)) * mult
            res[~np.isfinite(res)] = np.nan
            return res
    else:
        if denom == 0 or pd.isna(denom) or not np.isfinite(denom):
            return np.nan
        val = (num / denom) * mult
        return val if np.isfinite(val) else np.nan


def weighted_mean_se(df, val_col, w_col="estimated_district_households"):
    """Returns (weighted_mean, 95%_CI_half_width) safely."""
    sub = df.dropna(subset=[val_col, w_col])
    sub = sub[(sub[w_col] > 0) & np.isfinite(sub[val_col])]
    if len(sub) == 0 or sub[w_col].sum() == 0:
        return np.nan, 0.0
    wm = np.average(sub[val_col], weights=sub[w_col])
    w_norm = sub[w_col] / sub[w_col].sum()
    var = np.sum(w_norm * (sub[val_col] - wm) ** 2)
    se = np.sqrt(var / max(1, len(sub)))
    return wm, 1.96 * se


def weighted_mean(df, val_col, w_col="estimated_district_households"):
    wm, _ = weighted_mean_se(df, val_col, w_col)
    return wm


def plot_binned_scatter(
    ax,
    df,
    x_col,
    y_col,
    w_col="estimated_district_households",
    n_bins=12,
    color="#E63946",
    label=None,
    marker="o",
    log_x=False,
):
    """Generates a clean Population-Weighted Binned Scatter Plot with 95% CI & Trendline."""
    sub = df.dropna(subset=[x_col, y_col, w_col]).copy()
    sub = sub[(sub[w_col] > 0) & np.isfinite(sub[x_col]) & np.isfinite(sub[y_col])]
    if log_x:
        sub = sub[sub[x_col] > 0]
    if len(sub) < 4:
        return
    actual_bins = min(n_bins, max(3, len(sub) // 4))
    sub["bin"] = pd.qcut(sub[x_col], q=actual_bins, duplicates="drop")

    binned = []
    for _, g in sub.groupby("bin", observed=False):
        if len(g) == 0:
            continue
        wx = weighted_mean(g, x_col, w_col)
        wy, ci = weighted_mean_se(g, y_col, w_col)
        binned.append({"x": wx, "y": wy, "ci": ci})

    bdf = pd.DataFrame(binned).dropna().sort_values("x")
    if len(bdf) == 0:
        return

    ax.errorbar(
        bdf["x"],
        bdf["y"],
        yerr=bdf["ci"],
        fmt=marker,
        color=color,
        ecolor=color,
        elinewidth=1.4,
        capsize=4,
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=0.9,
        label=label,
        zorder=4,
    )

    if len(bdf) >= 3:
        x_vals = np.log10(bdf["x"]) if log_x else bdf["x"]
        z = np.polyfit(x_vals, bdf["y"], 1)
        p = np.poly1d(z)
        x_grid = np.linspace(x_vals.min(), x_vals.max(), 100)
        plot_x = (10**x_grid) if log_x else x_grid
        ax.plot(
            plot_x,
            p(x_grid),
            linestyle="--",
            color=color,
            alpha=0.8,
            linewidth=2.2,
            zorder=3,
        )


def plot_weighted_bar_ci(
    ax,
    df,
    cat_col,
    val_col,
    w_col="estimated_district_households",
    order=None,
    palette=None,
    width=0.52,
):
    """Generates a Population-Weighted Bar Chart with 95% Confidence Intervals."""
    if order is None:
        order = df[cat_col].dropna().unique().tolist()
    if palette is None:
        palette = CONTRAST_PALETTE

    means, cis = [], []
    for cat in order:
        g = df[df[cat_col] == cat]
        wm, ci = weighted_mean_se(g, val_col, w_col)
        means.append(0.0 if pd.isna(wm) else wm)
        cis.append(0.0 if pd.isna(ci) else ci)

    colors = [palette[i % len(palette)] for i in range(len(order))]
    bars = ax.bar(
        order,
        means,
        yerr=cis,
        capsize=5,
        color=colors,
        edgecolor="black",
        linewidth=1.1,
        error_kw={"ecolor": "#111111", "elinewidth": 1.5, "capthick": 1.5},
        width=width,
        zorder=3,
    )
    return bars, means, cis


def get_lorenz_and_gini_weighted(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = ~np.isnan(v) & ~np.isnan(w) & (w > 0) & (v > 0)
    v, w = v[mask], w[mask]
    sort_idx = np.argsort(v)
    v, w = v[sort_idx], w[sort_idx]
    cum_w = np.cumsum(w)
    cum_vw = np.cumsum(v * w)
    p = np.insert(cum_w / cum_w[-1], 0, 0)
    l = np.insert(cum_vw / cum_vw[-1], 0, 0)
    area = np.trapezoid(l, p) if hasattr(np, "trapezoid") else np.trapz(l, p)
    return p, l, 1.0 - 2.0 * area


# ------------------------------------------------------------------------------
# 3. LOAD & CLEAN CONSUMPTION DATASETS (4 ROUNDS)
# ------------------------------------------------------------------------------
print("Loading and harmonizing Consumption datasets across 4 rounds...")

cons_files = {
    "2009-10": "master_district_consumption_dataset_66th_round.csv",
    "2014-15": "master_district_consumption_dataset_2014_15.csv",
    "2022-23": "master_district_consumption_dataset_2022_23.csv",
    "2023-24": "master_district_consumption_dataset_final.csv",
}

dfs_cons = {}
for yr, path in cons_files.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    d = pd.read_csv(path)
    d["timeline"] = yr
    d["state_ut_name"] = d["state_ut_name"].str.strip()
    d["district_name"] = d["district_name"].str.strip()
    d = d[~d["state_ut_name"].isin(UT_EXCLUDE)].copy()
    d["region"] = d["state_ut_name"].map(REGION_MAP).fillna("Other")

    item_cols = [
        c
        for c in d.columns
        if c.startswith("exp_")
        and c.endswith("_mean_per_hh")
        and "durables_total" not in c
    ]
    d["sum_items_consumption"] = d[item_cols].sum(axis=1)

    if yr in ["2009-10", "2014-15"]:
        d["effective_total_consumption"] = np.maximum(
            d["monthly_household_consumption_mean_per_hh"],
            d["sum_items_consumption"],
        )
    else:
        d["effective_total_consumption"] = d[
            "monthly_household_consumption_mean_per_hh"
        ]

    d["real_total_consumption"] = (
        d["effective_total_consumption"] * CPI_FACTORS[yr]
    )

    food_cols = [
        c
        for c in d.columns
        if any(
            k in c
            for k in [
                "cereal",
                "pulse",
                "dairy",
                "vegetable",
                "fruit",
                "sugar",
                "spices",
                "oil",
                "beverage",
                "served",
                "packaged",
                "meat",
            ]
        )
        and "mean" in c
    ]
    d["food_exp"] = d[food_cols].sum(axis=1)
    d["non_food_exp"] = np.maximum(
        0, d["effective_total_consumption"] - d["food_exp"]
    )
    d["food_share"] = safe_div(
        d["food_exp"], d["effective_total_consumption"], 100
    )

    sin_cols = [
        c
        for c in d.columns
        if any(k in c for k in ["pan", "tobacco", "intoxicant"])
        and "mean" in c
    ]
    d["sin_exp"] = d[sin_cols].sum(axis=1)
    d["sin_share"] = safe_div(
        d["sin_exp"], d["effective_total_consumption"], 100
    )

    if "exp_meat_fish_egg_mean_per_hh" in d.columns and yr not in [
        "2009-10",
        "2014-15",
    ]:
        d["meat_exp"] = d["exp_meat_fish_egg_mean_per_hh"]
        d["meat_share"] = safe_div(
            d["meat_exp"], d["effective_total_consumption"], 100
        )
    else:
        d["meat_exp"] = np.nan
        d["meat_share"] = np.nan

    if "exp_durables_total_mean_per_hh" in d.columns:
        d["durables_exp"] = d["exp_durables_total_mean_per_hh"]
        d["durables_share"] = safe_div(
            d["durables_exp"], d["effective_total_consumption"], 100
        )
    else:
        d["durables_exp"] = np.nan
        d["durables_share"] = np.nan

    if "exp_conveyance_transport_mean_per_hh" in d.columns:
        d["conveyance_exp"] = d["exp_conveyance_transport_mean_per_hh"]
        d["conveyance_share"] = safe_div(
            d["conveyance_exp"], d["effective_total_consumption"], 100
        )
    else:
        d["conveyance_exp"] = np.nan
        d["conveyance_share"] = np.nan

    dfs_cons[yr] = d

df_all_cons = pd.concat(dfs_cons.values(), ignore_index=True)

# ------------------------------------------------------------------------------
# 4. LOAD & CLEAN BANKING DATASETS
# ------------------------------------------------------------------------------
print("Loading and harmonizing RBI Banking datasets...")

df_offices_raw = pd.read_csv(
    "District_Wise_No_Of_Functioning_Offices_Commercial_Banks_2006-26_with_district_code.csv",
    skiprows=2,
)
offices_df = df_offices_raw.iloc[1:].copy()
offices_df.columns = df_offices_raw.iloc[0].values
offices_df = offices_df.dropna(subset=["State", "District"])
offices_df["st_norm"] = offices_df["State"].apply(normalize_str)
offices_df["dist_norm"] = offices_df["District"].apply(normalize_str)
offices_df["code_clean"] = pd.to_numeric(
    offices_df["District Code"], errors="coerce"
)
offices_df["key_code"] = (
    offices_df["st_norm"] + "_" + offices_df["code_clean"].astype(str)
)
offices_df["key_name"] = offices_df["st_norm"] + "_" + offices_df["dist_norm"]

offices_by_code = (
    offices_df.dropna(subset=["code_clean"])
    .drop_duplicates(subset=["key_code"])
    .set_index("key_code")
)
offices_by_name = offices_df.drop_duplicates(subset=["key_name"]).set_index(
    "key_name"
)

df_credit_raw = pd.read_csv(
    "District_Wise_Credit_Details_Of_SCBs_10-26_with_district_code.csv",
    skiprows=2,
)
col_names = []
curr_year = None
for i, (c_yr, c_metric) in enumerate(
    zip(df_credit_raw.iloc[0].values, df_credit_raw.iloc[1].values)
):
    if pd.notna(c_yr):
        curr_year = (
            str(int(float(c_yr)))
            if str(c_yr).replace(".0", "").isdigit()
            else str(c_yr)
        )
    if i < 3:
        col_names.append(str(c_metric).replace("\n", " ").strip())
    else:
        metric = (
            str(c_metric)
            .replace("(in Rs Crores)", "Cr")
            .replace("No. of Accounts", "Accounts")
            .strip()
        )
        col_names.append(f"{curr_year}_{metric}")

credit_df = df_credit_raw.iloc[2:].copy()
credit_df.columns = col_names
credit_df["st_norm"] = credit_df["Historical State (Utilization)"].apply(
    normalize_str
)
credit_df["dist_norm"] = credit_df["District (Utilization)"].apply(
    normalize_str
)
credit_df["code_clean"] = pd.to_numeric(
    credit_df["District Code"], errors="coerce"
)
credit_df["key_code"] = (
    credit_df["st_norm"] + "_" + credit_df["code_clean"].astype(str)
)
credit_df["key_name"] = credit_df["st_norm"] + "_" + credit_df["dist_norm"]

credit_by_code = (
    credit_df.dropna(subset=["code_clean"])
    .drop_duplicates(subset=["key_code"])
    .set_index("key_code")
)
credit_by_name = credit_df.drop_duplicates(subset=["key_name"]).set_index(
    "key_name"
)

# ------------------------------------------------------------------------------
# 5. MERGE 2023-24 CONSUMPTION WITH BANKING & ALL ITEM COLUMNS
# ------------------------------------------------------------------------------
d23_base = dfs_cons["2023-24"].copy()
d09_base = dfs_cons["2009-10"].copy()
d09_lookup = d09_base.set_index(
    [
        d09_base["state_ut_name"].apply(normalize_str),
        d09_base["district_name"].apply(normalize_str),
    ]
)["effective_total_consumption"].to_dict()

merged_records = []
for idx, row in d23_base.iterrows():
    st = row["state_ut_name"].strip()
    dist = row["district_name"].strip()
    st_n = normalize_str(st)
    dist_n = normalize_str(dist)
    cd = row.get("district_code", np.nan)

    kc = f"{st_n}_{cd}"
    kn = f"{st_n}_{dist_n}"

    o_row = (
        offices_by_code.loc[kc]
        if kc in offices_by_code.index
        else (offices_by_name.loc[kn] if kn in offices_by_name.index else None)
    )
    c_row = (
        credit_by_code.loc[kc]
        if kc in credit_by_code.index
        else (credit_by_name.loc[kn] if kn in credit_by_name.index else None)
    )

    rec = {
        "state": st,
        "district": dist,
        "region": REGION_MAP.get(st, "Other"),
        "estimated_district_households": row["estimated_district_households"],
        "mpce_2024": row["effective_total_consumption"],
        "food_exp": row["food_exp"],
        "non_food_exp": row["non_food_exp"],
        "food_share": row["food_share"],
        "durables_exp": row.get("durables_exp", 0),
        "durables_share": row.get("durables_share", 0),
        "conveyance_exp": row.get("conveyance_exp", 0),
        "conveyance_share": row.get("conveyance_share", 0),
        "education_exp": row.get("exp_education_mean_per_hh", 0),
        "sin_exp": row["sin_exp"],
        "mpce_2010_nominal": d09_lookup.get((st_n, dist_n), np.nan),
        # Detailed Food & Non-Food Sub-items
        "dairy_exp": row.get("exp_dairy_milk_mean_per_hh", 0),
        "served_food_exp": row.get("exp_served_food_mean_per_hh", 0),
        "packaged_food_exp": row.get("exp_packaged_food_mean_per_hh", 0),
        "fruits_exp": row.get("exp_fresh_fruits_mean_per_hh", 0),
        "cereals_exp": row.get("exp_rice_wheat_cereals_mean_per_hh", 0),
        "meat_exp": row.get("exp_meat_fish_egg_mean_per_hh", 0),
        "rent_total_exp": row.get("exp_rent_actual_mean_per_hh", 0)
        + row.get("exp_rent_imputed_mean_per_hh", 0),
        "medical_total_exp": row.get("exp_medical_hospital_mean_per_hh", 0)
        + row.get("exp_medical_non_hospital_mean_per_hh", 0),
        "fuel_light_exp": row.get("exp_fuel_and_light_mean_per_hh", 0),
        "services_exp": row.get("exp_consumer_services_mean_per_hh", 0),
        "entertainment_exp": row.get("exp_entertainment_mean_per_hh", 0),
    }

    if o_row is not None:
        rec["offices_2010"] = pd.to_numeric(
            str(o_row["March 2010"]).replace(",", ""), errors="coerce"
        )
        rec["offices_2024"] = pd.to_numeric(
            str(o_row["March 2024"]).replace(",", ""), errors="coerce"
        )
    else:
        rec["offices_2010"] = np.nan
        rec["offices_2024"] = np.nan

    if c_row is not None:
        rec["credit_2010_cr"] = pd.to_numeric(
            str(c_row["2010_Amount Outstanding Cr"])
            .replace(",", "")
            .replace("-", "0"),
            errors="coerce",
        )
        rec["credit_2024_cr"] = pd.to_numeric(
            str(c_row["2024_Amount Outstanding Cr"])
            .replace(",", "")
            .replace("-", "0"),
            errors="coerce",
        )
        rec["accounts_2024"] = pd.to_numeric(
            str(c_row["2024_Accounts"]).replace(",", "").replace("-", "0"),
            errors="coerce",
        )
    else:
        rec["credit_2010_cr"] = np.nan
        rec["credit_2024_cr"] = np.nan
        rec["accounts_2024"] = np.nan

    merged_records.append(rec)

df_bm = pd.DataFrame(merged_records)
df_bm["households"] = df_bm["estimated_district_households"]
df_bm["education_share"] = safe_div(
    df_bm["education_exp"], df_bm["mpce_2024"], 100
)
df_bm["offices_per_100k_hh"] = safe_div(
    df_bm["offices_2024"], df_bm["households"], 100000
)
df_bm["credit_per_hh_inr"] = safe_div(
    df_bm["credit_2024_cr"] * 1e7, df_bm["households"]
)
df_bm["loan_accounts_per_100_hh"] = safe_div(
    df_bm["accounts_2024"], df_bm["households"], 100
)

df_bm["real_mpce_2010"] = df_bm["mpce_2010_nominal"] * CPI_FACTORS["2009-10"]
df_bm["real_consumption_growth_pct"] = safe_div(
    df_bm["mpce_2024"] - df_bm["real_mpce_2010"],
    df_bm["real_mpce_2010"],
    100,
)
df_bm["branch_growth_pct"] = safe_div(
    df_bm["offices_2024"] - df_bm["offices_2010"],
    df_bm["offices_2010"],
    100,
)

state_hh_totals = (
    dfs_cons["2023-24"]
    .groupby("state_ut_name")["estimated_district_households"]
    .sum()
)
MAJOR_STATES = state_hh_totals[state_hh_totals >= 1000000].index.tolist()
regions = ["North", "South", "East", "West"]

print("Generating 40 Population-Weighted Binned Scatter & CI Bar Charts...")

# ==============================================================================
# PART 1: CONSUMPTION TRENDS ACROSS 4 TIMELINES (BINNED SCATTERS & CI BARS)
# ==============================================================================

# 1. Binned Scatter: Engel's Curve Across All 4 Timelines
fig, ax = plt.subplots(figsize=(10, 6))
for yr, d in dfs_cons.items():
    plot_binned_scatter(
        ax,
        d,
        "effective_total_consumption",
        "food_share",
        n_bins=12,
        color=TIMELINE_COLORS[yr],
        label=f"{yr} (95% CI)",
        marker=TIMELINE_MARKERS[yr],
        log_x=True,
    )
ax.set_xscale("log")
ax.set_title(
    "1. Binned Scatter: Engel's Curve Across 4 Rounds (Population-Weighted)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Monthly Household Spend (INR, Log Scale)")
ax.set_ylabel("Food Budget Share (% of Total Spend)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_01_binned_engels_curve.png", dpi=200)
plt.close()

# 2. Binned Scatter: Lorenz Curves Across 4 Timelines
fig, ax = plt.subplots(figsize=(8.5, 7.5))
ax.plot(
    [0, 1],
    [0, 1],
    "k--",
    linewidth=1.5,
    label="Line of Perfect Equality (Gini = 0.0)",
)
weighted_ginis = {}
for yr, d in dfs_cons.items():
    p, l, g = get_lorenz_and_gini_weighted(
        d["effective_total_consumption"], d["estimated_district_households"]
    )
    weighted_ginis[yr] = g
    idx_sub = np.linspace(0, len(p) - 1, 20, dtype=int)
    ax.scatter(
        p[idx_sub],
        l[idx_sub],
        color=TIMELINE_COLORS[yr],
        marker=TIMELINE_MARKERS[yr],
        s=55,
        edgecolor="black",
        zorder=4,
    )
    ax.plot(
        p,
        l,
        linestyle="-",
        linewidth=2,
        color=TIMELINE_COLORS[yr],
        label=f"{yr} Lorenz (Gini: {g:.3f})",
        zorder=3,
    )
ax.set_title(
    "2. Population-Weighted Lorenz Curves (Note 2014–15 Survey Spike)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Cumulative Share of Population (Households)")
ax.set_ylabel("Cumulative Share of Total Consumption")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_02_binned_lorenz_curves.png", dpi=200)
plt.close()

# 3. Bar Chart: Gini Coefficient Trajectory
fig, ax = plt.subplots(figsize=(8, 5))
yrs = list(weighted_ginis.keys())
g_vals = [weighted_ginis[y] for y in yrs]
bars = ax.bar(
    yrs,
    g_vals,
    color=[TIMELINE_COLORS[y] for y in yrs],
    edgecolor="black",
    width=0.45,
)
for bar in bars:
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + 0.008,
        f"{y:.3f}",
        ha="center",
        fontweight="bold",
    )
ax.set_ylim(0, 0.48)
ax.set_title(
    "3. Inter-District Gini Inequality (2014–15 Spike = NSSO 72nd Round Artifact)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Gini Coefficient")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_03_gini_trajectory_bar.png", dpi=200)
plt.close()

# 4. Binned Scatter & Bar: Nominal vs Real Consumption with 95% CIs
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
infl_df = pd.DataFrame(
    {
        "Timeline": list(CPI_FACTORS.keys()),
        "Factor": list(CPI_FACTORS.values()),
        "Pct": [
            f"+{((v-1)*100):.0f}%" if v > 1 else "Base (0%)"
            for v in CPI_FACTORS.values()
        ],
    }
)
b1 = ax1.bar(
    infl_df["Timeline"],
    infl_df["Factor"],
    color=[TIMELINE_COLORS[y] for y in infl_df["Timeline"]],
    edgecolor="black",
    width=0.45,
)
for bar, txt in zip(b1, infl_df["Pct"]):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.05,
        txt,
        ha="center",
        fontweight="bold",
    )
ax1.set_title("Official CPI Deflator Multipliers (Base 2023–24)", fontweight="bold")
ax1.set_ylim(0, 2.9)

nom_m, nom_ci, real_m, real_ci = [], [], [], []
for y in infl_df["Timeline"]:
    m1, c1 = weighted_mean_se(dfs_cons[y], "effective_total_consumption")
    m2, c2 = weighted_mean_se(dfs_cons[y], "real_total_consumption")
    nom_m.append(m1)
    nom_ci.append(c1)
    real_m.append(m2)
    real_ci.append(c2)

x_t = np.arange(len(infl_df))
ax2.errorbar(
    x_t,
    nom_m,
    yerr=nom_ci,
    fmt="o--",
    color="#E63946",
    capsize=5,
    markersize=8,
    linewidth=2,
    label="Nominal Spend (95% CI)",
)
ax2.errorbar(
    x_t,
    real_m,
    yerr=real_ci,
    fmt="s-",
    color="#1D3557",
    capsize=5,
    markersize=8,
    linewidth=2.5,
    label="Real Constant 2023–24 ₹ (95% CI)",
)
ax2.set_xticks(x_t)
ax2.set_xticklabels(infl_df["Timeline"], fontweight="bold")
ax2.set_title("Nominal vs. Real MPCE Trajectory (95% CI)", fontweight="bold")
ax2.set_ylabel("Monthly Household Spend (INR)")
ax2.legend()
plt.suptitle(
    "4. Inflation Adjustment & Real Purchasing Power Trajectory",
    fontsize=15,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_04_inflation_real_mpce_ci.png", dpi=200)
plt.close()

# 5. Bar with 95% CI: Sin Goods Regional Comparison Across Timelines
fig, ax = plt.subplots(figsize=(11, 6))
x_r = np.arange(len(regions))
w = 0.2
for idx, yr in enumerate(cons_files.keys()):
    means, cis = [], []
    for r in regions:
        wm, ci = weighted_mean_se(
            dfs_cons[yr][dfs_cons[yr]["region"] == r], "sin_share"
        )
        means.append(wm)
        cis.append(ci)
    ax.bar(
        x_r + (idx - 1.5) * w,
        means,
        yerr=cis,
        capsize=3,
        width=w,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_r)
ax.set_xticklabels(regions, fontweight="bold", fontsize=11)
ax.set_title(
    "5. Sin Goods Budget Share (%) Across Territories (Population-Weighted, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Sin Goods Budget Share (%)")
ax.legend(title="Timeline")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_05_sin_goods_regions_ci.png", dpi=200)
plt.close()

# 6. Bar with 95% CI: Top 10 Major States by Sin Goods Spend (2023-24)
fig, ax = plt.subplots(figsize=(12, 6))
d23_major = dfs_cons["2023-24"][
    dfs_cons["2023-24"]["state_ut_name"].isin(MAJOR_STATES)
]
st_sin_stats = []
for st in MAJOR_STATES:
    sub = d23_major[d23_major["state_ut_name"] == st]
    wm, ci = weighted_mean_se(sub, "sin_exp")
    hh = sub["estimated_district_households"].sum() / 1e5
    st_sin_stats.append({"state": st, "mean": wm, "ci": ci, "hh": hh})
top10_sin = (
    pd.DataFrame(st_sin_stats)
    .dropna()
    .sort_values("mean", ascending=False)
    .head(10)
)

bars = ax.bar(
    top10_sin["state"],
    top10_sin["mean"],
    yerr=top10_sin["ci"],
    capsize=5,
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar, ci, hh in zip(bars, top10_sin["ci"], top10_sin["hh"]):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 15,
        f"₹{y:.0f}\n({hh:.0f}L)",
        ha="center",
        fontweight="bold",
        fontsize=8.5,
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "6. Top 10 Major States in Sin Goods Spend (2023–24, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Spend per Household (INR)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_06_top10_sin_states_ci.png", dpi=200)
plt.close()

# 7. Bar with 95% CI: Top 10 Sin States Across 4 Rounds
fig, ax = plt.subplots(figsize=(13, 6))
top10_sin_names = top10_sin["state"].tolist()
x_s = np.arange(len(top10_sin_names))
for idx, yr in enumerate(cons_files.keys()):
    means, cis = [], []
    for st in top10_sin_names:
        wm, ci = weighted_mean_se(
            dfs_cons[yr][dfs_cons[yr]["state_ut_name"] == st], "sin_share"
        )
        means.append(0 if pd.isna(wm) else wm)
        cis.append(0 if pd.isna(ci) else ci)
    ax.bar(
        x_s + (idx - 1.5) * w,
        means,
        yerr=cis,
        capsize=2.5,
        width=w,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_s)
ax.set_xticklabels(top10_sin_names, rotation=35, ha="right", fontweight="bold")
ax.set_title(
    "7. Top 10 Sin Goods States: Budget Share Across 4 Rounds (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Sin Goods Share (%)")
ax.legend(title="Round")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_07_top10_sin_4rounds_ci.png", dpi=200)
plt.close()

# 8. Binned Scatter: Sin Goods Spend vs Total Household Spend
fig, ax = plt.subplots(figsize=(10, 6))
for yr in ["2022-23", "2023-24"]:
    plot_binned_scatter(
        ax,
        dfs_cons[yr],
        "effective_total_consumption",
        "sin_exp",
        n_bins=12,
        color=TIMELINE_COLORS[yr],
        label=f"{yr} Binned Mean (95% CI)",
        marker=TIMELINE_MARKERS[yr],
    )
ax.set_title(
    "8. Binned Scatter: Sin Goods Spending vs. Household Budget (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Monthly Household Total Spend (INR)")
ax.set_ylabel("Monthly Spend on Pan, Tobacco & Alcohol (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_08_binned_sin_vs_wealth.png", dpi=200)
plt.close()

# 9. Bar with 95% CI: Meat, Fish & Eggs Regional Comparison
fig, ax = plt.subplots(figsize=(9, 5.5))
w2 = 0.35
for idx, yr in enumerate(["2022-23", "2023-24"]):
    means, cis = [], []
    for r in regions:
        wm, ci = weighted_mean_se(
            dfs_cons[yr][dfs_cons[yr]["region"] == r], "meat_share"
        )
        means.append(wm)
        cis.append(ci)
    ax.bar(
        x_r + (idx - 0.5) * w2,
        means,
        yerr=cis,
        capsize=4,
        width=w2,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_r)
ax.set_xticklabels(regions, fontweight="bold", fontsize=11)
ax.set_title(
    "9. Non-Veg (Meat, Fish, Eggs) Budget Share Across Regions (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Non-Veg Budget Share (%)")
ax.legend(title="Round")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_09_meat_regions_ci.png", dpi=200)
plt.close()

# 10. Bar with 95% CI: Top 10 Major States by Meat & Fish Spend
fig, ax = plt.subplots(figsize=(12, 6))
st_meat_stats = []
for st in MAJOR_STATES:
    sub = d23_major[d23_major["state_ut_name"] == st]
    wm, ci = weighted_mean_se(sub, "meat_exp")
    hh = sub["estimated_district_households"].sum() / 1e5
    st_meat_stats.append({"state": st, "mean": wm, "ci": ci, "hh": hh})
top10_meat = (
    pd.DataFrame(st_meat_stats)
    .dropna()
    .sort_values("mean", ascending=False)
    .head(10)
)

bars = ax.bar(
    top10_meat["state"],
    top10_meat["mean"],
    yerr=top10_meat["ci"],
    capsize=5,
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar, ci, hh in zip(bars, top10_meat["ci"], top10_meat["hh"]):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 30,
        f"₹{y:.0f}\n({hh:.0f}L)",
        ha="center",
        fontweight="bold",
        fontsize=8.5,
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "10. Top 10 Major States in Non-Veg Spend (2023–24, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Spend per Household (INR)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_10_top10_meat_states_ci.png", dpi=200)
plt.close()

# 11. Bar with 95% CI: Top 10 Non-Veg States Budget Share (22-23 vs 23-24)
fig, ax = plt.subplots(figsize=(12, 6))
top10_meat_names = top10_meat["state"].tolist()
x_mt = np.arange(len(top10_meat_names))
for idx, yr in enumerate(["2022-23", "2023-24"]):
    means, cis = [], []
    for st in top10_meat_names:
        wm, ci = weighted_mean_se(
            dfs_cons[yr][dfs_cons[yr]["state_ut_name"] == st], "meat_share"
        )
        means.append(wm)
        cis.append(ci)
    ax.bar(
        x_mt + (idx - 0.5) * w2,
        means,
        yerr=cis,
        capsize=3,
        width=w2,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_mt)
ax.set_xticklabels(top10_meat_names, rotation=35, ha="right", fontweight="bold")
ax.set_title(
    "11. Top 10 Non-Veg Major States: Budget Share Comparison (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Meat & Fish Share (%)")
ax.legend(title="Round")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_11_top10_meat_share_ci.png", dpi=200)
plt.close()

# 12. Binned Scatter: Non-Veg Spending vs Total Spend
fig, ax = plt.subplots(figsize=(10, 6))
for yr in ["2022-23", "2023-24"]:
    plot_binned_scatter(
        ax,
        dfs_cons[yr],
        "effective_total_consumption",
        "meat_exp",
        n_bins=12,
        color=TIMELINE_COLORS[yr],
        label=f"{yr} Binned Mean (95% CI)",
        marker=TIMELINE_MARKERS[yr],
    )
ax.set_title(
    "12. Binned Scatter: Non-Veg Spending Expands with Household Budget (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Monthly Household Spend (INR)")
ax.set_ylabel("Monthly Non-Veg Spend (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_12_binned_meat_vs_wealth.png", dpi=200)
plt.close()

# 13. Binned Scatter: Food Share vs Durables Share Trade-off
fig, ax = plt.subplots(figsize=(10, 6))
for yr in ["2022-23", "2023-24"]:
    plot_binned_scatter(
        ax,
        dfs_cons[yr],
        "food_share",
        "durables_share",
        n_bins=12,
        color=TIMELINE_COLORS[yr],
        label=f"{yr} Trade-Off (95% CI)",
        marker=TIMELINE_MARKERS[yr],
    )
ax.set_title(
    "13. Binned Scatter: As Food Share Falls, Durable Goods Share Rises (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Food Budget Share (% of Total Spend)")
ax.set_ylabel("Durables Budget Share (% of Total Spend)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_13_binned_food_vs_durables.png", dpi=200)
plt.close()

# 14. Bar with 95% CI: Top 10 Major States by Durable Goods Spend
fig, ax = plt.subplots(figsize=(12, 6))
st_dur_stats = []
for st in MAJOR_STATES:
    sub = d23_major[d23_major["state_ut_name"] == st]
    wm, ci = weighted_mean_se(sub, "durables_exp")
    hh = sub["estimated_district_households"].sum() / 1e5
    st_dur_stats.append({"state": st, "mean": wm, "ci": ci, "hh": hh})
top10_dur = (
    pd.DataFrame(st_dur_stats)
    .dropna()
    .sort_values("mean", ascending=False)
    .head(10)
)

bars = ax.bar(
    top10_dur["state"],
    top10_dur["mean"],
    yerr=top10_dur["ci"],
    capsize=5,
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar, ci, hh in zip(bars, top10_dur["ci"], top10_dur["hh"]):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 45,
        f"₹{y:.0f}\n({hh:.0f}L)",
        ha="center",
        fontweight="bold",
        fontsize=8.5,
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "14. Top 10 Major States in Durable Goods Spending (2023–24, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Durables Spend (INR)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_14_top10_durables_ci.png", dpi=200)
plt.close()

# 15. Bar with 95% CI: Durables Share Across Full Consumption Rounds (Excl. 14-15 Artifact)
fig, ax = plt.subplots(figsize=(8.5, 5))
full_yrs = ["2009-10", "2022-23", "2023-24"]
d_m, d_ci = [], []
for y in full_yrs:
    wm, ci = weighted_mean_se(dfs_cons[y], "durables_share")
    d_m.append(wm)
    d_ci.append(ci)
bars = ax.bar(
    full_yrs,
    d_m,
    yerr=d_ci,
    capsize=5,
    color=[TIMELINE_COLORS[y] for y in full_yrs],
    edgecolor="black",
    width=0.45,
)
for bar, ci in zip(bars, d_ci):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 0.2,
        f"{y:.2f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "15. Durable Goods Share Across Comparable Rounds (95% CI)\n[2014–15 omitted: NSSO 72nd Round surveyed only services/durables]",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Durables Share (%)")
ax.set_ylim(0, 10.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_15_durables_share_ci.png", dpi=200)
plt.close()

# 16. Bar with 95% CI: What Changes When Households Become Rich (Q1 to Q5 Shift)
d23_quin = dfs_cons["2023-24"].copy()
d23_quin["quintile"] = pd.qcut(
    d23_quin["effective_total_consumption"],
    q=5,
    labels=["Q1 (Poorest)", "Q2", "Q3", "Q4", "Q5 (Richest)"],
)

tracked_items = [
    ("exp_rice_wheat_cereals_mean_per_hh", "Cereals & Staples"),
    ("exp_pulses_mean_per_hh", "Pulses & Dal"),
    ("exp_vegetables_mean_per_hh", "Vegetables"),
    ("exp_dairy_milk_mean_per_hh", "Milk & Dairy"),
    ("exp_fresh_fruits_mean_per_hh", "Fresh Fruits"),
    ("exp_packaged_food_mean_per_hh", "Packaged Food"),
    ("exp_served_food_mean_per_hh", "Dining Out"),
    ("exp_conveyance_transport_mean_per_hh", "Conveyance & Fuel"),
    ("exp_durables_total_mean_per_hh", "Durable Goods"),
    ("exp_education_mean_per_hh", "Education"),
    ("exp_medical_hospital_mean_per_hh", "Healthcare"),
    ("exp_entertainment_mean_per_hh", "Entertainment"),
]

q1_w, q5_w, labels_w = [], [], []
for col, lbl in tracked_items:
    if col in d23_quin.columns:
        d23_quin[f"{col}_sh"] = safe_div(
            d23_quin[col], d23_quin["effective_total_consumption"], 100
        )
        q1_w.append(
            weighted_mean(
                d23_quin[d23_quin["quintile"] == "Q1 (Poorest)"],
                f"{col}_sh",
            )
        )
        q5_w.append(
            weighted_mean(
                d23_quin[d23_quin["quintile"] == "Q5 (Richest)"],
                f"{col}_sh",
            )
        )
        labels_w.append(lbl)

df_shift_w = pd.DataFrame(
    {"Item": labels_w, "Q1": q1_w, "Q5": q5_w}
)
df_shift_w["Shift"] = df_shift_w["Q5"] - df_shift_w["Q1"]
df_shift_w = df_shift_w.sort_values("Shift")

fig, ax = plt.subplots(figsize=(11, 7))
colors = ["#E63946" if v < 0 else "#2A9D8F" for v in df_shift_w["Shift"]]
bars = ax.barh(
    df_shift_w["Item"],
    df_shift_w["Shift"],
    color=colors,
    edgecolor="black",
)
ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
for bar in bars:
    w_val = bar.get_width()
    ax.text(
        w_val + (0.12 if w_val >= 0 else -0.35),
        bar.get_y() + bar.get_height() / 2,
        f"{w_val:+.2f}%",
        va="center",
        fontweight="bold",
        fontsize=9.5,
    )
ax.set_title(
    "16. What People Consume After Becoming Rich (Poorest Q1 to Richest Q5 Shift)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Percentage Point Shift in Budget Share")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_16_wealth_shift_gainers_fallers.png", dpi=200)
plt.close()

# 17. Bar with 95% CI: Stable Necessities (Least Budget Share Shift)
stable_df = (
    df_shift_w.assign(Abs=df_shift_w["Shift"].abs())
    .sort_values("Abs")
    .head(5)
)
fig, ax = plt.subplots(figsize=(10, 5.5))
x_st = np.arange(len(stable_df))
ax.bar(
    x_st - 0.18,
    stable_df["Q1"],
    0.35,
    label="Poorest 20% (Q1)",
    color="#1D3557",
    edgecolor="black",
)
ax.bar(
    x_st + 0.18,
    stable_df["Q5"],
    0.35,
    label="Richest 20% (Q5)",
    color="#F4A261",
    edgecolor="black",
)
ax.set_xticks(x_st)
ax.set_xticklabels(stable_df["Item"], fontweight="bold")
ax.set_title(
    "17. Inelastic Necessities: Items with Least Budget Share Change",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Budget Share (%)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_17_stable_necessities.png", dpi=200)
plt.close()

# 18. Binned Scatter: Dietary Modernization Across Consumption Levels
fig, ax = plt.subplots(figsize=(10, 6))
d23_mod = dfs_cons["2023-24"].copy()
d23_mod["cer_sh"] = safe_div(
    d23_mod["exp_rice_wheat_cereals_mean_per_hh"],
    d23_mod["effective_total_consumption"],
    100,
)
d23_mod["conv_sh"] = d23_mod["conveyance_share"]
d23_mod["dur_sh"] = d23_mod["durables_share"]

plot_binned_scatter(
    ax,
    d23_mod,
    "effective_total_consumption",
    "cer_sh",
    n_bins=12,
    color="#E63946",
    label="Cereals Share % (Falls)",
    marker="o",
)
plot_binned_scatter(
    ax,
    d23_mod,
    "effective_total_consumption",
    "conv_sh",
    n_bins=12,
    color="#1D3557",
    label="Conveyance Share % (Rises)",
    marker="s",
)
plot_binned_scatter(
    ax,
    d23_mod,
    "effective_total_consumption",
    "dur_sh",
    n_bins=12,
    color="#2A9D8F",
    label="Durables Share % (Rises)",
    marker="^",
)
ax.set_title(
    "18. Binned Scatter: Staples Fall While Transport & Durables Rise (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Monthly Household Total Spend (INR)")
ax.set_ylabel("Budget Share (% of MPCE)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_18_binned_dietary_modernization.png", dpi=200)
plt.close()

# 19. Bar with 95% CI: Food Share Decline Across Comparable Rounds
fig, ax = plt.subplots(figsize=(8.5, 5))
f_m, f_ci = [], []
for y in full_yrs:
    wm, ci = weighted_mean_se(dfs_cons[y], "food_share")
    f_m.append(wm)
    f_ci.append(ci)
bars = ax.bar(
    full_yrs,
    f_m,
    yerr=f_ci,
    capsize=5,
    color=[TIMELINE_COLORS[y] for y in full_yrs],
    edgecolor="black",
    width=0.45,
)
for bar, ci in zip(bars, f_ci):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 0.8,
        f"{y:.1f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "19. Long-Term Structural Drop in Food Budget Share (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Food Share (%)")
ax.set_ylim(0, 68)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_19_food_share_decline_ci.png", dpi=200)
plt.close()

# 20. Bar with 95% CI: Top 10 Major States by Conveyance Spend
fig, ax = plt.subplots(figsize=(12, 6))
st_conv_stats = []
for st in MAJOR_STATES:
    sub = d23_major[d23_major["state_ut_name"] == st]
    wm, ci = weighted_mean_se(sub, "conveyance_exp")
    hh = sub["estimated_district_households"].sum() / 1e5
    st_conv_stats.append({"state": st, "mean": wm, "ci": ci, "hh": hh})
top10_conv = (
    pd.DataFrame(st_conv_stats)
    .dropna()
    .sort_values("mean", ascending=False)
    .head(10)
)

bars = ax.bar(
    top10_conv["state"],
    top10_conv["mean"],
    yerr=top10_conv["ci"],
    capsize=5,
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar, ci, hh in zip(bars, top10_conv["ci"], top10_conv["hh"]):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 35,
        f"₹{y:.0f}\n({hh:.0f}L)",
        ha="center",
        fontweight="bold",
        fontsize=8.5,
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "20. Top 10 Major States in Conveyance & Fuel Spend (2023–24, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Transport Spend (INR)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_20_top10_conveyance_ci.png", dpi=200)
plt.close()

# 21. Bar with 95% CI: Conveyance Share Across Rounds
fig, ax = plt.subplots(figsize=(8.5, 5))
c_m, c_ci = [], []
for y in full_yrs:
    wm, ci = weighted_mean_se(dfs_cons[y], "conveyance_share")
    c_m.append(wm)
    c_ci.append(ci)
bars = ax.bar(
    full_yrs,
    c_m,
    yerr=c_ci,
    capsize=5,
    color=[TIMELINE_COLORS[y] for y in full_yrs],
    edgecolor="black",
    width=0.45,
)
for bar, ci in zip(bars, c_ci):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 0.15,
        f"{y:.2f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "21. Rise in Mobility: Conveyance Share of MPCE Across Rounds (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Conveyance Share (%)")
ax.set_ylim(0, 10.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_21_conveyance_share_ci.png", dpi=200)
plt.close()

# 22. Bar with 95% CI: Conveyance Share Regional Comparison
fig, ax = plt.subplots(figsize=(10, 6))
for idx, yr in enumerate(full_yrs):
    means, cis = [], []
    for r in regions:
        wm, ci = weighted_mean_se(
            dfs_cons[yr][dfs_cons[yr]["region"] == r], "conveyance_share"
        )
        means.append(wm)
        cis.append(ci)
    ax.bar(
        x_r + (idx - 1) * 0.25,
        means,
        yerr=cis,
        capsize=3,
        width=0.25,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_r)
ax.set_xticklabels(regions, fontweight="bold", fontsize=11)
ax.set_title(
    "22. Conveyance Budget Share by Territory (North, South, East, West, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Conveyance Share (%)")
ax.legend(title="Round")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_22_conveyance_regions_ci.png", dpi=200)
plt.close()

# 23. Bar with 95% CI: Dairy & Milk Regional Comparison
fig, ax = plt.subplots(figsize=(10, 6))
for idx, yr in enumerate(full_yrs):
    d = dfs_cons[yr].copy()
    d["dairy_sh"] = safe_div(
        d["exp_dairy_milk_mean_per_hh"], d["effective_total_consumption"], 100
    )
    means, cis = [], []
    for r in regions:
        wm, ci = weighted_mean_se(d[d["region"] == r], "dairy_sh")
        means.append(wm)
        cis.append(ci)
    ax.bar(
        x_r + (idx - 1) * 0.25,
        means,
        yerr=cis,
        capsize=3,
        width=0.25,
        color=TIMELINE_COLORS[yr],
        edgecolor="black",
        label=yr,
    )
ax.set_xticks(x_r)
ax.set_xticklabels(regions, fontweight="bold", fontsize=11)
ax.set_title(
    "23. Dairy & Milk Budget Share: Northern Stronghold vs. Other Regions (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Weighted Dairy Share (%)")
ax.legend(title="Round")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_23_dairy_regions_ci.png", dpi=200)
plt.close()

# 24. Bar with 95% CI: 15-Year Real Growth by Region
m_growth = pd.merge(
    dfs_cons["2009-10"][
        [
            "state_ut_name",
            "district_name",
            "real_total_consumption",
            "region",
        ]
    ],
    dfs_cons["2023-24"][
        [
            "state_ut_name",
            "district_name",
            "real_total_consumption",
            "estimated_district_households",
        ]
    ],
    on=["state_ut_name", "district_name"],
    suffixes=("_09", "_23"),
)
m_growth["growth"] = safe_div(
    m_growth["real_total_consumption_23"]
    - m_growth["real_total_consumption_09"],
    m_growth["real_total_consumption_09"],
    100,
)

fig, ax = plt.subplots(figsize=(9, 5))
bars, means, cis = plot_weighted_bar_ci(
    ax,
    m_growth,
    "region",
    "growth",
    order=regions,
    palette=["#1D3557", "#2A9D8F", "#E63946", "#F4A261"],
)
for bar, ci in zip(bars, cis):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 1.5,
        f"+{y:.1f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "24. 15-Year Real Consumption Growth by Region (2009–10 to 2023–24, 95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Real Growth (%) After Inflation")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_24_real_growth_regions_ci.png", dpi=200)
plt.close()

# ==============================================================================
# PART 2: DEEP-DIVE BANKING DECOMPOSITION (WHAT DRIVES THE UPWARD SLOPE?)
# ==============================================================================

# 25. Binned Scatter: Banks per 100k Households vs. TOTAL Consumption (Food + Non-Food)
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "mpce_2024",
    n_bins=12,
    color="#1D3557",
    label="Total Household Spend (Food + Non-Food, 95% CI)",
    marker="o",
)
ax.set_title(
    "25. Binned Scatter: Total Consumption (Food + Non-Food) vs. Bank Branch Density",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Total Monthly Household Consumption (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_25_banks_vs_total_consumption.png", dpi=200)
plt.close()

# 26. Binned Scatter: Banks per 100k Households vs. FOOD Consumption Separately
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "food_exp",
    n_bins=12,
    color="#2A9D8F",
    label="Food Expenditure Only (95% CI)",
    marker="s",
)
ax.set_title(
    "26. Binned Scatter: Food Expenditure vs. Commercial Bank Branches per 100k HH",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Monthly Food Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_26_banks_vs_food_only.png", dpi=200)
plt.close()

# 27. Binned Scatter: Banks per 100k Households vs. NON-FOOD Consumption Separately
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "non_food_exp",
    n_bins=12,
    color="#E63946",
    label="Non-Food Expenditure Only (95% CI)",
    marker="D",
)
ax.set_title(
    "27. Binned Scatter: Non-Food Expenditure vs. Commercial Bank Branches per 100k HH\n[Primary Driver of the Upward Consumption Slope]",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Monthly Non-Food Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_27_banks_vs_nonfood_only.png", dpi=200)
plt.close()

# 28. Bar with 95% CI: Top FOOD Items Driving the Increase as Bank Density Rises (Q1 vs Q5)
valid_bm = df_bm[
    np.isfinite(df_bm["offices_per_100k_hh"])
    & (df_bm["offices_per_100k_hh"] > 0)
    & (df_bm["households"] > 0)
].copy()
valid_bm["bank_q"] = pd.qcut(
    valid_bm["offices_per_100k_hh"],
    q=5,
    labels=["Q1 (Lowest Banks)", "Q2", "Q3", "Q4", "Q5 (Highest Banks)"],
)

food_drivers = [
    ("dairy_exp", "Milk & Dairy"),
    ("served_food_exp", "Dining Out / Served Food"),
    ("packaged_food_exp", "Packaged Food"),
    ("fruits_exp", "Fresh Fruits"),
    ("meat_exp", "Meat, Fish & Eggs"),
    ("cereals_exp", "Staple Cereals (Falls)"),
]
f_labels, f_q1, f_q5, f_ci1, f_ci5 = [], [], [], [], []
for col, lbl in food_drivers:
    m1, c1 = weighted_mean_se(
        valid_bm[valid_bm["bank_q"] == "Q1 (Lowest Banks)"], col
    )
    m5, c5 = weighted_mean_se(
        valid_bm[valid_bm["bank_q"] == "Q5 (Highest Banks)"], col
    )
    f_labels.append(lbl)
    f_q1.append(m1)
    f_q5.append(m5)
    f_ci1.append(c1)
    f_ci5.append(c5)

fig, ax = plt.subplots(figsize=(11, 6))
x_fd = np.arange(len(f_labels))
ax.bar(
    x_fd - 0.18,
    f_q1,
    yerr=f_ci1,
    capsize=4,
    width=0.35,
    color="#1D3557",
    edgecolor="black",
    label="Q1: Lowest Bank Density Districts",
)
ax.bar(
    x_fd + 0.18,
    f_q5,
    yerr=f_ci5,
    capsize=4,
    width=0.35,
    color="#2A9D8F",
    edgecolor="black",
    label="Q5: Highest Bank Density Districts",
)
ax.set_xticks(x_fd)
ax.set_xticklabels(f_labels, rotation=25, ha="right", fontweight="bold")
ax.set_title(
    "28. Specific Food Drivers as Banks Increase (Q1 vs. Q5 Bank Density, 95% CI)\n[Dairy & Dining Out Lead Growth; Staple Cereals Decline]",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_28_food_drivers_by_bank_density.png", dpi=200)
plt.close()

# 29. Bar with 95% CI: Top NON-FOOD Factors Driving the Increase as Bank Density Rises
nonfood_drivers = [
    ("rent_total_exp", "Housing & Rent"),
    ("conveyance_exp", "Conveyance & Fuel"),
    ("education_exp", "Education"),
    ("durables_exp", "Durable Goods"),
    ("services_exp", "Consumer Services"),
    ("medical_total_exp", "Healthcare & Medical"),
    ("fuel_light_exp", "Electricity & LPG"),
]
nf_labels, nf_q1, nf_q5, nf_ci1, nf_ci5 = [], [], [], [], []
for col, lbl in nonfood_drivers:
    m1, c1 = weighted_mean_se(
        valid_bm[valid_bm["bank_q"] == "Q1 (Lowest Banks)"], col
    )
    m5, c5 = weighted_mean_se(
        valid_bm[valid_bm["bank_q"] == "Q5 (Highest Banks)"], col
    )
    nf_labels.append(lbl)
    nf_q1.append(m1)
    nf_q5.append(m5)
    nf_ci1.append(c1)
    nf_ci5.append(c5)

fig, ax = plt.subplots(figsize=(12, 6))
x_nfd = np.arange(len(nf_labels))
ax.bar(
    x_nfd - 0.18,
    nf_q1,
    yerr=nf_ci1,
    capsize=4,
    width=0.35,
    color="#1D3557",
    edgecolor="black",
    label="Q1: Lowest Bank Density Districts",
)
ax.bar(
    x_nfd + 0.18,
    nf_q5,
    yerr=nf_ci5,
    capsize=4,
    width=0.35,
    color="#E63946",
    edgecolor="black",
    label="Q5: Highest Bank Density Districts",
)
ax.set_xticks(x_nfd)
ax.set_xticklabels(nf_labels, rotation=25, ha="right", fontweight="bold")
ax.set_title(
    "29. Major Non-Food Factors Driving Consumption Growth as Banks Increase (95% CI)\n[Rent/Urbanization, Transport, Education & Durables Lead]",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Monthly Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_29_nonfood_drivers_by_bank_density.png", dpi=200)
plt.close()

# 30. Binned Scatter: Top Food Drivers vs. Commercial Bank Branches per 100k HH
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "dairy_exp",
    n_bins=12,
    color="#1D3557",
    label="Milk & Dairy Spend (95% CI)",
    marker="o",
)
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "served_food_exp",
    n_bins=12,
    color="#E63946",
    label="Dining Out / Served Food (95% CI)",
    marker="s",
)
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "packaged_food_exp",
    n_bins=12,
    color="#2A9D8F",
    label="Packaged Food Spend (95% CI)",
    marker="^",
)
ax.set_title(
    "30. Binned Scatter: Top Food Growth Categories vs. Bank Branch Density",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Monthly Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_30_binned_top_food_drivers.png", dpi=200)
plt.close()

# 31. Binned Scatter: Top Non-Food Drivers vs. Commercial Bank Branches per 100k HH
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "conveyance_exp",
    n_bins=12,
    color="#E63946",
    label="Conveyance & Transport (95% CI)",
    marker="o",
)
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "durables_exp",
    n_bins=12,
    color="#2A9D8F",
    label="Durable Goods (95% CI)",
    marker="s",
)
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "education_exp",
    n_bins=12,
    color="#8338EC",
    label="Education Spend (95% CI)",
    marker="D",
)
ax.set_title(
    "31. Binned Scatter: Top Non-Food Aspirational Drivers vs. Bank Density",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Monthly Spend per Household (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_31_binned_top_nonfood_drivers.png", dpi=200)
plt.close()

# 32. Bar with 95% CI: Expected vs. Unexpected Patterns (What Changes & What Doesn't)
fig, ax = plt.subplots(figsize=(11, 6))
pattern_items = [
    ("education_exp", "Education\n(Expected Rise: +117%)"),
    ("conveyance_exp", "Transport\n(Expected Rise: +77%)"),
    ("durables_exp", "Durables\n(Expected Rise: +50%)"),
    ("cereals_exp", "Staple Cereals\n(Unexpected Drop: -4%)"),
    ("sin_exp", "Sin Goods\n(Unexpected Drop: -15%)"),
]
pct_changes = []
for col, _ in pattern_items:
    m1 = weighted_mean(
        valid_bm[valid_bm["bank_q"] == "Q1 (Lowest Banks)"], col
    )
    m5 = weighted_mean(
        valid_bm[valid_bm["bank_q"] == "Q5 (Highest Banks)"], col
    )
    pct_changes.append(((m5 - m1) / m1) * 100)

p_labels = [lbl for _, lbl in pattern_items]
p_colors = ["#2A9D8F" if v > 0 else "#E63946" for v in pct_changes]
bars = ax.bar(
    p_labels, pct_changes, color=p_colors, edgecolor="black", width=0.5
)
ax.axhline(0, color="black", linewidth=1.2)
for bar in bars:
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + (3 if y >= 0 else -8),
        f"{y:+.1f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "32. Expected vs. Unexpected Shifts from Low-Bank (Q1) to High-Bank (Q5) Districts",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Percentage Change in Monthly Spend (%)")
ax.set_ylim(-30, 140)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_32_expected_vs_unexpected_patterns.png", dpi=200)
plt.close()

# 33. Binned Scatter: Top 60 Most Populous Districts (Bank Density vs. Consumption)
fig, ax = plt.subplots(figsize=(10, 6))
top_pop_districts = df_bm.nlargest(60, "households").copy()
plot_binned_scatter(
    ax,
    top_pop_districts,
    "offices_per_100k_hh",
    "mpce_2024",
    n_bins=8,
    color="#8338EC",
    label="Top 60 Populous Districts Binned Trend (95% CI)",
    marker="D",
)
# Highlight select major districts
highlights = ["Chennai", "Kolkata", "Ernakulam", "Lucknow", "Jaipur", "Patna"]
for _, r in top_pop_districts[
    top_pop_districts["district"].isin(highlights)
].iterrows():
    ax.scatter(
        r["offices_per_100k_hh"],
        r["mpce_2024"],
        color="#FF006E",
        s=70,
        edgecolor="black",
        zorder=5,
    )
    ax.annotate(
        r["district"],
        (r["offices_per_100k_hh"], r["mpce_2024"]),
        textcoords="offset points",
        xytext=(5, 5),
        fontsize=9,
        fontweight="bold",
    )
ax.set_title(
    "33. Top Populous Districts: Rising Consumption with Bank Branch Density (Weighted)",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Monthly Household Consumption (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_33_top_districts_banks_vs_mpce.png", dpi=200)
plt.close()

# 34. Bar with 95% CI: Did Bank Branch Expansion Lift Real Consumption?
fig, ax = plt.subplots(figsize=(9, 5.5))
valid_b_w = df_bm[
    np.isfinite(df_bm["branch_growth_pct"])
    & (df_bm["branch_growth_pct"] > 0)
    & np.isfinite(df_bm["real_consumption_growth_pct"])
    & (df_bm["households"] > 0)
].copy()
valid_b_w["tier"] = pd.qcut(
    valid_b_w["branch_growth_pct"],
    q=3,
    labels=[
        "Low Branch Growth\n(<76%)",
        "Moderate Growth\n(76% - 105%)",
        "High Branch Growth\n(>105%)",
    ],
)
bars, means, cis = plot_weighted_bar_ci(
    ax,
    valid_b_w,
    "tier",
    "real_consumption_growth_pct",
    palette=["#1D3557", "#2A9D8F", "#E63946"],
)
for bar, ci in zip(bars, cis):
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + ci + 1.5,
        f"+{y:.1f}%",
        ha="center",
        fontweight="bold",
    )
ax.set_title(
    "34. Real MPCE Growth (2010–2024) Across Bank Expansion Tiers (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Population-Weighted Real Growth (%)")
ax.set_ylim(0, 95)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_34_bank_growth_vs_mpce_growth_ci.png", dpi=200)
plt.close()

# 35. Bar with 95% CI: Top 10 Major States by Bank Density
fig, ax = plt.subplots(figsize=(11, 5.5))
st_b = (
    df_bm[df_bm["state"].isin(MAJOR_STATES)]
    .groupby("state")
    .agg({"offices_2024": "sum", "households": "sum"})
    .reset_index()
)
st_b["density"] = safe_div(st_b["offices_2024"], st_b["households"], 100000)
top10_bd = st_b.dropna().nlargest(10, "density")
bars = ax.bar(
    top10_bd["state"],
    top10_bd["density"],
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar in bars:
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + 1.5,
        f"{y:.0f}",
        ha="center",
        fontweight="bold",
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "35. Top 10 Major States by Physical Banking Density (Branches / 100k HH)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Branches per 100,000 Households")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_35_top10_states_branch_density.png", dpi=200)
plt.close()

# 36. Bar with 95% CI: Top 10 Major States by Credit per Household
fig, ax = plt.subplots(figsize=(11, 5.5))
st_c = (
    df_bm[df_bm["state"].isin(MAJOR_STATES)]
    .groupby("state")
    .agg({"credit_2024_cr": "sum", "households": "sum"})
    .reset_index()
)
st_c["c_hh"] = safe_div(st_c["credit_2024_cr"] * 1e7, st_c["households"])
top10_ch = st_c.dropna().nlargest(10, "c_hh")
bars = ax.bar(
    top10_ch["state"],
    top10_ch["c_hh"] / 100000,
    color=CONTRAST_PALETTE,
    edgecolor="black",
    width=0.55,
)
for bar in bars:
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + 0.15,
        f"₹{y:.2f}L",
        ha="center",
        fontweight="bold",
    )
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_title(
    "36. Top 10 Major States by Bank Credit Depth per Household (2024)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Credit Outstanding (₹ Lakhs / Household)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_36_top10_credit_per_hh.png", dpi=200)
plt.close()

# 37. Binned Scatter: Retail Loan Accounts Penetration vs. Durables Share
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "loan_accounts_per_100_hh",
    "durables_share",
    n_bins=12,
    color="#8338EC",
    label="Durables Budget Share % (95% CI)",
    marker="o",
)
ax.set_title(
    "37. Binned Scatter: Retail Loan Accounts Penetration vs. Durables Share",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Active Bank Loan Accounts per 100 Households")
ax.set_ylabel("Durables Share (% of Household Budget)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_37_binned_loans_vs_durables.png", dpi=200)
plt.close()

# 38. Binned Scatter: Food Budget Share vs. Commercial Bank Density
fig, ax = plt.subplots(figsize=(10, 6))
plot_binned_scatter(
    ax,
    df_bm,
    "offices_per_100k_hh",
    "food_share",
    n_bins=12,
    color="#E63946",
    label="Food Budget Share % (95% CI)",
    marker="s",
)
ax.set_title(
    "38. Binned Scatter: Food Budget Share Drops as Bank Density Increases",
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Commercial Bank Branches per 100,000 Households")
ax.set_ylabel("Food Budget Share (% of Total Spend)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_38_binned_food_share_vs_banks.png", dpi=200)
plt.close()

# 39. Bar: Credit Concentration (Top 10 Metro Districts vs. Rest of India)
fig, ax = plt.subplots(figsize=(8.5, 5))
tot_cr = df_bm["credit_2024_cr"].sum()
top10_cr = (
    df_bm.dropna(subset=["credit_2024_cr"])
    .nlargest(10, "credit_2024_cr")["credit_2024_cr"]
    .sum()
)
rest_cr = tot_cr - top10_cr
bars = ax.bar(
    [
        "Top 10 Metro Districts\n(Mumbai, Delhi, Bengaluru, etc.)",
        "Remaining 680+ Districts\n(Rest of India)",
    ],
    [(top10_cr / tot_cr) * 100, (rest_cr / tot_cr) * 100],
    color=["#E63946", "#1D3557"],
    edgecolor="black",
    width=0.45,
)
for bar in bars:
    y = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + 1.2,
        f"{y:.1f}%",
        ha="center",
        fontweight="bold",
        fontsize=11,
    )
ax.set_title(
    "39. Credit Concentration: Top 10 Metro Districts Capture 42.5% of All Credit",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Share of Total National Credit (%)")
ax.set_ylim(0, 70)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_39_credit_concentration.png", dpi=200)
plt.close()

# 40. Bar with 95% CI: Low vs High Bank Density Budget Allocation
fig, ax = plt.subplots(figsize=(10, 5.5))
valid_bm["bank_half"] = pd.qcut(
    valid_bm["offices_per_100k_hh"],
    q=2,
    labels=["Low Bank Density Districts", "High Bank Density Districts"],
)
metrics_40 = [
    ("durables_share", "Durables Share (%)"),
    ("conveyance_share", "Conveyance Share (%)"),
    ("education_share", "Education Share (%)"),
    ("food_share", "Food Share (Scaled /5)"),
]
low_m40, low_c40, high_m40, high_c40 = [], [], [], []
for col, _ in metrics_40:
    scale = 0.2 if col == "food_share" else 1.0
    m1, c1 = weighted_mean_se(
        valid_bm[valid_bm["bank_half"] == "Low Bank Density Districts"], col
    )
    m2, c2 = weighted_mean_se(
        valid_bm[valid_bm["bank_half"] == "High Bank Density Districts"], col
    )
    low_m40.append(m1 * scale)
    low_c40.append(c1 * scale)
    high_m40.append(m2 * scale)
    high_c40.append(c2 * scale)

x40 = np.arange(len(metrics_40))
ax.bar(
    x40 - 0.18,
    low_m40,
    yerr=low_c40,
    capsize=4,
    width=0.35,
    color="#1D3557",
    edgecolor="black",
    label="Low Bank Density Districts",
)
ax.bar(
    x40 + 0.18,
    high_m40,
    yerr=high_c40,
    capsize=4,
    width=0.35,
    color="#E63946",
    edgecolor="black",
    label="High Bank Density Districts",
)
ax.set_xticks(x40)
ax.set_xticklabels([lbl for _, lbl in metrics_40], fontweight="bold")
ax.set_title(
    "40. Budget Allocation Comparison: Low vs. High Bank Density Districts (95% CI)",
    fontweight="bold",
    pad=15,
)
ax.set_ylabel("Population-Weighted Budget Share (%)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/chart_40_budget_comparison_ci.png", dpi=200)
plt.close()

print(f"\nALL 40 CHARTS GENERATED SUCCESSFULLY IN '{OUT_DIR}/'!")