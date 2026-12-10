# eda -- creates 5 pngs, w/ associated csvs, writes to outputs folder
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

import common as K
import config as cfg

def plot_group_lines(ax, x, t): # one ln / headln grp
    groups = list(cfg.GROUPS)
    i = 0
    while i < len(groups):
        g = groups[i]
        ax.plot(x, t[g], color=cfg.GROUP_COLORS[g], marker=cfg.GROUP_MARKERS[g], label=g)
        i += 1

def fig_denial_by_year(df): # line chart
    t = (df[df.race_group.isin(cfg.GROUPS)] 
         .groupby(["year", "race_group"])["denied"].mean().mul(100).unstack())
    K.save_table(t.round(2).reset_index(), "eda_denial_rate_by_group_year.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    plot_group_lines(ax, t.index, t)

    ax.set_xticks(list(t.index))
    ax.set_ylim(0, t.max().max() * 1.15)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title("Raw denial rate by race/ethnicity (no controls)")
    ax.set_xlabel("Application year (2020-2021 not in the data)")
    K.end_labels(ax, t.index[-1], {g: t[g].iloc[-1] for g in cfg.GROUPS}, fmt="{:.1f}%")
    ax.legend(loc="upper left", ncol=4)
    K.save(fig, "eda_1_denial_rate_by_group_year.png")


def fig_denial_by_dti(df): # line chart
    d = df[df.race_group.isin(cfg.GROUPS)]
    t = d.groupby(["dti_bin", "race_group"], observed=True)["denied"].mean().mul(100).unstack()
    n = d.groupby(["dti_bin", "race_group"], observed=True).size().unstack()
    K.save_table(t.round(2).reset_index(), "eda_denial_rate_by_dti_group.csv")
    K.save_table(n.reset_index(), "eda_n_by_dti_group.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(t.index))
    
    plot_group_lines(ax, x, t)
    
    ax.set_xticks(x, t.index)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title("Denial rate within the same debt-to-income band")
    ax.set_xlabel("Debt-to-income ratio")
    ax.legend(loc="upper left")
    K.save(fig, "eda_2_denial_rate_by_dti_group.png")


def fig_missing(con): # bar chart
    m = con.execute("""
        SELECT race_group,
               sum(pct_dropped_complete_case * n) / sum(n) AS pct_dropped  -- weighted by group size
        FROM read_csv(?) GROUP BY 1 ORDER BY 2
    """, [str(cfg.OUTPUTS / "missingness_by_group.csv")]).df()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh(m.race_group, m.pct_dropped, color="#257de0", height=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=K.INK, fontsize=9)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlim(0, m.pct_dropped.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Share of in-scope applications dropped for a missing control")
    ax.set_xlabel("Dropped by the complete-case rule, all years")
    K.save(fig, "eda_3_missing_data_by_group.png")


def fig_rate(con): # line chart
    r = con.execute("SELECT * FROM mortgage_rates WHERE rate_date >= DATE '2018-01-01' ORDER BY 1").df()
    annual = con.execute("""
        SELECT year(rate_date) AS year, round(avg(rate_30yr), 2) AS avg_rate_30yr
        FROM mortgage_rates WHERE year(rate_date) BETWEEN 2018 AND ? GROUP BY 1 ORDER BY 1
    """, [max(cfg.YEARS)]).df()
    K.save_table(annual, "eda_mortgage_rate_by_year.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    years = list(cfg.YEARS)
    i = 0
    while i < len(years):
        y = years[i]
        ax.axvspan(np.datetime64(f"{y}-01-01"), np.datetime64(f"{y}-12-31"), color="#257de0", alpha=0.08, lw=0)
        i += 1
    ax.plot(r.rate_date, r.rate_30yr, color=K.INK, linewidth=1.6)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(0, r.rate_30yr.max() * 1.1)
    ax.set_title("30-year fixed mortgage rate (shaded = years in this study)")
    ax.set_xlabel("Source: Freddie Mac via FRED, series MORTGAGE30US")
    K.save(fig, "eda_4_mortgage_rate.png")


def fig_volume(df): # grouped bar chart
    t = df.groupby(["year", "state"]).size().unstack()
    K.save_table(t.reset_index(), "eda_sample_size_by_year_state.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x, w = np.arange(len(t.index)), 0.38
    colors = {"NJ": "#257de0", "NY": "#f47230"}
    i = 0
    while i < len(t.columns):
        s = t.columns[i]
        bars = ax.bar(x + (i - 0.5) * (w + 0.03), t[s] / 1000, width=w, color=colors.get(s, "#666666"), label=s)
        ax.bar_label(bars, fmt="%.0fk", padding=2, color=K.INK, fontsize=8)
        i += 1
    ax.set_xticks(x, t.index)
    ax.grid(axis="x", visible=False)
    ax.set_title("Applications in the analysis sample")
    ax.set_ylabel("Thousands")
    ax.legend(loc="upper right", ncol=2)
    K.save(fig, "eda_5_sample_size.png")


def main():
    K.style()
    df = K.load_sample()
    con = K.connect()
    print(f"Analysis sample: {len(df):,} rows, overall denial rate {df.denied.mean():.2%}")

    #summary stats
    stats = df[["denied", "income_k", "loan_amount", "property_value", "ltv", "tract_minority_pct", "tract_income_pct"]].describe().T.round(2)
    K.save_table(stats.reset_index(names="variable"), "eda_summary_statistics.csv")

    fig_denial_by_year(df)
    fig_denial_by_dti(df)
    fig_missing(con)
    fig_rate(con)
    fig_volume(df)
    con.close()


if __name__ == "__main__":
    main()