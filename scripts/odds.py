import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import common as K
import config as cfg

GROUP_TERM = f"C(race_group, Treatment('{cfg.REFERENCE_GROUP}'))"
CONTROLS = " + ".join([
    "C(dti_bin)", "ltv", "log_income", "log_loan_amount", "log_property_value", #financ
    "C(term_bucket)", "C(conforming)", "C(aus)", "C(channel)", #loan +app
    "C(age_bin)", "co_applicant",
    "tract_minority_pct", "tract_income_pct", "log_msa_income", "C(state)", "C(lender_bucket)", #neighb + lender
])


def fit(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.logit(formula, data=data).fit(disp=0, maxiter=200)


def pool_constant_lenders(d): #denies everyone
    rate = d.groupby("lender_bucket")["denied"].mean()
    constant = rate[(rate == 0) | (rate == 1)].index
    if len(constant):
        d = d.assign(lender_bucket=d.lender_bucket.where(~d.lender_bucket.isin(constant), "OTHER"))
    return d


def group_odds_ratios(model, suffix=None, value_name="odds_ratio"):
    ci = model.conf_int()
    rows = []
    terms = list(model.params.index)
    i = 0
    while i < len(terms):
        term = terms[i]
        wanted = (":" not in term) if suffix is None else term.endswith(suffix)
        if term.startswith(GROUP_TERM) and wanted:
            rows.append({"race_group": term.split("[T.")[1].split("]")[0],
                         value_name: np.exp(model.params[term]),
                         "ci_low": np.exp(ci.loc[term, 0]), "ci_high": np.exp(ci.loc[term, 1]),
                         "p_value": model.pvalues[term]})
        i += 1
    return pd.DataFrame(rows)


def per_year(df):
    out = []
    years = sorted(df.year.unique())
    specs = [("unadjusted", f"denied ~ {GROUP_TERM}"),
             ("adjusted", f"denied ~ {GROUP_TERM} + {CONTROLS}")]
    i = 0
    while i < len(years):
        year = years[i]
        d = pool_constant_lenders(df[df.year == year])
        j = 0
        while j < len(specs):
            label, formula = specs[j]
            m = fit(formula, d)
            t = group_odds_ratios(m)
            t.insert(0, "model", label)
            t.insert(0, "year", year)
            t["n"] = int(m.nobs)
            t["converged"] = bool(m.mle_retvals["converged"])
            out.append(t)
            j += 1
        print(f"  {year}: fitted on {len(d):,} applications")
        i += 1
    return pd.concat(out, ignore_index=True)


def rate_shock_test(df): # pooled model
    d = pool_constant_lenders(df).assign(post=(df.year >= 2022).astype(int))
    m = fit(f"denied ~ {GROUP_TERM} * post + C(year) + {CONTROLS}", d)
    return group_odds_ratios(m, suffix=":post", value_name="ratio_of_odds_ratios_post_vs_2019")


def figure(ors):
    con = K.connect()
    rates = con.execute("""
        SELECT rate_date, rate_30yr FROM mortgage_rates
        WHERE year(rate_date) BETWEEN ? AND ? ORDER BY 1
    """, [min(cfg.YEARS), max(cfg.YEARS)]).df()
    con.close()
    groups = [g for g in cfg.GROUPS if g != cfg.REFERENCE_GROUP]
    adj = ors[(ors.model == "adjusted") & ors.race_group.isin(groups)]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.12})
    offsets = dict(zip(groups, np.linspace(-0.08, 0.08, len(groups))))
    last = {}
    i = 0
    while i < len(groups):
        g = groups[i]
        t = adj[adj.race_group == g].sort_values("year")
        x = t.year + 0.5 + offsets[g]         
        ax.errorbar(x, t.odds_ratio, yerr=[t.odds_ratio - t.ci_low, t.ci_high - t.odds_ratio],
                    color=cfg.GROUP_COLORS[g], marker=cfg.GROUP_MARKERS[g], capsize=3, label=g)
        last[g] = t.odds_ratio.iloc[-1]
        i += 1
    ax.axhline(1, color=K.MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"1.0 = same odds as {cfg.REFERENCE_GROUP} applicants", xy=(min(cfg.YEARS) + 0.1, 1),
                xytext=(0, 5), textcoords="offset points", color=K.MUTED, fontsize=9)
    ax.set_ylim(bottom=min(0.9, adj.ci_low.min() * 0.95))
    ax.set_title("Adjusted odds of denial relative to White applicants (95% CI)")
    ax.set_ylabel("Odds ratio")
    ax.legend(loc="upper left", ncol=len(groups))
    K.end_labels(ax, max(cfg.YEARS) + 0.6, last, fmt="{:.2f}")

    ax2.plot(rates.rate_date.dt.year + (rates.rate_date.dt.dayofyear - 1) / 365.25,
             rates.rate_30yr, color=K.INK, linewidth=1.6)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylim(0, 9)
    ax2.set_yticks([0, 2, 4, 6, 8])
    ax2.set_ylabel("30-yr rate")
    ax2.set_xticks(range(min(cfg.YEARS), max(cfg.YEARS) + 2))
    ax2.set_xlabel("Each estimate sits at the middle of its application year; no HMDA data loaded for 2020-2021")
    K.save(fig, "odds_ratios_over_time.png")


def main():
    K.style()
    df = K.load_sample(dti_as_text=True)     

    print("A. Per-year regressions")
    ors = per_year(df)
    K.save_table(ors.round(4), "odds_ratios_by_year.csv")
    if not ors.converged.all():
        print("  WARNING: at least one regression did not converge; see the 'converged' column")

    print("B. Pooled rate-shock interaction")
    shock = rate_shock_test(df)
    K.save_table(shock.round(4), "rate_shock_interaction.csv")

    figure(ors)

    show = ors[ors.race_group.isin(cfg.GROUPS)].pivot_table(
        index=["race_group", "model"], columns="year", values="odds_ratio").round(2)
    print("\nOdds of denial vs White applicants:")
    print(show.to_string())
    print("\nChange after 2019 (ratio of adjusted odds ratios, 2022+ vs 2019):")
    print(shock[shock.race_group.isin(cfg.GROUPS)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
