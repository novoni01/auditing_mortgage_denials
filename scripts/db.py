"""Step 3: clean the raw files and load them into data/hmda.duckdb.

    python scripts/02_build_db.py

Tables it creates (re-running rebuilds all of them from data/raw/):
  raw_lar          every downloaded row, untouched, all columns as text
  mortgage_rates   weekly 30-year fixed rate from FRED
  lenders          one row per lender (LEI, name, application count)
  census_tracts    one row per tract per year (tract boundaries changed in 2022)
  applications     one cleaned, typed row per application, no post-decision fields
  model_sample     the filtered, complete-case rows the analysis uses
  sample_funnel    row counts after every filter (for the report)
It also writes the report tables to outputs/.
"""
import json

import duckdb
import pandas as pd

import config as cfg


def q(col):
    """Quote a raw column name (several contain hyphens)."""
    return f'"{col}"'


def num(col):
    """Text -> number. 'NA', 'Exempt' and blanks become NULL."""
    return f"TRY_CAST({q(col)} AS DOUBLE)"


def code(col):
    return f"TRY_CAST({q(col)} AS INTEGER)"


def main():
    con = duckdb.connect(str(cfg.DB_PATH))

    # ------------------------------------------------------------ raw_lar
    print("Loading raw CSVs ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_lar AS
        SELECT * FROM read_csv('{(cfg.RAW / "hmda_*.csv").as_posix()}',
                               all_varchar = true, union_by_name = true)
    """)
    leaked = [c for c in cfg.POST_DECISION_FIELDS
              if c not in [r[0] for r in con.execute("DESCRIBE raw_lar").fetchall()]]
    if leaked:
        print("  note: these post-decision fields are not in the download:", leaked)

    # ------------------------------------------------------------ mortgage_rates
    con.execute(f"""
        CREATE OR REPLACE TABLE mortgage_rates AS
        SELECT CAST(observation_date AS DATE) AS rate_date,
               CAST(MORTGAGE30US AS DOUBLE)   AS rate_30yr
        FROM read_csv('{(cfg.RAW / "mortgage30us.csv").as_posix()}', header = true)
        WHERE TRY_CAST(MORTGAGE30US AS DOUBLE) IS NOT NULL
    """)

    # ------------------------------------------------------------ applications
    print("Building applications ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE applications AS
        SELECT
            row_number() OVER ()                    AS app_id,
            {code('activity_year')}                 AS year,
            state_code                              AS state,
            county_code,
            NULLIF(census_tract, 'NA')              AS census_tract,
            lei,

            -- outcome
            {code('action_taken')}                  AS action_taken,
            -- denied = 1 for a denied application (3) or denied preapproval request (7);
            --          0 for originated (1) or approved but not accepted (2, 8);
            --          NULL for withdrawn, incomplete and purchased loans (no decision)
            CASE WHEN {code('action_taken')} IN (3, 7) THEN 1
                 WHEN {code('action_taken')} IN (1, 2, 8) THEN 0 END AS denied,

            -- who applied
            derived_race, derived_ethnicity, derived_sex,
            CASE
                WHEN derived_ethnicity = 'Hispanic or Latino' THEN 'Hispanic'
                WHEN derived_ethnicity = 'Not Hispanic or Latino' AND derived_race = 'White' THEN 'White'
                WHEN derived_ethnicity = 'Not Hispanic or Latino' AND derived_race = 'Black or African American' THEN 'Black'
                WHEN derived_ethnicity = 'Not Hispanic or Latino' AND derived_race = 'Asian' THEN 'Asian'
                WHEN derived_ethnicity IN ('Ethnicity Not Available', 'Free Form Text Only')
                  OR derived_race IN ('Race Not Available', 'Free Form Text Only') THEN 'Unknown'
                ELSE 'Other'
            END                                     AS race_group,
            CASE WHEN applicant_age IN ('8888', 'NA') OR applicant_age IS NULL
                 THEN 'unknown' ELSE applicant_age END AS age_bin,
            CASE WHEN {q('co-applicant_sex')} = '5' THEN 0 ELSE 1 END AS co_applicant,

            -- the loan they asked for
            {code('loan_type')}                     AS loan_type,
            {code('loan_purpose')}                  AS loan_purpose,
            {code('lien_status')}                   AS lien_status,
            {code('occupancy_type')}                AS occupancy_type,
            {code('construction_method')}           AS construction_method,
            total_units,
            {code('business_or_commercial_purpose')} AS business_purpose,
            {code('open-end_line_of_credit')}       AS open_end,
            {code('reverse_mortgage')}              AS reverse_mortgage,
            CASE {code('preapproval')} WHEN 1 THEN 1 ELSE 0 END AS preapproval_requested,
            conforming_loan_limit                   AS conforming,
            {num('loan_amount')}                    AS loan_amount,
            {num('loan_term')}                      AS loan_term,
            CASE WHEN {num('loan_term')} = 360 THEN '30yr'
                 WHEN {num('loan_term')} < 360 THEN 'shorter'
                 WHEN {num('loan_term')} > 360 THEN 'longer'
                 ELSE 'unknown' END                 AS term_bucket,
            -- automated underwriting system the lender ran (rare ones pooled into 'other')
            CASE {code('aus-1')} WHEN 1 THEN 'DU' WHEN 2 THEN 'LPA' WHEN 6 THEN 'none'
                 WHEN 7 THEN 'internal' ELSE 'other' END AS aus,
            CASE {code('submission_of_application')} WHEN 1 THEN 'direct' WHEN 2 THEN 'indirect'
                 ELSE 'unknown' END                 AS channel,

            -- finances
            {num('income')}                         AS income_k,       -- thousands of dollars
            {num('property_value')}                 AS property_value,
            {num('loan_to_value_ratio')}            AS ltv,
            debt_to_income_ratio                    AS dti_raw,
            CASE
                WHEN debt_to_income_ratio = '<20%'     THEN '<20%'
                WHEN debt_to_income_ratio = '20%-<30%' THEN '20-<30%'
                WHEN debt_to_income_ratio = '30%-<36%' THEN '30-<36%'
                WHEN TRY_CAST(debt_to_income_ratio AS INTEGER) BETWEEN 36 AND 42 THEN '36-<43%'
                WHEN TRY_CAST(debt_to_income_ratio AS INTEGER) BETWEEN 43 AND 49 THEN '43-<50%'
                WHEN debt_to_income_ratio = '50%-60%'  THEN '50-60%'
                WHEN debt_to_income_ratio = '>60%'     THEN '>60%'
            END                                     AS dti_bin         -- NULL for NA / Exempt
        FROM raw_lar
    """)

    # ------------------------------------------------------------ census_tracts
    # Keyed by (year, census_tract): 2019 uses 2010 tract boundaries, 2022+ uses 2020 ones.
    con.execute(f"""
        CREATE OR REPLACE TABLE census_tracts AS
        SELECT {code('activity_year')}                         AS year,
               census_tract,
               any_value(state_code)                           AS state,
               any_value(county_code)                          AS county_code,
               max({num('tract_population')})                  AS tract_population,
               max({num('tract_minority_population_percent')}) AS tract_minority_pct,
               max({num('tract_to_msa_income_percentage')})    AS tract_income_pct,
               max({num('ffiec_msa_md_median_family_income')}) AS msa_median_income,
               max({num('tract_owner_occupied_units')})        AS owner_occupied_units,
               max({num('tract_median_age_of_housing_units')}) AS median_housing_age
        FROM raw_lar
        WHERE census_tract IS NOT NULL AND census_tract <> 'NA'
        GROUP BY 1, 2
    """)

    # ------------------------------------------------------------ lenders
    names = []
    for path in sorted(cfg.RAW.glob("filers_*.json")):
        for inst in json.loads(path.read_text()).get("institutions", []):
            names.append((inst["lei"], inst["name"]))
    lender_names = pd.DataFrame(names, columns=["lei", "name"]).drop_duplicates("lei")  # noqa: F841
    con.execute("""
        CREATE OR REPLACE TABLE lenders AS
        SELECT a.lei, any_value(n.name) AS name, count(*) AS n_applications
        FROM applications a LEFT JOIN lender_names n USING (lei)
        GROUP BY a.lei
    """)

    # ------------------------------------------------------------ sample funnel
    print("Filtering to the analysis sample ...")
    funnel, where = [], "TRUE"
    prev = con.execute("SELECT count(*) FROM applications").fetchone()[0]
    funnel.append(("All downloaded records", prev, 0))
    for label, cond in cfg.SAMPLE_FILTERS + cfg.COMPLETE_CASE:
        where = f"{where} AND ({cond})"
        n = con.execute(f"""
            SELECT count(*) FROM applications a
            LEFT JOIN census_tracts t USING (year, census_tract) WHERE {where}
        """).fetchone()[0]
        funnel.append((label, n, prev - n))
        prev = n
    funnel_df = pd.DataFrame(funnel, columns=["step", "rows_remaining", "rows_dropped"])
    con.execute("CREATE OR REPLACE TABLE sample_funnel AS SELECT * FROM funnel_df")

    scope = " AND ".join(f"({c})" for _, c in cfg.SAMPLE_FILTERS)
    complete = " AND ".join(f"({c})" for _, c in cfg.COMPLETE_CASE)

    # Top lenders by volume in the training years (never look at the test year for this).
    train_years = ", ".join(map(str, cfg.TRAIN_YEARS))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE top_lenders AS
        SELECT lei FROM applications
        WHERE {scope} AND year IN ({train_years})
        GROUP BY lei ORDER BY count(*) DESC LIMIT {cfg.TOP_N_LENDERS}
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE model_sample AS
        SELECT a.app_id, a.year, a.state, a.census_tract, a.lei,
               CASE WHEN a.lei IN (SELECT lei FROM top_lenders) THEN a.lei ELSE 'OTHER' END AS lender_bucket,
               a.denied, a.race_group, a.derived_sex, a.age_bin, a.co_applicant,
               a.dti_bin, a.ltv,
               ln(a.income_k * 1000)   AS log_income,
               ln(a.loan_amount)       AS log_loan_amount,
               ln(a.property_value)    AS log_property_value,
               a.income_k, a.loan_amount, a.property_value,
               a.term_bucket, a.conforming, a.preapproval_requested, a.aus, a.channel,
               t.tract_minority_pct, t.tract_income_pct, ln(NULLIF(t.msa_median_income, 0)) AS log_msa_income
        FROM applications a
        LEFT JOIN census_tracts t USING (year, census_tract)
        WHERE {scope} AND {complete}
    """)

    # ------------------------------------------------------------ report tables
    funnel_df.to_csv(cfg.OUTPUTS / "sample_funnel.csv", index=False)

    con.execute("""
        SELECT activity_year AS year, state_code AS state, count(*) AS raw_rows,
               count(*) - count(DISTINCT hash(raw_lar)) AS exact_duplicate_rows
        FROM raw_lar GROUP BY 1, 2 ORDER BY 1, 2
    """).df().to_csv(cfg.OUTPUTS / "raw_row_counts.csv", index=False)

    # Missing data among in-scope applications, BEFORE the complete-case drop.
    con.execute(f"""
        SELECT a.year, a.race_group, count(*) AS n,
               round(100 * avg((a.dti_bin IS NULL)::INT), 2)                   AS pct_missing_dti,
               round(100 * avg((a.ltv IS NULL)::INT), 2)                       AS pct_missing_ltv,
               round(100 * avg((a.income_k IS NULL OR a.income_k <= 0)::INT), 2) AS pct_missing_income,
               round(100 * avg((a.property_value IS NULL)::INT), 2)            AS pct_missing_property_value,
               round(100 * avg((NOT coalesce({complete}, FALSE))::INT), 2)     AS pct_dropped_complete_case,
               round(100 * avg(a.denied), 2)                                   AS denial_rate_before_drop
        FROM applications a LEFT JOIN census_tracts t USING (year, census_tract)
        WHERE {scope}
        GROUP BY 1, 2 ORDER BY 1, 2
    """).df().to_csv(cfg.OUTPUTS / "missingness_by_group.csv", index=False)

    con.execute("""
        SELECT year, race_group, count(*) AS n, round(100 * avg(denied), 2) AS denial_rate,
               round(median(income_k), 0) AS median_income_k,
               round(median(loan_amount), 0) AS median_loan_amount,
               round(median(ltv), 1) AS median_ltv
        FROM model_sample GROUP BY 1, 2 ORDER BY 1, 2
    """).df().to_csv(cfg.OUTPUTS / "sample_summary_by_group.csv", index=False)

    # ------------------------------------------------------------ print a summary
    print("\nSample funnel:")
    print(funnel_df.to_string(index=False))
    print("\nTables in", cfg.DB_PATH.name)
    for (name,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE NOT temporary ORDER BY 1").fetchall():
        n = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        print(f"  {name:<16} {n:>12,} rows")
    print("\nmodel_sample by year:")
    print(con.execute("""
        SELECT year, count(*) AS n, round(100 * avg(denied), 2) AS denial_rate_pct
        FROM model_sample GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
