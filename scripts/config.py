"""Shared settings for every script. Change things here, not inside the scripts.

Every path is built from the repo root, so the scripts work no matter which
folder you run them from.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"              # downloads, never edited by hand
PROCESSED = ROOT / "data" / "processed"  # model predictions etc.
FIGURES = ROOT / "figures"               # PNGs for the reports
OUTPUTS = ROOT / "outputs"               # CSV tables for the reports
DB_PATH = ROOT / "data" / "hmda.duckdb"  # the one DuckDB file

for _p in (RAW, PROCESSED, FIGURES, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- scope
STATES = ["NY", "NJ"]
YEARS = [2019, 2022, 2023, 2024, 2025]
TRAIN_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025
RANDOM_STATE = 439

# ---------------------------------------------------------------- data links
HMDA_CSV_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
HMDA_FILERS_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/filers"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US"

# ---------------------------------------------------------------- sample
# Which applications count as "a comparable mortgage decision".
# Each entry is (label for the funnel table, SQL condition on `applications`).
# They are applied in order and the row count after each one is saved,
# so the report can show exactly what was dropped and why.
SAMPLE_FILTERS = [
    # 7 and 8 are the outcomes of preapproval requests. They must be kept: a lender
    # codes a denied preapproval as 7, never 3, so dropping them would make every
    # preapproval application in the sample look approved (a hidden leak).
    ("Lender made a decision (approved or denied, including preapproval requests)",
     "action_taken IN (1, 2, 3, 7, 8)"),
    ("Home purchase", "loan_purpose = 1"),
    ("Conventional loan (not FHA/VA/USDA)", "loan_type = 1"),
    ("First lien", "lien_status = 1"),
    ("Owner-occupied principal residence", "occupancy_type = 1"),
    ("1-4 unit, site-built home", "total_units IN ('1','2','3','4') AND construction_method = 1"),
    ("Not business purpose, not open-end, not reverse",
     "business_purpose = 2 AND open_end = 2 AND reverse_mortgage = 2"),
]
# Rows that pass the filters above but are missing a control variable are
# dropped last (complete-case analysis). Counts are saved per race group.
COMPLETE_CASE = [
    ("Has debt-to-income ratio", "dti_bin IS NOT NULL"),
    ("Has valid loan-to-value (0-150%)", "ltv IS NOT NULL AND ltv > 0 AND ltv <= 150"),
    ("Has positive income", "income_k IS NOT NULL AND income_k > 0"),
    ("Has property value and loan amount", "property_value > 0 AND loan_amount > 0"),
    ("Has loan term and applicant age", "term_bucket <> 'unknown' AND age_bin <> 'unknown'"),
    ("Has census tract data", "tract_minority_pct IS NOT NULL AND tract_income_pct IS NOT NULL AND tract_income_pct > 0"),
]

# Lenders with fewer applications than the top N (in the training years)
# are pooled into one "OTHER" bucket for the lender control.
TOP_N_LENDERS = 25

# ---------------------------------------------------------------- leakage
# Fields that are only known AFTER the decision, or that record the decision
# itself. They must never be model inputs. 02_build_db.py leaves them out of
# the `applications` table entirely so they cannot leak by accident.
POST_DECISION_FIELDS = [
    "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs",
    "total_points_and_fees", "origination_charges", "discount_points",
    "lender_credits", "purchaser_type",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
]

# ---------------------------------------------------------------- groups
GROUPS = ["White", "Black", "Hispanic", "Asian"]   # the four that get headline numbers
REFERENCE_GROUP = "White"
GROUP_COLORS = {"White": "#257de0", "Black": "#f47230", "Hispanic": "#00b894", "Asian": "#6a4ce2"}
GROUP_MARKERS = {"White": "o", "Black": "s", "Hispanic": "^", "Asian": "D"}
DTI_ORDER = ["<20%", "20-<30%", "30-<36%", "36-<43%", "43-<50%", "50-60%", ">60%"]
