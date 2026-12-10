from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"          
PROCESSED = ROOT / "data" / "processed"  
FIGURES = ROOT / "figures"              
OUTPUTS = ROOT / "outputs"             
DB_PATH = ROOT / "data" / "hmda.duckdb" 

for _p in (RAW, PROCESSED, FIGURES, OUTPUTS): _p.mkdir(parents=True, exist_ok=True)

#SCOPE
STATES = ["NY", "NJ"]
YEARS = [2019, 2022, 2023, 2024, 2025]
TRAIN_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025
RANDOM_STATE = 439

HMDA_CSV_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
HMDA_FILERS_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/filers"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US"

#SAMPLE
SAMPLE_FILTERS = [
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

COMPLETE_CASE = [
    ("Has debt-to-income ratio", "dti_bin IS NOT NULL"),
    ("Has valid loan-to-value (0-150%)", "ltv IS NOT NULL AND ltv > 0 AND ltv <= 150"),
    ("Has positive income", "income_k IS NOT NULL AND income_k > 0"),
    ("Has property value and loan amount", "property_value > 0 AND loan_amount > 0"),
    ("Has loan term and applicant age", "term_bucket <> 'unknown' AND age_bin <> 'unknown'"),
    ("Has census tract data", "tract_minority_pct IS NOT NULL AND tract_income_pct IS NOT NULL AND tract_income_pct > 0"),
]

TOP_N_LENDERS = 25

#LEAKAGE
POST_DECISION_FIELDS = [
    "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs",
    "total_points_and_fees", "origination_charges", "discount_points",
    "lender_credits", "purchaser_type",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
]

#GROUPS
GROUPS = ["White", "Black", "Hispanic", "Asian"]   
REFERENCE_GROUP = "White"
GROUP_COLORS = {"White": "#257de0", "Black": "#f47230", "Hispanic": "#00b894", "Asian": "#6a4ce2"}
GROUP_MARKERS = {"White": "o", "Black": "s", "Hispanic": "^", "Asian": "D"}
DTI_ORDER = ["<20%", "20-<30%", "30-<36%", "36-<43%", "43-<50%", "50-60%", ">60%"]
