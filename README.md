# Auditing Mortgage Denials

## RUN MY PROJECT !

- pip install -r requirements.txt
- python main.py

## key python files

download data into data/raw:
    python scripts/data.py

build into data/hmda.duckdb:
    python scripts/db.py     

exploratory data analysis tables and necessary figures:
    python scripts/analysis.py        

by group and year, has the adjusted odds of denial:
    python scripts/odds.py  

ml models and baseline model which trains on 2022-2024 and tests on 2025:
    python scripts/model.py       

the cost of closing false-positive gaps:
    python scripts/audit.py    

statistical tests, tuning, feature ablation, error analysis and sensitivity checks: 
    python scripts/exp.py

## NOTES:
    all figures are written to `figures/`
    all tables are written to `outputs/`
    `scripts/config.py` holds all states, years and sample rules

## data info

- HMDA loan-level data: 
    https://ffiec.cfpb.gov/data-browser/

- HMDA field definitions: 
    https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields

- 30-year fixed mortgage rate: 
    https://fred.stlouisfed.org/series/MORTGAGE30US

## general: what you need
- Python 3.10 or newer
- internet connection: step 1 downloads about 1.6 GB of public data into data/raw
- about 3 GB of free disk space
- run time: about 8 minutes after the download