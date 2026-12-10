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
