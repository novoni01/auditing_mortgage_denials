"""Downloads, for every state and year in config.py:
  * hmda_<STATE>_<YEAR>.csv     every HMDA application record for that state-year
  * filers_<STATE>_<YEAR>.json  lender names (the CSV only has the lender's LEI code)
plus mortgage30us.csv, the weekly 30-year fixed mortgage rate from FRED.
"""
import sys,time,requests

import config as cfg


def download(url, dest, params=None):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have   {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    attempt = 1
    while attempt <= 3:
        try:
            with requests.get(url, params=params, stream=True, timeout=(30, 600)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    chunks = r.iter_content(chunk_size=1 << 20)
                    chunk = next(chunks, None)
                    while chunk is not None:
                        f.write(chunk)
                        chunk = next(chunks, None)
            tmp.rename(dest)
            print(f"  saved  {dest.name}  ({dest.stat().st_size / 1e6:,.1f} MB)")
            return
        except requests.RequestException as e:
            print(f"  attempt {attempt} failed for {dest.name}: {e}")
            time.sleep(5 * attempt)
        attempt += 1
    sys.exit(f"Could not download {dest.name}. Check your connection and re-run.")


def main():
    print("HMDA loan-level data (FFIEC Data Browser)")
    years = list(cfg.YEARS)
    states = list(cfg.STATES)
    y = 0
    while y < len(years):
        year = years[y]
        s = 0
        while s < len(states):
            state = states[s]
            q = {"states": state, "years": year}
            download(cfg.HMDA_CSV_URL, cfg.RAW / f"hmda_{state}_{year}.csv", q)
            download(cfg.HMDA_FILERS_URL, cfg.RAW / f"filers_{state}_{year}.json", q)
            s += 1
        y += 1

    print("30-year fixed mortgage rate (FRED series MORTGAGE30US)")
    download(cfg.FRED_CSV_URL, cfg.RAW / "mortgage30us.csv")

    print("\nRow counts (write these down for the Data section of the report):")
    paths = sorted(cfg.RAW.glob("hmda_*.csv"))
    i = 0
    while i < len(paths):
        path = paths[i]
        with open(path, "rb") as f:
            rows = -1  # start at -1 so the header line isn't counted
            line = f.readline()
            while line:
                rows += 1
                line = f.readline()
        print(f"  {path.name}: {rows:,} rows")
        i += 1


if __name__ == "__main__":
    main()