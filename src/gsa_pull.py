"""
Pull USDA-wide web analytics from the GSA Digital Analytics Program (DAP) API.

What it does
------------
Downloads daily records for the Department of Agriculture (API agency name:
"agriculture") from the GA4-based v2 API and saves one CSV per report.

Reports pulled (each row is one day x one category):
  device         -> visits by device category
  traffic-source -> visits by referral source and channel group
  site           -> visits by USDA domain (e.g. usda.gov, fs.usda.gov)
  os             -> visits by operating system
  browser        -> visits by browser

Setup
-----
1. Get a free API key at https://api.data.gov/signup/ (arrives by email).
   DEMO_KEY also works but is heavily rate-limited (tens of requests per hour),
   so the large reports may not finish with it.
2. Run:   GSA_API_KEY=your_key python gsa_pull.py
   (Windows PowerShell:  $env:GSA_API_KEY="your_key"; python gsa_pull.py)

Output: ./gsa_data/<report>.csv   (Python 3.8+, standard library only)
"""

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request

API_BASE = "https://api.gsa.gov/analytics/dap/v2/agencies/agriculture/reports"
REPORTS = ["device", "traffic-source", "site", "os", "browser"]
START_DATE = "2025-09-08"   # same window as the USDA Excel export
END_DATE = "2026-09-08"
PAGE_SIZE = 10000           # API maximum per request
OUT_DIR = "gsa_data"
API_KEY = os.environ.get("GSA_API_KEY", "DEMO_KEY")


def fetch_json(url, key, retries=5):
    """GET a URL with the API key header; retry on rate limits and server errors."""
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"x-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = 30 * attempt
                print(f"  HTTP {err.code}; waiting {wait}s before retry {attempt}/{retries - 1}")
                time.sleep(wait)
                continue
            raise
    return []


def pull_report(report, key):
    """Download every page of one report and return a list of records."""
    rows, page = [], 1
    while True:
        url = (f"{API_BASE}/{report}/data?limit={PAGE_SIZE}&page={page}"
               f"&after={START_DATE}&before={END_DATE}")
        batch = fetch_json(url, key)
        if not batch:
            break
        rows.extend(batch)
        print(f"  {report}: page {page}, {len(batch)} rows (total {len(rows)})")
        if len(batch) < PAGE_SIZE:
            break
        page += 1
        time.sleep(1)  # be polite to the API
    return rows


def save_csv(rows, path):
    """Write records to CSV using the union of all keys as columns."""
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if API_KEY == "DEMO_KEY":
        print("Using DEMO_KEY (heavily rate-limited). Set GSA_API_KEY for a full pull.")
    os.makedirs(OUT_DIR, exist_ok=True)
    for report in REPORTS:
        print(f"Pulling {report} ...")
        try:
            rows = pull_report(report, API_KEY)
        except Exception as exc:  # keep going so one failure does not lose the others
            print(f"  FAILED {report}: {exc}")
            continue
        path = os.path.join(OUT_DIR, f"{report}.csv")
        save_csv(rows, path)
        print(f"  saved {len(rows)} rows -> {path}")
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
