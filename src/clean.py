"""
Clean the USDA GA4 export into a tidy page-day-country-device table.

Input : USDA__Dataset_Raw.xlsx (one sheet per page; device blocks side by side)
Output: data/usda_clean.csv   one row per page x date x country x device (sessions > 0)
        data/usda_totals.csv  the export's own "Totals" block, kept for reconciliation

Decisions
- Disaster Resources sheet is excluded (instructor confirmed it is out of scope).
- The export has Month and Day but no year. The window is 2025-09-08 to 2026-09-08,
  so Sep-Dec -> 2025, Jan-Aug -> 2026, and September is split by day:
  day >= 8 -> 2025, day < 8 -> 2026 (Sep 8 is assigned to 2025).
- Ratio metrics (views per session, average duration, bounce rate) are converted to
  totals (views, duration seconds, bounces) so they can be summed and re-divided.
"""
import sys
import openpyxl
import pandas as pd

SHEETS = {
    "Homepage": "Homepage",
    "Radio Page": "Radio",
    "Press Release Page": "Press Releases",
    "Product of USA Page": "Product of USA",
    "Grants and Loans Page": "Grants and Loans",
    "Veterans": "Veterans",
}
METRICS = ["active_users", "total_users", "returning_users", "sessions", "engaged_sessions",
           "views_per_session", "avg_session_duration", "bounce_rate", "event_count", "exits"]
HEADER_ROW, METRIC_ROW, FIRST_DATA_ROW = 6, 7, 9   # 0-based row positions in each sheet


def year_for(month, day):
    if month >= 10:
        return 2025
    if month == 9:
        return 2025 if day >= 8 else 2026
    return 2026


def read_sheet(ws, page):
    rows = list(ws.iter_rows(values_only=True))
    dev_row = rows[HEADER_ROW]
    # locate device blocks (each block = 10 metric columns)
    blocks = {}
    for j in range(5, len(dev_row)):
        name = dev_row[j]
        if name is not None and (j == 5 or dev_row[j - 1] != name):
            blocks[str(name).strip().lower()] = j
    records, totals = [], []
    for r in rows[FIRST_DATA_ROW:]:
        if not r or r[0] is None:
            continue
        title, month, day, country, path = r[:5]
        month, day = int(month), int(day)
        date = pd.Timestamp(year_for(month, day), month, day)
        for dev, start in blocks.items():
            vals = list(r[start:start + 10])
            vals = [0.0 if v is None else float(v) for v in vals]
            rec = dict(page=page, date=date, country=country, title=title, path=path,
                       device=dev, **dict(zip(METRICS, vals)))
            (totals if dev == "totals" else records).append(rec)
    return records, totals


def main(xlsx, out_dir):
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    recs, tots = [], []
    for sheet, page in SHEETS.items():
        r, t = read_sheet(wb[sheet], page)
        recs += r
        tots += t
    df = pd.DataFrame(recs)
    df = df[df.sessions > 0].copy()
    # ratio metrics -> additive totals
    df["views"] = df.views_per_session * df.sessions
    df["duration_sec"] = df.avg_session_duration * df.sessions
    df["bounces"] = df.bounce_rate * df.sessions
    df = df.drop(columns=["views_per_session", "avg_session_duration", "bounce_rate"])
    df["is_us"] = (df.country == "United States").astype(int)
    df.to_csv(f"{out_dir}/usda_clean.csv", index=False)
    pd.DataFrame(tots).to_csv(f"{out_dir}/usda_totals.csv", index=False)
    print(f"clean rows: {len(df):,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
