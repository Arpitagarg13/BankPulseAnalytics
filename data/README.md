# Data snapshot

Run `python fetch_data.py` from the repository root. It writes `prices.csv` and `volume.csv` here.
Commit them so the app can fall back to this snapshot if Yahoo Finance is unavailable.

Optional: add `fundamentals.csv` (your Bloomberg bank data: Bank, Fiscal Year, ROA, ROE, NIM, GNPA, NNPA, CRAR …)
to show it on the Bank Overview page.
