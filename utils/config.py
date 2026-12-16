"""
Central configuration for the BankPulse app.
Edit the branding block below (app name, group, mentor) — every page reads from here.
"""

# ----------------------------------------------------------------------------
# BRANDING  (shown on every page)
# ----------------------------------------------------------------------------
APP_NAME = "BankPulse Analytics"
APP_TAGLINE = "Banking Stocks Reliability in Trading — Application of Analytics"
UNIVERSITY = "SVKM's NMIMS University"
SCHOOL = "School of Business Management (SBM), NMIMS Bengaluru"
COURSE = "Financial Analytics — MBA, Trimester V"
GROUP_NAME = "Group 10"
MENTOR = "Dr. Neha Chhabra Roy"          # <-- confirm / edit mentor name
GROUP_MEMBERS = [
    ("G002", "Aarushi Chand"),
    ("G038", "Preethi Jain"),
    ("G012", "Arpita Garg"),
    ("G054", "Sunayana K"),
    ("G021", "Gayathri Prakash"),
]
GITHUB_URL = "https://github.com/<your-username>/bankpulse-analytics"   # <-- edit after creating repo

# ----------------------------------------------------------------------------
# BANKS  (Yahoo Finance NSE tickers)
# ----------------------------------------------------------------------------
BANKS = {
    "BANDHANBNK.NS": "Bandhan Bank",       # assigned bank
    "ICICIBANK.NS": "ICICI Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "AXISBANK.NS": "Axis Bank",
}
ASSIGNED_BANK = "BANDHANBNK.NS"

# Economic / market factors used in the ARDL model (daily, Yahoo Finance)
FACTORS = {
    "^NSEI": "Nifty 50",
    "^NSEBANK": "Nifty Bank",
    "INR=X": "USD/INR",
    "BZ=F": "Brent Crude",
    "^INDIAVIX": "India VIX",
}
MARKET_INDEX = "^NSEI"

# ----------------------------------------------------------------------------
# ANALYSIS SETTINGS
# ----------------------------------------------------------------------------
START_DATE = "2021-01-01"        # brief: daily data from January 2021 to present
TRADING_DAYS = 252
RISK_FREE = 0.065                # annual risk-free rate (approx. 91-day T-bill) — editable in app
WINDOWS = {"1 Year": 1, "5 Years": 5, "Full sample (Jan-2021 →)": None}

# Market / economic events for event analysis (date, label)
EVENTS = [
    ("2022-02-24", "Russia–Ukraine war begins"),
    ("2022-05-04", "RBI off-cycle repo hike (+40 bp)"),
    ("2023-03-10", "SVB collapse (US banking stress)"),
    ("2024-06-04", "Lok Sabha election results"),
    ("2025-02-07", "RBI first repo cut of the cycle"),
    ("2025-06-06", "RBI 50 bp repo cut"),
]
