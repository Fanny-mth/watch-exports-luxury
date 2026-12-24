"""Project-wide settings: paths, tickers, markets and evaluation choices.

Every notebook imports its settings from here, so a choice (for example the
publication lag or the size of the first training window) is changed in one
place only.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"              # downloaded files, not committed
DATA_PROCESSED = ROOT / "data" / "processed"  # model-ready data, not committed
EXPORTS_FILE = ROOT / "data" / "exports" / "watch_exports_by_market.csv"
PRICES_FILE = DATA_RAW / "prices_daily.csv"
DATASET_FILE = DATA_PROCESSED / "model_dataset.csv"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

# --------------------------------------------------------------------------
# Sample period
# --------------------------------------------------------------------------
DOWNLOAD_START = "2002-01-01"   # extra years so that 12-month growth rates exist
SAMPLE_START = "2005-01-31"     # first month used in the models (see paper, Section 5)

# --------------------------------------------------------------------------
# Luxury groups: Yahoo Finance ticker -> (name, exposure to Swiss watches)
# --------------------------------------------------------------------------
STOCKS = {
    "UHR.SW": ("Swatch Group", "High"),
    "CFR.SW": ("Richemont", "High"),
    "MC.PA": ("LVMH", "Medium"),
    "RMS.PA": ("Hermès", "Medium"),
    "KER.PA": ("Kering", "Medium"),
    "BRBY.L": ("Burberry", "None"),
    "MONC.MI": ("Moncler", "None"),
    "1913.HK": ("Prada", "None"),
}
STOCK_NAMES = {t: v[0] for t, v in STOCKS.items()}
EXPOSURE = {v[0]: v[1] for v in STOCKS.values()}

# Initial public offerings inside the sample: prices before these dates are
# ignored (Yahoo Finance shows some pre-listing quotes for Prada).
LISTING_DATES = {"MONC.MI": "2013-12-16", "1913.HK": "2011-06-24"}

# Controls
FX_TICKERS = {"EURUSD=X": "fx_usd", "EURCNY=X": "fx_cny", "EURCHF=X": "fx_chf"}
# STOXX Europe 600 first; Euro Stoxx 50 only fills months where the first is missing
MARKET_TICKERS = ["^STOXX", "^STOXX50E"]

# --------------------------------------------------------------------------
# Swiss customs data (Federal Office for Customs and Border Security, FOCBS)
# --------------------------------------------------------------------------
# Data set "Goods: Foreign trade by tariff number / country" (BAZG_TARIFNR_LAND),
# monthly since 1988, updated every month. English export file (~660 MB zipped).
CUSTOMS_DATASET_PAGE = "https://opendata.swiss/en/dataset/waren-aussenhandel-nach-tarifnummer-land"
CUSTOMS_URL = "https://ocean.nivel.bazg.admin.ch/open-data-reports/TN8_EXP_en/TN8_EXP_en.zip"
HS_PREFIXES = ("9101", "9102")   # wrist-watches and other watches

# Destination markets kept as separate predictors (ISO alpha-2 code -> label).
MARKETS = {
    "US": "United States",
    "CN": "China",
    "HK": "Hong Kong",
    "JP": "Japan",
    "GB": "United Kingdom",
    "SG": "Singapore",
    "AE": "United Arab Emirates",
    "DE": "Germany",
    "FR": "France",
    "IT": "Italy",
}
# Country names as they may appear in the customs file (German, French, English).
MARKET_ALIASES = {
    "US": ["vereinigte staaten", "united states", "etats-unis", "usa"],
    "CN": ["china", "chine"],
    "HK": ["hongkong", "hong kong", "hong-kong"],
    "JP": ["japan", "japon"],
    "GB": ["vereinigtes konigreich", "united kingdom", "royaume-uni", "grossbritannien"],
    "SG": ["singapur", "singapore", "singapour"],
    "AE": ["vereinigte arabische emirate", "united arab emirates", "emirats arabes unis"],
    "DE": ["deutschland", "germany", "allemagne"],
    "FR": ["frankreich", "france"],
    "IT": ["italien", "italy", "italie"],
}

# --------------------------------------------------------------------------
# Feature timing (see paper, Section 4)
# --------------------------------------------------------------------------
PUBLICATION_LAG = 1      # exports of month m are only known at the end of month m+1
GROWTH_WINDOW = 3        # year-on-year growth of 3-month export sums (smooths Chinese New Year)
EXPORT_LAGS = (0, 3)     # extra lags after the publication lag: latest quarter and the one before

# --------------------------------------------------------------------------
# Walk-forward evaluation
# --------------------------------------------------------------------------
INITIAL_TRAIN = 96       # first training window: 8 years of months
REFIT_EVERY = 12         # models are re-estimated once a year
INNER_SPLITS = 5         # time-series folds used to tune penalties inside each window
RANDOM_STATE = 42
