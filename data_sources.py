"""Obtaining the raw data: stock prices and FX (Yahoo Finance) and Swiss customs exports.

Nothing here is run on import. Notebook 01 calls these functions.
"""
from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd
import requests

from . import config as cfg


# ==========================================================================
# 1. Prices (stocks, market index, exchange rates)
# ==========================================================================
def download_prices(start: str = cfg.DOWNLOAD_START, end: str | None = None) -> pd.DataFrame:
    """Daily adjusted closing prices for the stocks, the market indices and the FX rates."""
    import yfinance as yf

    tickers = list(cfg.STOCKS) + cfg.MARKET_TICKERS + list(cfg.FX_TICKERS)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.reindex(columns=tickers)
    missing = [t for t in tickers if prices[t].dropna().empty]
    if missing:
        print("WARNING: no data returned for", missing)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    return prices


# ==========================================================================
# 2. Swiss customs file
# ==========================================================================
def find_customs_url() -> str:
    """Look up the current download link of the monthly export file on opendata.swiss."""
    try:
        r = requests.get(cfg.CKAN_API, params={"id": cfg.CUSTOMS_DATASET_ID}, timeout=30)
        r.raise_for_status()
        resources = r.json()["result"]["resources"]
        for res in resources:
            url = res.get("url") or res.get("download_url") or ""
            if "EXP" in url.upper() and url.lower().endswith((".zip", ".csv")):
                return url
    except Exception as exc:  # network error or changed API: fall back to the known link
        print("Could not query opendata.swiss:", exc)
    return cfg.CUSTOMS_FALLBACK_URL


def download_file(url: str, dest: Path, chunk: int = 2**20) -> Path:
    """Stream a (large) file to disk and show progress in MB."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        done = 0
        with open(dest, "wb") as f:
            for block in r.iter_content(chunk_size=chunk):
                f.write(block)
                done += len(block)
                if done % (50 * chunk) < chunk:
                    print(f"  {done / 2**20:,.0f} MB", end="\r")
    print(f"Saved {dest.name} ({dest.stat().st_size / 2**20:,.0f} MB)")
    return dest


# ---------------- reading the customs file ----------------
def _norm(text: str) -> str:
    """Lower case, no accents, single spaces: 'Vereinigtes Königreich' -> 'vereinigtes konigreich'."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text.lower()).strip()


def _tokens(col: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", _norm(col))) - {""}


def detect_columns(columns: list[str]) -> dict[str, str | None]:
    """Guess which column holds the tariff number, country, period and value.

    The guess is printed in notebook 01. If it is wrong, pass the right names
    explicitly with ``extract_watch_exports(..., columns={...})``.
    """
    def pick(test):
        hits = [c for c in columns if test(c)]
        return hits[0] if hits else None

    found = {
        "tariff": pick(lambda c: _tokens(c) & {"tn", "tn8", "tarifnummer", "tariff", "hs",
                                              "tarif", "tarifnr", "nummer", "number"}
                       or "tarif" in _norm(c)),
        "country": pick(lambda c: _tokens(c) & {"land", "country", "pays", "partner",
                                               "landcode", "iso", "iso2"}
                        or "land" in _norm(c) or "country" in _norm(c)),
        "year": pick(lambda c: _tokens(c) & {"jahr", "year", "annee"}),
        "month": pick(lambda c: _tokens(c) & {"monat", "month", "mois"}),
        "period": pick(lambda c: _tokens(c) & {"periode", "period", "datum", "date"}),
        "value": pick(lambda c: (_tokens(c) & {"wert", "value", "valeur", "chf", "betrag"}
                                 or "wert" in _norm(c) or "value" in _norm(c))
                      and "gewicht" not in _norm(c) and "weight" not in _norm(c)),
        "direction": pick(lambda c: _tokens(c) & {"verkehrsrichtung", "richtung", "direction",
                                                 "flow", "verkehr", "trafic"}),
    }
    return found


def _open_text(path: Path):
    """Yield (name, opener) for a .csv file or for every .csv inside a .zip.

    ``opener()`` returns a fresh binary stream, so a file can be read twice
    (once for its header, once in chunks) without ever loading it whole.
    """
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        members = [m for m in zf.namelist() if m.lower().endswith((".csv", ".txt"))]
        for m in members:
            yield m, (lambda m=m: zf.open(m))
    else:
        yield path.name, (lambda: open(path, "rb"))


def _sniff(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    sep = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,\t|").delimiter
    return enc, sep


def preview_customs_file(path: Path, n: int = 5) -> pd.DataFrame:
    """First rows of the file, read as text. Used to check the column guess."""
    name, opener = next(_open_text(Path(path)))
    with opener() as stream:
        head = stream.read(200_000)
    enc, sep = _sniff(head)
    df = pd.read_csv(io.BytesIO(head), sep=sep, encoding=enc, dtype=str, nrows=n)
    print(f"File: {name} | encoding={enc} | separator={sep!r}")
    return df


def extract_watch_exports(path: Path, columns: dict | None = None,
                          chunksize: int = 500_000) -> pd.DataFrame:
    """Read the large customs file in chunks and keep only watches (HS 9101 and 9102).

    Returns one row per month and destination country with the export value in CHF.
    """
    out = []
    for name, opener in _open_text(Path(path)):
        with opener() as stream:
            head = stream.read(200_000)
        enc, sep = _sniff(head)
        header = pd.read_csv(io.BytesIO(head), sep=sep, encoding=enc, nrows=0).columns.tolist()
        cols = detect_columns(header) if columns is None else columns
        need = ["tariff", "country", "value"]
        if any(cols.get(k) is None for k in need) or not (cols.get("period") or cols.get("year")):
            raise ValueError(
                f"Could not recognise the columns of {name}: {header}. "
                "Pass them with columns={'tariff':..., 'country':..., 'year':..., "
                "'month':..., 'value':...}"
            )
        print(f"{name}: using columns {cols}")
        usecols = list(dict.fromkeys(c for c in cols.values() if c))
        stream = opener()
        reader = pd.read_csv(stream, sep=sep, encoding=enc, dtype=str,
                             usecols=usecols, chunksize=chunksize)
        for chunk in reader:
            tn = chunk[cols["tariff"]].str.replace(r"\D", "", regex=True)
            chunk = chunk[tn.str.startswith(cfg.HS_PREFIXES)]
            if cols.get("direction"):
                d = chunk[cols["direction"]].map(_norm)
                exports = d.str.contains("exp") | d.str.contains("ausfuhr") | d.isin(["2", "e"])
                if exports.any():
                    chunk = chunk[exports]
            if chunk.empty:
                continue
            out.append(_to_long(chunk, cols))
        stream.close()
    if not out:
        raise ValueError("No watch exports (HS 9101/9102) found in the file.")
    long = pd.concat(out, ignore_index=True)
    return long.groupby(["date", "country"], as_index=False)["value_chf"].sum()


def _to_long(chunk: pd.DataFrame, cols: dict) -> pd.DataFrame:
    if cols.get("year") and cols.get("month"):
        y = pd.to_numeric(chunk[cols["year"]], errors="coerce")
        m = pd.to_numeric(chunk[cols["month"]], errors="coerce")
        date = pd.to_datetime(dict(year=y, month=m, day=1), errors="coerce")
    else:
        p = chunk[cols["period"]].astype(str).str.replace(r"\D", "", regex=True).str[:6]
        date = pd.to_datetime(p, format="%Y%m", errors="coerce")
    value = pd.to_numeric(chunk[cols["value"]].str.replace("'", "").str.replace(",", "."),
                          errors="coerce")
    df = pd.DataFrame({"date": date + pd.offsets.MonthEnd(0),
                       "country": chunk[cols["country"]].astype(str).str.strip(),
                       "value_chf": value})
    return df.dropna(subset=["date", "value_chf"])


def to_market_panel(long: pd.DataFrame) -> pd.DataFrame:
    """Monthly exports (CHF) for each market in config.MARKETS, plus the world total.

    Countries are matched by ISO code if the file uses codes, by name otherwise.
    """
    codes = long["country"].str.upper()
    by_code = codes.isin(cfg.MARKETS).mean() > 0
    if by_code:
        market = codes.where(codes.isin(cfg.MARKETS))
    else:
        names = long["country"].map(_norm)
        lookup = {alias: code for code, aliases in cfg.MARKET_ALIASES.items() for alias in aliases}
        market = names.map(lookup)
    unmatched = sorted(set(cfg.MARKETS) - set(market.dropna()))
    if unmatched:
        print("WARNING: these markets were not found in the file:", unmatched)
    wide = (long.assign(market=market).dropna(subset=["market"])
            .pivot_table(index="date", columns="market", values="value_chf", aggfunc="sum"))
    wide["TOTAL"] = long.groupby("date")["value_chf"].sum()
    wide = wide.sort_index().asfreq("ME")
    wide.index.name = "date"
    return wide
