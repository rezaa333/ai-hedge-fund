"""Warren Buffett-style quality/value screen of S&P 500 and FTSE 100 stocks.

Yahoo Finance fundamentals are current, unaudited by this script, and can be
missing or stale. This is a research screener, not investment advice. The
script only creates/advances a local paper fund; it never submits live orders.

Usage: poetry run python discover_buffett_stocks.py --count 10
Requires GOOGLE_API_KEY (or GEMINI_API_KEY) for Gemini agent decisions. Market
data is fetched from Yahoo Finance without a Financial Datasets credential.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
import yaml

from hedge_fund.data.yfinance_client import _number

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FTSE100_URL = "https://en.wikipedia.org/wiki/FTSE_100_Index"
MODEL = "gemini-3.8-flash"


@dataclass(frozen=True)
class Candidate:
    ticker: str
    name: str
    roe: float
    debt_to_equity: float
    free_cash_flow: float
    pe: float
    score: float


def _tables(url: str) -> list[pd.DataFrame]:
    response = requests.get(url, timeout=30, headers={"User-Agent": "aihf research screener/1.0 (educational use)"})
    response.raise_for_status()
    return pd.read_html(StringIO(response.text))


def _ticker_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        label = " ".join(str(part) for part in column) if isinstance(column, tuple) else str(column)
        if re.search(r"(symbol|ticker|epic|stock code)", label, re.IGNORECASE):
            return column
    return None


def public_tickers() -> list[str]:
    """Fetch current S&P 500 plus FTSE 100 constituents from Wikipedia."""
    found: list[str] = []
    for url, london in ((SP500_URL, False), (FTSE100_URL, True)):
        tables = _tables(url)
        for frame in tables:
            column = _ticker_column(frame)
            if column is None:
                continue
            for raw in frame[column].dropna().astype(str):
                ticker = raw.strip().upper().replace(".", "-")
                if not re.fullmatch(r"[A-Z0-9-]{1,12}", ticker):
                    continue
                if london:
                    ticker = f"{ticker}.L"
                if ticker not in found:
                    found.append(ticker)
                break
            if found and (not london or any(item.endswith(".L") for item in found)):
                # The first matching table is the components table on each page.
                break
    return found


def evaluate(ticker: str) -> Candidate | None:
    """Return a passing stock, requiring all four fundamentals to be present."""
    instrument = yf.Ticker(ticker)
    info = instrument.info or {}
    roe = _number(info.get("returnOnEquity"))
    debt_to_equity = _number(info.get("debtToEquity"))
    if debt_to_equity is not None:
        debt_to_equity /= 100.0  # Yahoo gives this field as a percentage.
    free_cash_flow = _number(info.get("freeCashflow"))
    pe = _number(info.get("trailingPE"))
    if None in (roe, debt_to_equity, free_cash_flow, pe):
        return None
    if not (roe > 0.15 and debt_to_equity < 0.8 and free_cash_flow > 0 and 0 < pe <= 25):
        return None
    market_cap = _number(info.get("marketCap")) or 0.0
    fcf_yield = free_cash_flow / market_cap if market_cap > 0 else 0.0
    # Rank quality, cash generation and lower (positive) P/E; do not imply an
    # intrinsic-value estimate or claim that a qualifying company is cheap.
    score = roe + min(fcf_yield, 1.0) - pe / 100.0 - debt_to_equity / 10.0
    return Candidate(
        ticker=ticker,
        name=str(info.get("longName") or info.get("shortName") or ticker),
        roe=roe, debt_to_equity=debt_to_equity, free_cash_flow=free_cash_flow,
        pe=pe, score=score,
    )


def _mandate_yaml() -> str:
    mandate = {
        "schema_version": 2,
        "name": "buffett-discovery",
        "strategies": [{
            "name": "buffett-quality-value",
            "models": [{"name": "buffett"}],
            "blend": {"mode": "long_only", "gross_target": 1.0},
        }],
        "risk": {"max_position_pct": 0.20, "max_gross_exposure": 1.0},
        "capital": 100000.0,
        "rebalance": "weekly",
        "benchmark": "SPY",
    }
    return yaml.safe_dump(mandate, sort_keys=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10, help="maximum passing stocks to paper trade (1-10, default 10)")
    parser.add_argument("--name", default="buffett-discovered", help="paper fund name")
    parser.add_argument("--no-paper", action="store_true", help="only screen and print candidates; do not create or tick a paper fund")
    parser.add_argument("--run", action="store_true", help="after the initial paper tick, keep the paper fund running")
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 10:
        parser.error("--count must be between 1 and 10")
    if not args.no_paper and not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        parser.error("Set GOOGLE_API_KEY (or GEMINI_API_KEY) to let Gemini assess the screened stocks")

    print("Fetching S&P 500 and FTSE 100 constituents…", file=sys.stderr)
    tickers = public_tickers()
    passing: list[Candidate] = []
    for index, ticker in enumerate(tickers, 1):
        try:
            candidate = evaluate(ticker)
        except Exception as exc:
            print(f"Skipping {ticker}: {exc}", file=sys.stderr)
            continue
        if candidate:
            passing.append(candidate)
        if index % 25 == 0:
            print(f"Checked {index}/{len(tickers)} · {len(passing)} passed", file=sys.stderr)

    selected = sorted(passing, key=lambda item: item.score, reverse=True)[:args.count]
    if not selected:
        print("No companies passed all Buffett-style filters; no paper fund was created.", file=sys.stderr)
        return 1
    print("ticker,name,ROE,debt/equity,free_cash_flow,PE")
    for item in selected:
        print(f"{item.ticker},{item.name!r},{item.roe:.1%},{item.debt_to_equity:.2f},{item.free_cash_flow:.0f},{item.pe:.1f}")
    if args.no_paper:
        return 0

    os.environ["HEDGE_FUND_LLM_MODEL"] = MODEL
    mandate_path = Path(tempfile.gettempdir()) / f"{args.name}-mandate.yaml"
    mandate_path.write_text(_mandate_yaml())
    universe = ",".join(item.ticker for item in selected)
    commands = [
        [sys.executable, "-m", "hedge_fund.run", "paper", "create", args.name,
         "--mandate", str(mandate_path), "--universe", universe],
        [sys.executable, "-m", "hedge_fund.run", "paper", "tick", args.name],
    ]
    for command in commands:
        subprocess.run(command, check=True, env=os.environ.copy())
    if args.run:
        subprocess.run([sys.executable, "-m", "hedge_fund.run", "paper", "run", args.name], check=True, env=os.environ.copy())
    print(f"Paper fund {args.name!r} deployed for {universe} using {MODEL}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
