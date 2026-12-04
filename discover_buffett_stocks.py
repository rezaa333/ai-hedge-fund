#!/usr/bin/env python3
"""Screen S&P 500 and FTSE 100 constituents, then paper-trade the top names.

Yahoo Finance fundamentals are current and may be restated; this screen is
for discovery, not a point-in-time historical backtest. The paper funds are
simulated only and require a Google API key for Gemini.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from hedge_fund.data import BuffettFundamentals, YFinanceClient, YFinanceClientError
from hedge_fund.fund import BlendPolicy, FundSpec, ModelSpec, StrategySpec
from hedge_fund.paths import PAPER_DIR
from hedge_fund.risk import RiskLimits
from hedge_fund.tui.keys import apply_credentials

ROE_MINIMUM = 0.15
DEBT_TO_EQUITY_MAXIMUM = 0.50
TRAILING_PE_MAXIMUM = 25.0
PAPER_BENCHMARKS = {"US": "SPY", "UK": "^FTSE"}
CONSTITUENT_PAGES = {
    "US": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "UK": "https://en.wikipedia.org/wiki/FTSE_100_Index",
}
logger = logging.getLogger("discover_buffett_stocks")


@dataclass(frozen=True)
class Candidate:
    ticker: str
    name: str
    market: str
    roe: float
    debt_to_equity: float
    free_cash_flow: float
    market_cap: float | None
    score: float
    trailing_pe: float | None = None


def load_constituents(markets: tuple[str, ...] = ("US", "UK")) -> dict[str, list[tuple[str, str]]]:
    """Return (Yahoo ticker, company name) pairs for the requested index universes."""
    universes = {}
    for market in markets:
        if market not in CONSTITUENT_PAGES:
            raise ValueError(f"unsupported constituent market {market!r}")
        url = CONSTITUENT_PAGES[market]
        try:
            tables = pd.read_html(
                url,
                storage_options={"User-Agent": "Mozilla/5.0 (compatible; aihf/2.7.2)"},
            )
        except (ValueError, OSError, ImportError) as exc:
            raise RuntimeError(f"Could not load {market} index constituents from {url}: {exc}") from exc
        symbol_columns = ("symbol", "ticker") if market == "US" else ("epic", "ticker", "symbol")
        name_columns = ("security", "company", "name")
        selected = None
        for table in tables:
            columns = {str(column).strip().lower(): column for column in table.columns}
            symbol_column = next((columns[name] for name in symbol_columns if name in columns), None)
            name_column = next((columns[name] for name in name_columns if name in columns), None)
            if symbol_column is not None:
                selected = (table, symbol_column, name_column)
                break
        if selected is None:
            raise RuntimeError(f"Could not find a ticker column in the {market} constituents page")
        table, symbol_column, name_column = selected
        pairs = []
        seen = set()
        for _, row in table.iterrows():
            raw = str(row[symbol_column]).strip()
            if not raw or raw.lower() == "nan":
                continue
            ticker = _yahoo_symbol(raw, market)
            if ticker in seen:
                continue
            seen.add(ticker)
            name = str(row[name_column]).strip() if name_column is not None else ticker
            pairs.append((ticker, name))
        if not pairs:
            raise RuntimeError(f"No constituents were parsed from the {market} index page")
        universes[market] = pairs
    return universes


def _yahoo_symbol(symbol: str, market: str) -> str:
    if market == "UK":
        return f"{symbol.rstrip('.').replace('.', '-')}.L"
    return symbol.replace(".", "-")


def screen_constituents(
    universes: dict[str, list[tuple[str, str]]],
    *,
    top: int = 10,
    client: YFinanceClient | None = None,
) -> tuple[list[Candidate], int]:
    """Screen both universes concurrently; return ranked qualifiers and failures."""
    if top < 1:
        raise ValueError("top must be at least 1")
    owns_client = client is None
    data = client or YFinanceClient()
    candidates: list[Candidate] = []
    failures = 0
    jobs = [(market, ticker, name) for market, listings in universes.items() for ticker, name in listings]
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(data.get_buffett_fundamentals, ticker): (market, ticker, name) for market, ticker, name in jobs}
            for future in as_completed(futures):
                market, ticker, listed_name = futures[future]
                try:
                    facts = future.result()
                except YFinanceClientError as exc:
                    failures += 1
                    logger.warning("%s (%s): %s", ticker, market, exc)
                    continue
                candidate = _qualify(facts, market, listed_name)
                if candidate is not None:
                    candidates.append(candidate)
    finally:
        if owns_client:
            data.close()
    candidates.sort(key=lambda row: (-row.score, row.ticker))
    return candidates[:top], failures


def _qualify(facts: BuffettFundamentals, market: str, listed_name: str) -> Candidate | None:
    roe = facts.return_on_equity
    debt = facts.debt_to_equity
    cash_flow = facts.free_cash_flow
    trailing_pe = facts.trailing_pe
    if roe is None or debt is None or cash_flow is None or trailing_pe is None:
        return None
    if roe <= ROE_MINIMUM or debt < 0 or debt > DEBT_TO_EQUITY_MAXIMUM or cash_flow <= 0 or trailing_pe <= 0 or trailing_pe > TRAILING_PE_MAXIMUM:
        return None
    fcf_yield = cash_flow / facts.market_cap if facts.market_cap and facts.market_cap > 0 else 0.0
    score = roe + fcf_yield - debt - trailing_pe / 100
    return Candidate(
        ticker=facts.ticker,
        name=facts.name or listed_name,
        market=market,
        roe=roe,
        debt_to_equity=debt,
        free_cash_flow=cash_flow,
        market_cap=facts.market_cap,
        score=score,
        trailing_pe=trailing_pe,
    )


def _paper_spec(market: str) -> FundSpec:
    return FundSpec(
        schema_version=2,
        name=f"buffett-discovered-{market.lower()}",
        strategies=[
            StrategySpec(
                name="buffett-quality",
                models=[ModelSpec(name="buffett"), ModelSpec(name="munger")],
                blend=BlendPolicy(mode="long_only"),
            )
        ],
        risk=RiskLimits(max_position_pct=0.25, max_gross_exposure=1.0),
        benchmark=PAPER_BENCHMARKS[market],
        rebalance="weekly",
    )


def start_paper_funds(candidates: list[Candidate], fund_prefix: str) -> list[tuple[str, int]]:
    """Deploy isolated US and UK paper funds and start their daily runners."""
    from hedge_fund.paper import deploy, is_running, spawn_runner

    os.environ["HEDGE_FUND_LLM_MODEL"] = "gemini-3.5-flash-lite"
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("Set GOOGLE_API_KEY to run Buffett paper funds with gemini-3.5-flash-lite")
    suffix = datetime.now().strftime("%Y%m%d-%H%M%S")
    started = []
    for market in ("US", "UK"):
        tickers = [candidate.ticker for candidate in candidates if candidate.market == market]
        if not tickers:
            continue
        name = f"{fund_prefix}-{market.lower()}-{suffix}"
        directory = deploy(name, _paper_spec(market), tickers, root=PAPER_DIR)
        pid = spawn_runner(directory)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not is_running(directory):
            time.sleep(0.1)
        if not is_running(directory):
            log_path = directory / "runner.log"
            tail = log_path.read_text()[-1000:] if log_path.is_file() else "(no runner log)"
            raise RuntimeError(f"{name}: paper runner did not stay up (pid {pid}); {tail}")
        started.append((name, pid))
    return started


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=10, help="qualifying companies to paper trade (default: 10)")
    parser.add_argument("--no-paper", action="store_true", help="only print discoveries; do not deploy paper funds")
    parser.add_argument("--fund-prefix", default="buffett-discovered", help="base name for deployed paper funds")
    return parser


def main(argv: list[str] | None = None) -> int:
    apply_credentials()
    args = _parser().parse_args(argv)
    if args.top < 1:
        _parser().error("--top must be at least 1")
    try:
        universes = load_constituents()
        with YFinanceClient() as client:
            candidates, failures = screen_constituents(universes, top=args.top, client=client)
    except (RuntimeError, YFinanceClientError) as exc:
        logger.error("%s", exc)
        return 1

    if failures:
        logger.warning("%d ticker lookups failed; displayed results may be incomplete", failures)
    if not candidates:
        total = sum(len(listings) for listings in universes.values())
        if total and failures == total:
            logger.error("All %d ticker lookups failed; no screen results are available", total)
            return 1
        print(f"No companies met ROE > 15%, P/E <= {TRAILING_PE_MAXIMUM:g}, " "debt/equity <= 0.50, and positive free cash flow.")
        return 0
    print("Buffett fundamentals screen (Yahoo Finance current data; not a point-in-time backtest)")
    print(f"{'Ticker':<12} {'Market':<7} {'ROE':>8} {'P/E':>8} {'Debt/Eq':>9} {'Free cash flow':>18}  Company")
    for row in candidates:
        print(f"{row.ticker:<12} {row.market:<7} {row.roe:>7.1%} {row.trailing_pe:>8.1f} " f"{row.debt_to_equity:>9.2f} {row.free_cash_flow:>18,.0f}  {row.name}")
    if args.no_paper:
        return 0
    try:
        started = start_paper_funds(candidates, args.fund_prefix)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Could not start paper trading: %s", exc)
        return 1
    for name, pid in started:
        print(f"Paper fund {name} is running (pid {pid}); inspect with `poetry run aihf paper status {name}`.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    sys.exit(main())
