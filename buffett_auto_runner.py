#!/usr/bin/env python3
"""Continuously screen and paper-trade four isolated investment sleeves."""

from __future__ import annotations

import argparse
import bisect
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime
from datetime import time as wall_time
from datetime import timedelta
from math import isfinite
from pathlib import Path
from typing import Callable

os.environ.setdefault("HEDGE_FUND_PAPER_DIR", str(Path(__file__).resolve().parent / "data" / "paper"))

import yaml

from discover_buffett_stocks import Candidate, load_constituents, screen_constituents
from hedge_fund.data import CachedDataClient, YFinanceClient
from hedge_fund.data.sessions import NEW_YORK
from hedge_fund.data.yfinance import BuffettFundamentals, YFinanceClientError
from hedge_fund.fund import BlendPolicy, Fund, FundSpec, ModelSpec, StrategySpec
from hedge_fund.llm import make_llm
from hedge_fund.paper import (
    deploy,
    Ledger,
    load_deployed,
    next_session,
    NothingDue,
    tick,
)
from hedge_fund.paths import PAPER_DIR, write_atomic
from hedge_fund.pipeline import FundHalted, SessionRecord
from hedge_fund.risk import RiskLimits
from hedge_fund.signals import ALPHA_MODEL_REGISTRY
from hedge_fund.tui.keys import apply_credentials

logger = logging.getLogger("buffett_auto_runner")
AUTO_FUND_NAME = "buffett-value-discovery"
PID_FILE = PAPER_DIR / ".buffett-auto-trader.pid"
LOG_FILE = PAPER_DIR / "buffett-auto-trader.log"
MODEL = "gemini-3.5-flash-lite"
TOP_CANDIDATES = 10
SLEEVE_CAPITAL = 25_000.0
TOTAL_CAPITAL = 4 * SLEEVE_CAPITAL
SLEEVE_NAMES = (
    "sleeve-1-usa",
    "sleeve-2-uk",
    "sleeve-3-ai",
    "sleeve-4-dividends",
)
AI_TICKERS = ("NVDA", "MSFT", "GOOGL", "META", "AVGO", "AMD", "TSM", "PLTR")
DIVIDEND_TICKERS = ("JNJ", "KO", "PEP", "MCD", "ABBV", "XOM", "NG.L", "BATS.L")
UK_TICKERS = (
    ("AZN.L", "AstraZeneca"),
    ("SHEL.L", "Shell"),
    ("HSBA.L", "HSBC"),
    ("ULVR.L", "Unilever"),
    ("REL.L", "RELX"),
    ("RIO.L", "Rio Tinto"),
    ("GSK.L", "GSK"),
    ("DGE.L", "Diageo"),
)
SLEEVE_MANDATES = {
    "sleeve-1-usa": {
        "display": "USA Value",
        "agents": ("buffett", "munger"),
        "benchmark": "SPY",
    },
    "sleeve-2-uk": {
        "display": "UK Value",
        "agents": ("buffett", "graham"),
        "benchmark": "^FTSE",
    },
    "sleeve-3-ai": {
        "display": "AI & Semiconductors",
        "agents": ("cathie_wood", "munger"),
        "benchmark": "SPY",
    },
    "sleeve-4-dividends": {
        "display": "Quality Dividends",
        "agents": ("graham", "buffett"),
        "benchmark": "SPY",
    },
}


def build_spec(capital: float = 100_000.0) -> FundSpec:
    """Build the original Buffett discovery mandate for existing saved funds."""
    return FundSpec(
        schema_version=2,
        name=AUTO_FUND_NAME,
        strategies=[
            StrategySpec(
                name="buffett-value",
                models=[ModelSpec(name="buffett"), ModelSpec(name="munger")],
                blend=BlendPolicy(mode="long_only"),
            )
        ],
        risk=RiskLimits(
            max_position_pct=0.25,
            max_gross_exposure=1.0,
            halve_drawdown_pct=0.10,
            max_drawdown_pct=0.20,
        ),
        capital=capital,
        rebalance="daily",
        benchmark="SPY",
    )


def build_sleeve_spec(name: str, capital: float = SLEEVE_CAPITAL) -> FundSpec:
    """Build one fixed-capital investor mandate for the autonomous portfolio."""
    try:
        mandate = SLEEVE_MANDATES[name]
    except KeyError:
        raise ValueError(f"unknown paper sleeve {name!r}") from None
    strategy_name = f"{name}-strategy"
    return FundSpec(
        schema_version=2,
        name=name,
        strategies=[
            StrategySpec(
                name=strategy_name,
                display_name=mandate["display"],
                models=[ModelSpec(name=agent) for agent in mandate["agents"]],
                blend=BlendPolicy(mode="long_only"),
            )
        ],
        risk=RiskLimits(
            max_position_pct=0.25,
            max_gross_exposure=1.0,
            halve_drawdown_pct=0.10,
            max_drawdown_pct=0.20,
        ),
        capital=capital,
        rebalance="daily",
        benchmark=mandate["benchmark"],
    )


def build_fund(spec: FundSpec) -> Fund:
    llm = make_llm(model=MODEL)
    models = {strategy.name: [ALPHA_MODEL_REGISTRY[model.name](llm=llm) for model in strategy.models] for strategy in spec.strategies}
    return Fund(spec, models=models)


class GBPUSDDataClient:
    """Report USD prices in GBP while preserving native GBP London prices."""

    def __init__(self, client) -> None:
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def get_prices(self, ticker, start_date, end_date, interval="day", interval_multiplier=1):
        prices = self._client.get_prices(ticker, start_date, end_date, interval, interval_multiplier)
        symbol = ticker.upper()
        if symbol.endswith(".L") or symbol == "GBPUSD=X" or not prices:
            return prices
        fx_bars = self._client.get_prices("GBPUSD=X", start_date, end_date, interval, interval_multiplier)
        fx = sorted((bar.time[:10], bar.close) for bar in fx_bars if isfinite(bar.close) and bar.close > 0)
        fx_days = [day for day, _ in fx]
        converted = []
        for bar in prices:
            index = bisect.bisect_right(fx_days, bar.time[:10]) - 1
            if index < 0:
                raise ValueError(f"GBPUSD=X: no conversion rate for {symbol} on or before {bar.time[:10]}")
            rate = fx[index][1]
            converted.append(
                bar.model_copy(
                    update={
                        "open": bar.open / rate,
                        "high": bar.high / rate,
                        "low": bar.low / rate,
                        "close": bar.close / rate,
                    }
                )
            )
        return converted

    def get_snapshot(self, ticker):
        snapshot = self._client.get_snapshot(ticker)
        symbol = ticker.upper()
        if snapshot is None or symbol.endswith(".L") or symbol == "GBPUSD=X":
            return snapshot
        fx = self._client.get_snapshot("GBPUSD=X")
        if fx is None or not isfinite(fx.price) or fx.price <= 0:
            raise ValueError(f"GBPUSD=X: no positive spot rate is available for {symbol}")
        previous_fx = fx.price - fx.day_change if fx.day_change is not None else None
        previous_price = snapshot.price - snapshot.day_change if snapshot.day_change is not None else None
        previous_gbp = previous_price / previous_fx if previous_price is not None and previous_fx and previous_fx > 0 else None
        price = snapshot.price / fx.price
        day_change = price - previous_gbp if previous_gbp is not None else None
        return snapshot.model_copy(
            update={
                "price": price,
                "day_change": day_change,
                "day_change_percent": day_change / previous_gbp if day_change is not None and previous_gbp else None,
            }
        )


def _screen_fixed_tickers(
    tickers: tuple[str, ...],
    *,
    market: str,
    top: int,
    client: YFinanceClient,
    predicate: Callable[[BuffettFundamentals], bool],
    score: Callable[[BuffettFundamentals], float],
) -> tuple[list[Candidate], int]:
    candidates = []
    failures = 0
    for ticker in tickers:
        try:
            facts = client.get_buffett_fundamentals(ticker)
        except YFinanceClientError as exc:
            failures += 1
            logger.warning("%s: %s", ticker, exc)
            continue
        if not predicate(facts):
            continue
        candidates.append(
            Candidate(
                ticker=facts.ticker,
                name=facts.name,
                market="UK" if ticker.endswith(".L") else market,
                roe=facts.return_on_equity or 0.0,
                debt_to_equity=facts.debt_to_equity or 0.0,
                free_cash_flow=facts.free_cash_flow or 0.0,
                market_cap=facts.market_cap,
                score=score(facts),
                trailing_pe=facts.trailing_pe,
            )
        )
    candidates.sort(key=lambda row: (-row.score, row.ticker))
    return candidates[:top], failures


def screen_sleeve(name: str, *, top: int, client: YFinanceClient) -> tuple[list[Candidate], int]:
    """Return currently qualifying names for one of the four mandates."""
    if name == "sleeve-1-usa":
        return screen_constituents(load_constituents(markets=("US",)), top=top, client=client)
    if name == "sleeve-2-uk":
        return screen_constituents({"UK": list(UK_TICKERS)}, top=top, client=client)
    if name == "sleeve-3-ai":
        return _screen_fixed_tickers(
            AI_TICKERS,
            market="US",
            top=top,
            client=client,
            predicate=lambda facts: facts.revenue_growth is not None and facts.revenue_growth > 0 and facts.operating_margin is not None and facts.operating_margin > 0,
            score=lambda facts: (facts.revenue_growth or 0.0) + (facts.operating_margin or 0.0),
        )
    if name == "sleeve-4-dividends":
        return _screen_fixed_tickers(
            DIVIDEND_TICKERS,
            market="US",
            top=top,
            client=client,
            predicate=lambda facts: (facts.dividend_yield is not None and facts.dividend_yield >= 0.03 and facts.payout_ratio is not None and 0 <= facts.payout_ratio <= 0.75 and facts.free_cash_flow is not None and facts.free_cash_flow > 0),
            score=lambda facts: (facts.dividend_yield or 0.0) - (facts.payout_ratio or 0.0),
        )
    raise ValueError(f"unknown paper sleeve {name!r}")


def _update_universe(directory: Path, candidates: list[Candidate]) -> None:
    deployed = load_deployed(directory)
    tickers = [candidate.ticker for candidate in candidates]
    if tickers == deployed.universe:
        return
    updated = deployed.model_copy(update={"universe": tickers})
    write_atomic(
        directory / "fund.yaml",
        yaml.safe_dump(updated.model_dump(), sort_keys=False),
    )
    logger.info("Updated candidate universe: %s", ", ".join(tickers))


def _sleep_until_next_market_day_check(stop: threading.Event) -> None:
    now = datetime.now(NEW_YORK)
    next_turn = datetime.combine(now.date() + timedelta(days=1), wall_time(0, 5), tzinfo=NEW_YORK)
    stop.wait(max(60.0, (next_turn - now).total_seconds()))


def run_cycle(*, top: int = TOP_CANDIDATES, fund_name: str = AUTO_FUND_NAME) -> dict[str, SessionRecord] | None:
    if top < 1:
        raise ValueError("top must be at least 1")
    if fund_name != AUTO_FUND_NAME:
        raise ValueError(f"the continuous fund name is fixed as {AUTO_FUND_NAME!r}")
    apply_credentials()
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(f"Set GOOGLE_API_KEY to run the auto-trader with {MODEL}")
    os.environ["HEDGE_FUND_LLM_MODEL"] = MODEL
    records: dict[str, SessionRecord] = {}

    with YFinanceClient() as market_data:
        data = CachedDataClient(market_data)
        for sleeve_name in SLEEVE_NAMES:
            spec = build_sleeve_spec(sleeve_name)
            directory = PAPER_DIR / sleeve_name
            if directory.exists():
                deployed = load_deployed(directory)
                if deployed.spec != spec:
                    raise ValueError(f"{directory}: existing fund has a different mandate")
                state = Ledger(directory).replay(spec.capital)
                due = next_session(data, spec, state.last_session)
            else:
                due = next_session(data, spec, None)
            if due is None:
                logger.info("%s: no completed %s session is due", sleeve_name, spec.benchmark)
                continue

            candidates, failures = screen_sleeve(sleeve_name, top=top, client=market_data)
            if failures:
                logger.warning("%s: %d Yahoo Finance lookups failed during screening", sleeve_name, failures)
            if not candidates:
                logger.warning("%s: no companies qualified for due session %s", sleeve_name, due)
                continue
            tickers = [candidate.ticker for candidate in candidates]
            if directory.exists():
                _update_universe(directory, candidates)
            else:
                deploy(sleeve_name, spec, tickers, root=PAPER_DIR)
            sleeve_data = GBPUSDDataClient(data)
            try:
                record = tick(directory, sleeve_data, build_fund=build_fund)
            except NothingDue as exc:
                logger.info("%s", exc)
                continue
            records[sleeve_name] = record
            logger.info("%s: recorded %s; NAV $%s", sleeve_name, record.session, f"{record.nav:,.2f}")
    return records or None


def run_continuously(
    *,
    top: int = TOP_CANDIDATES,
    fund_name: str = AUTO_FUND_NAME,
    stop: threading.Event | None = None,
) -> None:
    stop = stop or threading.Event()
    while not stop.is_set():
        records = run_cycle(top=top, fund_name=fund_name)
        if records is None:
            _sleep_until_next_market_day_check(stop)


def _read_pid() -> int | None:
    try:
        return int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None


def is_running() -> bool:
    pid = _read_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    command_line = Path(f"/proc/{pid}/cmdline")
    if command_line.exists():
        return Path(__file__).name.encode() in command_line.read_bytes()
    return True


def start_auto_trader(top: int = TOP_CANDIDATES) -> int:
    if top < 1:
        raise ValueError("top must be at least 1")
    if is_running():
        raise RuntimeError("The Buffett auto-trader is already running")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_FILE.open("a")
    try:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--continuous", "--top", str(top)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(Path(__file__).resolve().parent),
        )
    finally:
        log.close()
    write_atomic(PID_FILE, str(process.pid))
    return process.pid


def stop_auto_trader() -> bool:
    pid = _read_pid()
    if pid is None or not is_running():
        PID_FILE.unlink(missing_ok=True)
        return False
    os.kill(pid, signal.SIGTERM)
    return True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--continuous", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--once", action="store_true", help="run one due paper-trading cycle and exit")
    parser.add_argument("--top", type=int, default=TOP_CANDIDATES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.top < 1:
        _parser().error("--top must be at least 1")
    if args.once:
        try:
            records = run_cycle(top=args.top)
        except (OSError, RuntimeError, ValueError, FundHalted) as exc:
            logger.exception("Paper cycle failed: %s", exc)
            return 1
        if records is None:
            print("No ledger changes made (no due session or no qualifying candidates).")
        else:
            for name, record in records.items():
                print(f"{name}: recorded {record.session}; NAV ${record.nav:,.2f}.")
        return 0

    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    write_atomic(PID_FILE, str(os.getpid()))
    try:
        run_continuously(top=args.top, stop=stop)
    except (OSError, RuntimeError, ValueError, FundHalted) as exc:
        logger.exception("Auto-trader stopped: %s", exc)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if _read_pid() == os.getpid():
            PID_FILE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler()],
    )
    sys.exit(main())
