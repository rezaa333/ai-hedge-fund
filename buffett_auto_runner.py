#!/usr/bin/env python3
"""Continuously screen and paper-trade S&P 500 value candidates."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime
from datetime import time as wall_time
from datetime import timedelta
from pathlib import Path

import yaml

from discover_buffett_stocks import Candidate, load_constituents, screen_constituents
from hedge_fund.data import CachedDataClient, YFinanceClient
from hedge_fund.data.sessions import NEW_YORK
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
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, LLMAgent
from hedge_fund.tui.keys import apply_credentials

logger = logging.getLogger("buffett_auto_runner")
AUTO_FUND_NAME = "buffett-value-discovery"
PID_FILE = PAPER_DIR / ".buffett-auto-trader.pid"
LOG_FILE = PAPER_DIR / "buffett-auto-trader.log"
MODEL = "gemini-2.5-flash"
TOP_CANDIDATES = 10


def build_spec(capital: float = 100_000.0) -> FundSpec:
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


def build_fund(spec: FundSpec) -> Fund:
    llm = make_llm(model=MODEL)
    agents = [ALPHA_MODEL_REGISTRY[name](llm=llm) for name in ("buffett", "munger")]
    return Fund(spec, models={"buffett-value": agents})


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


def run_cycle(*, top: int = TOP_CANDIDATES, fund_name: str = AUTO_FUND_NAME) -> SessionRecord | None:
    if top < 1:
        raise ValueError("top must be at least 1")
    if fund_name != AUTO_FUND_NAME:
        raise ValueError(f"the continuous fund name is fixed as {AUTO_FUND_NAME!r}")
    apply_credentials()
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(f"Set GOOGLE_API_KEY to run the auto-trader with {MODEL}")
    spec = build_spec()
    directory = PAPER_DIR / fund_name

    with YFinanceClient() as market_data:
        data = CachedDataClient(market_data)
        if directory.exists():
            deployed = load_deployed(directory)
            if deployed.spec != spec:
                raise ValueError(f"{directory}: existing fund has a different mandate")
            state = Ledger(directory).replay(spec.capital)
            due = next_session(data, spec, state.last_session)
        else:
            due = next_session(data, spec, None)

        if due is None:
            logger.info("No completed US market session is due.")
            return None

        candidates, failures = screen_constituents(
            load_constituents(markets=("US",)),
            top=top,
            client=market_data,
        )
        if failures:
            logger.warning("%d Yahoo Finance lookups failed during screening", failures)
        if not candidates:
            logger.warning("No companies qualified; no trades made for due session %s", due)
            return None

        if directory.exists():
            _update_universe(directory, candidates)
        else:
            deploy(fund_name, spec, [candidate.ticker for candidate in candidates], root=PAPER_DIR)
        try:
            record = tick(directory, data, build_fund=build_fund)
        except NothingDue as exc:
            logger.info("%s", exc)
            return None
        logger.info("Recorded session %s; NAV $%s", record.session, f"{record.nav:,.2f}")
        return record


def run_continuously(
    *,
    top: int = TOP_CANDIDATES,
    fund_name: str = AUTO_FUND_NAME,
    stop: threading.Event | None = None,
) -> None:
    stop = stop or threading.Event()
    while not stop.is_set():
        record = run_cycle(top=top, fund_name=fund_name)
        if record is None:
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
            record = run_cycle(top=args.top)
        except (OSError, RuntimeError, ValueError, FundHalted) as exc:
            logger.exception("Paper cycle failed: %s", exc)
            return 1
        if record is None:
            print("No ledger changes made (no due session or no qualifying candidates).")
        else:
            print(f"Recorded {record.session}; NAV ${record.nav:,.2f}.")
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
