"""Touch-friendly Streamlit dashboard for the hedge-fund engine."""

from __future__ import annotations

import html
import math
import os
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault(
    "HEDGE_FUND_PAPER_DIR",
    str(Path(__file__).resolve().parent / "data" / "paper"),
)

import pandas as pd
import streamlit as st

from buffett_auto_runner import (
    GBPUSDDataClient,
    is_running as auto_trader_is_running,
    SLEEVE_CAPITAL,
    SLEEVE_NAMES,
    start_auto_trader,
    stop_auto_trader,
    TOTAL_CAPITAL,
)
from discover_buffett_stocks import load_constituents, screen_constituents
from hedge_fund.backtesting import backtest_fund, save_result
from hedge_fund.data import CachedDataClient, YFinanceClient
from hedge_fund.data.yfinance import YFinanceClientError
from hedge_fund.fund import custom_strategy, Fund, FundSpec, normalize_universe
from hedge_fund.llm.client import make_llm
from hedge_fund.llm.registry import load_api_models, provider_for
from hedge_fund.paper import (
    deploy,
    Ledger,
    list_deployed,
    load_deployed,
    NothingDue,
    tick,
)
from hedge_fund.paths import PAPER_DIR
from hedge_fund.risk.limits import RiskLimits
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, LLMAgent
from hedge_fund.tui.keys import apply_credentials

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_AGENTS = ["buffett", "munger"]
SLEEVE_LABELS = {
    "sleeve-1-usa": "Sleeve 1 USA",
    "sleeve-2-uk": "Sleeve 2 UK",
    "sleeve-3-ai": "Sleeve 3 AI",
    "sleeve-4-dividends": "Sleeve 4 Dividends",
}
PERFORMANCE_TIMEFRAMES = ("1D", "5D", "1M", "6M", "YTD", "ALL")
RISK_LIMITS = RiskLimits(
    max_position_pct=0.25,
    max_gross_exposure=1.0,
    halve_drawdown_pct=0.10,
    max_drawdown_pct=0.20,
)


def build_spec(name: str, agent_names: list[str], capital: float) -> FundSpec:
    """Build a conservative weekly mandate from the selected investor agents."""
    return FundSpec(
        schema_version=2,
        name=name,
        strategies=[custom_strategy(agent_names)],
        risk=RISK_LIMITS,
        capital=capital,
        rebalance="weekly",
    )


def build_fund(spec: FundSpec, model_id: str, *, blind: bool = False) -> Fund:
    """Inject the selected provider client into the mandate's LLM agents."""
    if provider_for(model_id) != "Google":
        raise ValueError(f"{model_id!r} is not registered as a Google model")
    llm = make_llm(model=model_id)
    models = {}
    for strategy in spec.strategies:
        staff = []
        for model in strategy.models:
            model_class = ALPHA_MODEL_REGISTRY[model.name]
            if not issubclass(model_class, LLMAgent):
                raise ValueError(f"{model.name!r} is not an LLM investor agent")
            staff.append(model_class(llm=llm, blind=blind))
        models[strategy.name] = staff
    return Fund(spec, models=models)


def _signal_table(record) -> pd.DataFrame:
    rows = []
    for phase, cycle in (("Assessed", record.decision), ("Executed", record.executed)):
        if cycle is None:
            continue
        for strategy in cycle.strategies:
            for signal in strategy.signals:
                label = signal.metadata.get("signal")
                if label is None:
                    label = "bullish" if signal.value > 0 else "bearish" if signal.value < 0 else "neutral"
                rows.append(
                    {
                        "Phase": phase,
                        "Date": signal.date,
                        "Agent": signal.model_name,
                        "Ticker": signal.ticker,
                        "Signal": label,
                        "Confidence": signal.metadata.get("confidence"),
                        "Conviction": signal.value,
                        "Reasoning": signal.reasoning or "",
                    }
                )
    return pd.DataFrame(rows)


def _portfolio_table(record) -> pd.DataFrame:
    rows = []
    nav = record.nav
    for ticker, shares in sorted(record.positions.items()):
        mark = record.marks.get(ticker)
        market_value = shares * mark if mark is not None else None
        rows.append(
            {
                "Ticker": ticker,
                "Shares": shares,
                "Mark": mark,
                "Market value": market_value,
                "Weight": market_value / nav if market_value is not None and nav else None,
            }
        )
    rows.append(
        {
            "Ticker": "CASH",
            "Shares": None,
            "Mark": None,
            "Market value": record.cash,
            "Weight": record.cash / nav if nav else None,
        }
    )
    return pd.DataFrame(rows)


def _render_html_table(table: pd.DataFrame) -> None:
    html = table.to_html(index=False, escape=True, na_rep="—", border=0)
    st.markdown(f'<div style="overflow-x: auto;">{html}</div>', unsafe_allow_html=True)


def _render_svg_line_chart(curve: pd.DataFrame) -> None:
    """Render a compact line chart directly as SVG, without charting imports."""
    if curve.empty or not len(curve.columns):
        raise ValueError("chart needs at least one dated series")
    values = curve.to_numpy(dtype=float)
    if not all(math.isfinite(float(value)) for value in values.flat):
        raise ValueError("chart series contain non-finite values")

    width, height = 1000, 360
    left, right, top, bottom = 78, 24, 28, 62
    plot_width, plot_height = width - left - right, height - top - bottom
    minimum, maximum = float(values.min()), float(values.max())
    if minimum == maximum:
        padding = max(abs(minimum) * 0.02, 1.0)
        minimum, maximum = minimum - padding, maximum + padding

    def x_position(index: int) -> float:
        return left + index * plot_width / max(len(curve.index) - 1, 1)

    def y_position(value: float) -> float:
        return top + (maximum - value) * plot_height / (maximum - minimum)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" ' f'aria-label="{html.escape(", ".join(map(str, curve.columns)))} NAV comparison chart" ' 'xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">']
    for tick in range(5):
        value = maximum - tick * (maximum - minimum) / 4
        y = y_position(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" ' 'stroke="#d9dee7" stroke-width="1"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" ' 'font-size="12" fill="#52606d">' f"£{value:,.0f}</text>")

    colors = ("#1877c9", "#e07a24", "#2a9d68", "#8854a0", "#bd3f4a")
    for series_index, column in enumerate(curve.columns):
        points = " ".join(f"{x_position(index):.1f},{y_position(float(value)):.1f}" for index, value in enumerate(curve[column].to_numpy(dtype=float)))
        color = colors[series_index % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" ' 'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        if len(curve.index) == 1:
            parts.append(f'<circle cx="{x_position(0):.1f}" cy="{y_position(float(values[0, series_index])):.1f}" ' f'r="4" fill="{color}"/>')
        legend_x = left + series_index * 180
        label = html.escape(str(column))
        parts.append(f'<line x1="{legend_x}" y1="14" x2="{legend_x+22}" y2="14" ' f'stroke="{color}" stroke-width="3"/>' f'<text x="{legend_x+29}" y="18" font-size="12" fill="#263238">{label}</text>')

    label_indices = sorted({round(i * (len(curve.index) - 1) / 4) for i in range(5)})
    for index in label_indices:
        label = html.escape(str(curve.index[index])[:10])
        parts.append(f'<text x="{x_position(index):.1f}" y="{height-24}" text-anchor="middle" ' f'font-size="12" fill="#52606d">{label}</text>')
    parts.append("</svg>")
    st.markdown(
        f'<div style="overflow-x:auto">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def _render_results(result, *, backtest: bool, saved_path: str | None = None) -> None:
    record = result.records[-1] if backtest else result
    st.subheader("Latest signals")
    signals = _signal_table(record)
    if signals.empty:
        st.info("No analyst signals were recorded for this session.")
    else:
        _render_html_table(signals)

    st.subheader("Portfolio")
    _render_html_table(_portfolio_table(record))
    st.metric("Net asset value", f"£{record.nav:,.2f}")

    if backtest:
        metrics = result.metrics
        st.subheader("Backtest summary")
        columns = st.columns(4)
        columns[0].metric("Total return", f"{metrics.total_return_pct:.2%}")
        columns[1].metric("Benchmark return", f"{metrics.benchmark_return_pct:.2%}")
        columns[2].metric("Sharpe ratio", f"{metrics.sharpe_ratio:.2f}")
        columns[3].metric("Max drawdown", f"{metrics.max_drawdown_pct:.2%}")
        curve = pd.DataFrame(
            {"Fund": result.nav, result.benchmark: result.benchmark_nav},
            index=pd.to_datetime(result.dates),
        )
        _render_svg_line_chart(curve)
        st.caption(f"Research result saved to `{saved_path}`.")
    elif record.executed is None and record.decision is not None:
        st.info("This tick recorded the assessment. The paper broker executes it on the next due session.")


def _render_paper_history() -> None:
    st.subheader("Saved paper-trading history")
    directories = list_deployed(PAPER_DIR)
    if not directories:
        st.info("No saved paper funds yet.")
        return

    for directory in directories:
        deployed = load_deployed(directory)
        records = Ledger(directory).records()
        st.markdown(f"**{deployed.name} — {len(records)} saved sessions**")
        st.caption(f"Universe: {', '.join(deployed.universe)}")
        if not records:
            st.info("This fund has not recorded a paper session yet.")
            continue

        sessions = pd.DataFrame(
            [
                {
                    "Session": record.session,
                    "NAV": record.nav,
                    "Signals": len(_signal_table(record)),
                    "Holdings": len(record.positions),
                }
                for record in records
            ]
        )
        _render_html_table(sessions)

        for record in records:
            with st.expander(f"{deployed.name} · {record.session} — NAV £{record.nav:,.2f}"):
                st.markdown("**Signals**")
                signals = _signal_table(record)
                if signals.empty:
                    st.info("No analyst signals were recorded for this session.")
                else:
                    _render_html_table(signals)
                st.markdown("**Portfolio holdings**")
                _render_html_table(_portfolio_table(record))


def _render_performance_tracker() -> None:
    st.header("Performance Tracker")
    directories = {directory.name: directory for directory in list_deployed(PAPER_DIR)}
    sleeve_records = {name: Ledger(directories[name]).records() if name in directories else [] for name in SLEEVE_NAMES}
    latest = {name: records[-1] if records else None for name, records in sleeve_records.items()}
    combined_nav = sum(record.nav if record is not None else SLEEVE_CAPITAL for record in latest.values())

    st.metric("Combined Total NAV (£100k baseline)", f"£{combined_nav:,.2f}", f"{combined_nav / TOTAL_CAPITAL - 1:.2%}")
    curve = _combined_nav_curve(sleeve_records)
    if curve.empty:
        st.info("No completed paper sessions are available yet; all four sleeves are at their £25,000.00 baseline.")
    else:
        _render_svg_line_chart(curve)
        st.caption("Combined and sleeve NAVs use a £25,000.00 baseline per sleeve; US prices are converted from USD to GBP and UK prices are reported in GBP.")

    st.subheader("All 4 Sleeves Overview")
    for row_start in range(0, len(SLEEVE_NAMES), 2):
        columns = st.columns(2)
        for column, name in zip(columns, SLEEVE_NAMES[row_start:row_start + 2]):
            with column.container(border=True):
                record = latest[name]
                nav = record.nav if record is not None else SLEEVE_CAPITAL
                st.markdown(f"### {SLEEVE_LABELS[name]}")
                change = nav - SLEEVE_CAPITAL
                percent = change / SLEEVE_CAPITAL
                _render_performance_change(nav, change, percent)
                timeframe = _render_timeframe_pills(f"sleeve-timeframe-{name}")
                sleeve_curve = _sleeve_nav_curve(sleeve_records[name], timeframe)
                _render_performance_area_chart(
                    sleeve_curve,
                    reference=SLEEVE_CAPITAL,
                    chart_key=f"sleeve-{name}",
                )
                if st.button("View Individual Stocks", key=f"view-stocks-{name}"):
                    st.session_state["performance_selected_sleeve"] = name

    selected = st.session_state.get("performance_selected_sleeve")
    if selected in SLEEVE_NAMES:
        _render_individual_stock_performance(selected, sleeve_records[selected])
    _render_sleeve_ledger_details(sleeve_records, directories)


def _render_performance_change(value: float, change: float, percent: float) -> None:
    positive = change >= 0
    color = "#188038" if positive else "#d93025"
    arrow = "↑" if positive else "↓"
    signed_change = f"£{abs(change):,.2f}" if positive else f"-£{abs(change):,.2f}"
    st.markdown(
        f'<div style="font-size:1.55rem;font-weight:600">£{value:,.2f}</div>'
        f'<div style="color:{color};font-size:0.95rem">{arrow} {signed_change} '
        f'({percent:+.2%})</div>',
        unsafe_allow_html=True,
    )


def _render_timeframe_pills(key: str) -> str:
    state_key = f"{key}-selected"
    selected = st.session_state.get(state_key, "ALL")
    with st.container(key=f"performance-timeframe-pills-{key}"):
        columns = st.columns(len(PERFORMANCE_TIMEFRAMES))
        for column, timeframe in zip(columns, PERFORMANCE_TIMEFRAMES):
            if column.button(
                timeframe,
                key=f"{key}-{timeframe}",
                type="primary" if selected == timeframe else "secondary",
            ):
                selected = timeframe
                st.session_state[state_key] = timeframe
    return selected


def _timeframe_start(timeframe: str, today: date, *, earliest: date | None = None) -> date:
    if timeframe == "1D":
        return today - timedelta(days=4)
    if timeframe == "5D":
        return today - timedelta(days=9)
    if timeframe == "1M":
        return today - timedelta(days=31)
    if timeframe == "6M":
        return today - timedelta(days=183)
    if timeframe == "YTD":
        return date(today.year, 1, 1)
    if timeframe == "ALL":
        return earliest or date(1970, 1, 1)
    raise ValueError(f"unknown performance timeframe {timeframe!r}")


def _sleeve_nav_curve(records: list, timeframe: str) -> pd.Series:
    today = date.today()
    if timeframe == "1D":
        selected_records = records[-2:]
    elif timeframe == "5D":
        selected_records = records[-5:]
    else:
        anchor = date.fromisoformat(records[-1].session[:10]) if records else today
        earliest = date.fromisoformat(records[0].session[:10]) if records else None
        start = _timeframe_start(timeframe, anchor, earliest=earliest)
        selected_records = [
            record for record in records
            if start.isoformat() <= record.session[:10] <= anchor.isoformat()
        ]
    points = [
        (pd.Timestamp(record.session), float(record.nav))
        for record in selected_records
    ]
    if not points:
        points = [(pd.Timestamp(today), SLEEVE_CAPITAL)]
    return pd.Series(
        [value for _, value in points],
        index=pd.DatetimeIndex([stamp for stamp, _ in points]),
        dtype=float,
    )


def _render_performance_area_chart(curve: pd.Series, *, reference: float, chart_key: str) -> None:
    if curve.empty:
        raise ValueError("chart needs at least one dated value")
    values = curve.to_numpy(dtype=float)
    if not all(math.isfinite(float(value)) for value in values) or not math.isfinite(reference):
        raise ValueError("chart series and reference must be finite")

    positive = float(values[-1]) >= reference
    color = "#188038" if positive else "#d93025"
    safe_key = "".join(character if character.isalnum() else "-" for character in chart_key)
    gradient_id = f"area-{safe_key}"
    width, height = 640, 210
    left, right, top, bottom = 68, 18, 14, 32
    plot_width, plot_height = width - left - right, height - top - bottom
    minimum = min(float(values.min()), reference)
    maximum = max(float(values.max()), reference)
    padding = max((maximum - minimum) * 0.08, abs(reference) * 0.002, 0.01)
    minimum -= padding
    maximum += padding

    def x_position(index: int) -> float:
        return left + index * plot_width / max(len(values) - 1, 1)

    def y_position(value: float) -> float:
        return top + (maximum - value) * plot_height / (maximum - minimum)

    points = " ".join(
        f"{x_position(index):.1f},{y_position(float(value)):.1f}"
        for index, value in enumerate(values)
    )
    area = (
        f"M {x_position(0):.1f},{height-bottom} "
        + " ".join(f"L {x_position(index):.1f},{y_position(float(value)):.1f}" for index, value in enumerate(values))
        + f" L {x_position(len(values)-1):.1f},{height-bottom} Z"
    )
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(chart_key)} performance chart" '
        'xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">',
        "<defs>"
        f'<linearGradient id="{gradient_id}" x1="0" x2="0" y1="0" y2="1">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="0.28"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0.02"/>'
        "</linearGradient></defs>",
    ]
    for tick in range(4):
        value = maximum - tick * (maximum - minimum) / 3
        y = y_position(value)
        parts.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#667085">'
            f"£{value:,.0f}</text>"
        )
    baseline_y = y_position(reference)
    parts.extend(
        [
            f'<line x1="{left}" y1="{baseline_y:.1f}" x2="{width-right}" y2="{baseline_y:.1f}" '
            'stroke="#77808f" stroke-width="1.2" stroke-dasharray="4 4"/>',
            f'<path d="{area}" fill="url(#{gradient_id})"/>',
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5" '
            'stroke-linejoin="round" stroke-linecap="round"/>',
            f'<circle cx="{x_position(len(values)-1):.1f}" cy="{y_position(float(values[-1])):.1f}" '
            f'r="4.5" fill="{color}" stroke="white" stroke-width="2"/>',
            f'<text x="{width-right}" y="{baseline_y-5:.1f}" text-anchor="end" font-size="10" fill="#667085">'
            f"Reference £{reference:,.2f}</text>",
        ]
    )
    label_indices = sorted({0, len(values) // 2, len(values) - 1})
    for index in label_indices:
        stamp = pd.Timestamp(curve.index[index])
        label = stamp.strftime("%H:%M") if len({pd.Timestamp(item).date() for item in curve.index}) == 1 else stamp.strftime("%b %d")
        parts.append(
            f'<text x="{x_position(index):.1f}" y="{height-8}" text-anchor="middle" '
            f'font-size="10" fill="#667085">{html.escape(label)}</text>'
        )
    parts.append("</svg>")
    st.markdown(
        f'<div style="overflow-x:auto">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def _recent_stock_tickers(records: list) -> list[str]:
    latest = records[-1] if records else None
    held = sorted(
        ticker for ticker, shares in (latest.positions.items() if latest is not None else [])
        if shares != 0
    )
    if held:
        return held
    recent = records[-5:]
    tickers = set()
    for record in recent:
        if record.executed is not None:
            tickers.update(fill.ticker for fill in record.executed.fills)
        for cycle in (record.decision, record.executed):
            if cycle is not None:
                for strategy in cycle.strategies:
                    tickers.update(signal.ticker for signal in strategy.signals)
    return sorted(tickers)


def _entry_prices(records: list) -> dict[str, float]:
    shares_by_ticker: dict[str, float] = {}
    basis_by_ticker: dict[str, float] = {}
    for record in records:
        if record.executed is None:
            continue
        for fill in record.executed.fills:
            shares = float(fill.quantity)
            held = shares_by_ticker.get(fill.ticker, 0.0)
            basis = basis_by_ticker.get(fill.ticker, 0.0)
            if fill.side == "buy":
                total = held + shares
                basis_by_ticker[fill.ticker] = (held * basis + shares * fill.price) / total if total else 0.0
                shares_by_ticker[fill.ticker] = total
            else:
                remaining = max(0.0, held - shares)
                shares_by_ticker[fill.ticker] = remaining
                if remaining == 0:
                    basis_by_ticker.pop(fill.ticker, None)
    return {ticker: basis_by_ticker[ticker] for ticker, shares in shares_by_ticker.items() if shares > 0 and ticker in basis_by_ticker}


def _render_individual_stock_performance(name: str, records: list) -> None:
    st.subheader("Individual Stock Performance")
    st.caption(f"{SLEEVE_LABELS[name]} · held stocks and recent ledger activity")
    tickers = _recent_stock_tickers(records)
    if not tickers:
        st.info("This sleeve has no current holdings or recent ledger trades/signals to chart.")
        return

    today = date.today()
    entry_prices = _entry_prices(records)
    columns = st.columns(2)
    try:
        with YFinanceClient() as market_data:
            client = GBPUSDDataClient(CachedDataClient(market_data))
            for index, ticker in enumerate(tickers):
                with columns[index % 2].container(border=True):
                    try:
                        facts = market_data.get_company_facts(ticker)
                        name_label = facts.name if facts is not None and facts.name else "Company name unavailable"
                    except YFinanceClientError as exc:
                        name_label = "Company name unavailable"
                        st.warning(f"{ticker}: company name lookup failed ({exc})")
                    try:
                        timeframe = _render_timeframe_pills(f"stock-timeframe-{name}-{ticker}")
                        start = _timeframe_start(timeframe, today)
                        if timeframe == "1D":
                            bars = client.get_prices(ticker, today.isoformat(), today.isoformat(), interval="minute")
                            if not bars:
                                bars = client.get_prices(ticker, start.isoformat(), today.isoformat())
                            daily_bars = client.get_prices(
                                ticker,
                                (today - timedelta(days=10)).isoformat(),
                                today.isoformat(),
                            )
                        else:
                            bars = client.get_prices(ticker, start.isoformat(), today.isoformat())
                            daily_bars = bars
                        snapshot = client.get_snapshot(ticker)
                    except (YFinanceClientError, ValueError) as exc:
                        st.error(f"{ticker}: market data unavailable ({exc})")
                        continue

                    if snapshot is not None:
                        current_price = snapshot.price
                    elif bars:
                        current_price = bars[-1].close
                    else:
                        st.warning(f"{ticker}: no current price data is available.")
                        continue

                    reference = entry_prices.get(ticker)
                    if reference is None:
                        quote_day = snapshot.time[:10] if snapshot is not None else today.isoformat()
                        previous_bars = [bar for bar in daily_bars if bar.time[:10] < quote_day]
                        reference = previous_bars[-1].close if previous_bars else (daily_bars[-1].close if daily_bars else current_price)
                    change = current_price - reference
                    percent = change / reference if reference else 0.0
                    st.markdown(f"### {html.escape(ticker)} · {html.escape(name_label)}")
                    _render_performance_change(current_price, change, percent)
                    st.caption(f"Compared with {'entry price' if ticker in entry_prices else 'previous close'}")
                    if bars:
                        stock_curve = pd.Series(
                            [bar.close for bar in bars],
                            index=pd.to_datetime([bar.time for bar in bars]),
                            dtype=float,
                        )
                        if snapshot is not None:
                            quote_time = pd.Timestamp(snapshot.time)
                            if quote_time >= stock_curve.index[-1]:
                                stock_curve.loc[quote_time] = current_price
                            elif quote_time.date() == stock_curve.index[-1].date():
                                stock_curve.iloc[-1] = current_price
                        _render_performance_area_chart(
                            stock_curve,
                            reference=reference,
                            chart_key=f"stock-{name}-{ticker}",
                        )
                    else:
                        st.info(f"{ticker}: no chart history is available for {timeframe}.")
    except (OSError, RuntimeError) as exc:
        st.error(f"Could not load market data for {SLEEVE_LABELS[name]} ({type(exc).__name__}): {exc}")


def _render_sleeve_ledger_details(sleeve_records: dict[str, list], directories: dict) -> None:
    tabs = st.tabs([SLEEVE_LABELS[name] for name in SLEEVE_NAMES])
    for tab, name in zip(tabs, SLEEVE_NAMES):
        with tab:
            records = sleeve_records[name]
            if not records:
                st.info(f"{SLEEVE_LABELS[name]}: no paper ledger yet; starting NAV is £{SLEEVE_CAPITAL:,.2f}.")
                continue
            record = records[-1]
            st.metric("Latest NAV", f"£{record.nav:,.2f}", f"{record.nav / SLEEVE_CAPITAL - 1:.2%}")
            st.markdown("**Holdings**")
            _render_html_table(_portfolio_table(record))
            st.markdown("**Latest signals**")
            signals = _signal_table(record)
            if signals.empty:
                st.info("No analyst signals were recorded for this session.")
            else:
                _render_html_table(signals)

            drip_events = [
                event for event in Ledger(directories[name]).events()
                if event.get("kind") == "DRIP_REINVEST"
            ] if name in directories else []
            total_reinvested = sum(event.get("amount_gbp", 0.0) for event in drip_events)
            st.metric("Dividends reinvested", f"£{total_reinvested:,.2f}")
            st.markdown("**Dividend reinvestment history**")
            if drip_events:
                _render_html_table(pd.DataFrame([
                    {
                        "Session": event["session"],
                        "Ex-date": event["ex_date"],
                        "Ticker": event["ticker"],
                        "Dividend reinvested (£)": event["amount_gbp"],
                        "Shares added": event["shares"],
                        "Price (£)": event["price_gbp"],
                    }
                    for event in reversed(drip_events)
                ]))
            else:
                st.info("No dividends have been reinvested yet.")

            trades = [
                {
                    "Session": item.session,
                    "Ticker": fill.ticker,
                    "Side": fill.side.title(),
                    "Shares": fill.quantity,
                    "Fill price (GBP)": fill.price,
                    "Notional (GBP)": fill.quantity * fill.price,
                }
                for item in reversed(records)
                if item.executed is not None
                for fill in item.executed.fills
            ]
            st.markdown("**Trade history**")
            if trades:
                _render_html_table(pd.DataFrame(trades))
            else:
                st.info("No paper trades have been filled yet.")


def _combined_nav_curve(sleeve_records: dict[str, list]) -> pd.DataFrame:
    """Align independently scheduled ledgers and fill unrecorded sleeves at baseline."""
    series = {}
    dates = set()
    for name in SLEEVE_NAMES:
        records = sleeve_records.get(name, [])
        if not records:
            continue
        index = pd.to_datetime([record.session for record in records])
        series[name.replace("-", " ").title()] = pd.Series(
            [record.nav for record in records],
            index=index,
        )
        dates.update(index)
    if not dates:
        return pd.DataFrame()
    index = pd.DatetimeIndex(sorted(dates))
    curve = pd.DataFrame(
        {name: values.reindex(index).ffill().fillna(SLEEVE_CAPITAL) for name, values in series.items()},
        index=index,
    )
    curve["Combined Total NAV"] = curve.sum(axis=1) + SLEEVE_CAPITAL * (len(SLEEVE_NAMES) - len(series))
    return curve[["Combined Total NAV", *series.keys()]]


def _render_buffett_screener() -> None:
    st.header("Buffett Stock Screener")
    st.caption("Current Yahoo Finance fundamentals for S&P 500 constituents: ROE > 15%, " "positive free cash flow, trailing P/E up to 25, and debt/equity up to 0.50.")
    top = st.number_input("Top candidates per cycle", min_value=1, max_value=25, value=10, step=1)
    scan, toggle = st.columns(2)
    if scan.button("Scan S&P 500", key="scan_buffett"):
        try:
            with st.spinner("Screening S&P 500 fundamentals..."):
                with YFinanceClient() as market_data:
                    candidates, failures = screen_constituents(
                        load_constituents(markets=("US",)),
                        top=int(top),
                        client=market_data,
                    )
            st.session_state["buffett_candidates"] = candidates
            st.session_state["buffett_scan_failures"] = failures
        except Exception as exc:
            st.error(f"Screen failed ({type(exc).__name__}): {exc}")

    running = auto_trader_is_running()
    if toggle.button(
        "Stop Continuous Auto-Trader" if running else "Start Continuous Auto-Trader",
        type="primary",
        key="toggle_buffett_auto_trader",
    ):
        try:
            if running:
                if stop_auto_trader():
                    st.success("Stop requested; the worker will finish its current paper cycle.")
                else:
                    st.info("The auto-trader is not running.")
            else:
                if not os.environ.get("GOOGLE_API_KEY"):
                    raise ValueError("Set GOOGLE_API_KEY in Codespaces secrets or .env first.")
                pid = start_auto_trader(int(top))
                st.success(f"Continuous paper trading started (worker pid {pid}).")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Auto-trader action failed ({type(exc).__name__}): {exc}")
    st.caption("The worker screens and advances four isolated paper sleeves for each due market session. " "Gemini 3.5 Flash Lite calls are paced four seconds apart, and deterministic risk limits apply to every sleeve.")
    if auto_trader_is_running():
        st.success("Continuous Auto-Trader is running.")
    else:
        st.info("Continuous Auto-Trader is stopped.")

    candidates = st.session_state.get("buffett_candidates", [])
    failures = st.session_state.get("buffett_scan_failures", 0)
    if candidates:
        st.caption(f"{failures} lookup failures; current fundamentals are not point-in-time historical data.")
        table = pd.DataFrame(
            [
                {
                    "Ticker": candidate.ticker,
                    "Company": candidate.name,
                    "ROE": candidate.roe,
                    "Trailing P/E": candidate.trailing_pe,
                    "Debt / equity": candidate.debt_to_equity,
                    "Free cash flow": candidate.free_cash_flow,
                    "Score": candidate.score,
                }
                for candidate in candidates
            ]
        )
        _render_html_table(table)
    elif "buffett_candidates" in st.session_state:
        st.warning("No companies met all screening criteria.")


def _run_backtest(
    spec: FundSpec,
    model_id: str,
    tickers: list[str],
    start: date,
    end: date,
):
    with YFinanceClient() as market_data:
        client = GBPUSDDataClient(CachedDataClient(market_data))
        fund = build_fund(spec, model_id, blind=True)
        result = backtest_fund(
            fund,
            start.isoformat(),
            end.isoformat(),
            client,
            tickers,
        )
    return result, save_result(result)


def _run_paper(spec: FundSpec, model_id: str, tickers: list[str], fund_name: str):
    directory = PAPER_DIR / fund_name
    if directory.exists():
        deployed = load_deployed(directory)
        if deployed.spec != spec or deployed.universe != tickers:
            raise ValueError(f"Paper fund {fund_name!r} already exists with a different mandate or ticker list. " "Choose a new fund name or restore its original settings.")
    else:
        deploy(fund_name, spec, tickers)

    with YFinanceClient() as market_data:
        client = GBPUSDDataClient(CachedDataClient(market_data))
        return tick(
            directory,
            client,
            build_fund=lambda deployed_spec: build_fund(deployed_spec, model_id),
        )


def main() -> None:
    apply_credentials()
    st.set_page_config(page_title="AI Hedge Fund Dashboard", layout="wide")
    st.markdown(
        """
        <style>
        .stButton button { min-height: 3.2rem; font-size: 1.05rem; width: 100%; }
        [class*="st-key-performance-timeframe-pills-"] .stButton button { min-height: 2rem; border-radius: 999px; }
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input { min-height: 2.8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("AI Hedge Fund Dashboard")
    st.caption("Research and simulated paper trading powered by the existing hedge_fund engine.")
    st.info("Paper mode uses a simulated broker; it does not place live trades. Market data is provided by Yahoo Finance.")

    _render_performance_tracker()
    _render_buffett_screener()

    models = [model_id for _, model_id, provider in load_api_models() if provider == "Google"]
    if DEFAULT_MODEL not in models:
        models.insert(0, DEFAULT_MODEL)
    selected_model = st.selectbox(
        "Gemini model",
        models,
        index=models.index(DEFAULT_MODEL),
    )
    if not os.environ.get("GOOGLE_API_KEY"):
        st.warning("Set GOOGLE_API_KEY in the Codespaces environment or in .env before running an agent.")

    agents = [name for name, model_class in ALPHA_MODEL_REGISTRY.items() if issubclass(model_class, LLMAgent)]
    selected_agents = st.multiselect(
        "Investor agents",
        agents,
        default=[name for name in DEFAULT_AGENTS if name in agents],
        format_func=lambda name: name.replace("_", " ").title(),
    )
    left, right = st.columns(2)
    with left:
        tickers_text = st.text_input("Tickers (comma-separated)", "AAPL, MSFT")
        capital = st.number_input(
            "Starting capital (£)",
            min_value=1_000.0,
            value=100_000.0,
            step=5_000.0,
        )
    mode = st.radio("Run type", ["Backtest", "Paper trading"], horizontal=True)
    start = end = None
    fund_name = None
    if mode == "Backtest":
        with right:
            end = st.date_input("Backtest end", value=date.today() - timedelta(days=1))
            start = st.date_input("Backtest start", value=date.today() - timedelta(days=91))
    else:
        with right:
            fund_name = st.text_input("Paper fund name", "streamlit-paper")

    run_clicked = st.button(
        "Run backtest" if mode == "Backtest" else "Run paper session",
        type="primary",
    )
    if run_clicked:
        try:
            if not selected_agents:
                raise ValueError("Select at least one investor agent.")
            if not os.environ.get("GOOGLE_API_KEY"):
                raise ValueError("GOOGLE_API_KEY is not set; add it to Codespaces secrets or .env.")
            tickers = normalize_universe(tickers_text.split(","))
            name = fund_name.strip() if fund_name is not None else "streamlit-backtest"
            spec = build_spec(name, selected_agents, capital)
            if mode == "Backtest":
                if start is None or end is None or start >= end:
                    raise ValueError("Backtest start must be before its end.")
                with st.spinner("Running historical backtest..."):
                    result, saved_path = _run_backtest(spec, selected_model, tickers, start, end)
                st.session_state["dashboard_result"] = (result, True, str(saved_path))
            else:
                with st.spinner("Running one paper session..."):
                    try:
                        result = _run_paper(spec, selected_model, tickers, name)
                    except NothingDue as exc:
                        st.info(f"No new paper session is due yet. Saved history is shown below. {exc}")
                    else:
                        st.success(f"Recorded paper session {result.session}.")
        except Exception as exc:
            st.error(f"Run failed ({type(exc).__name__}): {exc}")

    if mode == "Paper trading":
        _render_paper_history()
    else:
        saved_result = st.session_state.get("dashboard_result")
        if saved_result is not None:
            _render_results(saved_result[0], backtest=True, saved_path=saved_result[2])


if __name__ == "__main__":
    main()
