from contextlib import nullcontext
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import streamlit_app
from hedge_fund.data.models import Price, PriceSnapshot


def test_nav_chart_is_rendered_as_svg_html(monkeypatch):
    rendered = []
    monkeypatch.setattr(streamlit_app.st, "markdown", lambda body, **kwargs: rendered.append((body, kwargs)))
    curve = pd.DataFrame(
        {"Fund NAV": [100_000, 101_000], "SPY": [100_000, 100_500]},
        index=pd.to_datetime(["2026-01-02", "2026-01-05"]),
    )

    streamlit_app._render_svg_line_chart(curve)

    body, options = rendered[0]
    assert "<svg " in body
    assert "<polyline " in body
    assert "Fund NAV" in body and "SPY" in body
    assert "£100,000" in body
    assert options["unsafe_allow_html"] is True


def test_combined_nav_curve_uses_baseline_for_sleeves_without_history():
    record = SimpleNamespace(session="2026-01-02", nav=26_000.0)

    curve = streamlit_app._combined_nav_curve({"sleeve-1-usa": [record]})

    assert curve.loc[pd.Timestamp("2026-01-02"), "Combined Total NAV"] == 101_000
    assert curve.loc[pd.Timestamp("2026-01-02"), "Sleeve 1 Usa"] == 26_000


class FakeStreamlit:
    def __init__(self, clicked_key=None):
        self.clicked_key = clicked_key
        self.session_state = {}
        self.markdown_bodies = []
        self.buttons = []
        self.headings = []

    def columns(self, count):
        return [FakeColumn(self) for _ in range(count)]

    def tabs(self, labels):
        return [FakeColumn(self) for _ in labels]

    def container(self, **_kwargs):
        return nullcontext()

    def markdown(self, body, **_kwargs):
        self.markdown_bodies.append(body)

    def header(self, text):
        self.headings.append(text)

    def subheader(self, text):
        self.headings.append(text)

    def caption(self, _text):
        return None

    def metric(self, *_args, **_kwargs):
        return None

    def info(self, _text):
        return None

    def warning(self, _text):
        return None

    def error(self, _text):
        return None

    def button(self, label, key=None, **_kwargs):
        self.buttons.append((label, key))
        return key == self.clicked_key


class FakeColumn:
    def __init__(self, owner):
        self.owner = owner

    def container(self, **_kwargs):
        return nullcontext()

    def button(self, label, key=None, **kwargs):
        return self.owner.button(label, key, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def test_performance_tracker_renders_four_cards_and_drills_into_selected_stocks(monkeypatch, tmp_path):
    ui = FakeStreamlit(clicked_key="view-stocks-sleeve-1-usa")
    monkeypatch.setattr(streamlit_app, "st", ui)
    today = date.today()
    yesterday = today - timedelta(days=1)
    record = SimpleNamespace(
        session=yesterday.isoformat(),
        nav=26_000.0,
        positions={"AAA": 10},
        cash=25_200.0,
        marks={"AAA": 80.0},
        executed=SimpleNamespace(
            fills=[SimpleNamespace(ticker="AAA", side="buy", quantity=10, price=80.0)],
            strategies=[],
        ),
        decision=None,
    )
    directories = [tmp_path / "sleeve-1-usa"]
    monkeypatch.setattr(streamlit_app, "list_deployed", lambda _root: directories)

    class FakeLedger:
        def __init__(self, directory):
            self.directory = directory

        def records(self):
            return [record] if self.directory.name == "sleeve-1-usa" else []

        def events(self):
            return []

    monkeypatch.setattr(streamlit_app, "Ledger", FakeLedger)
    monkeypatch.setattr(streamlit_app, "CachedDataClient", lambda client: client)
    monkeypatch.setattr(streamlit_app, "GBPUSDDataClient", lambda client: client)

    class FakeMarketData:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def get_company_facts(self, _ticker):
            return SimpleNamespace(name="Example Company")

        def get_prices(self, ticker, start_date, end_date, interval="day", interval_multiplier=1):
            if interval == "minute":
                return [Price(open=100, high=100, low=100, close=100, volume=10, time=f"{today.isoformat()}T15:00:00Z")]
            return [
                Price(open=80, high=80, low=80, close=80, volume=10, time=f"{yesterday.isoformat()}T16:00:00Z"),
            ]

        def get_snapshot(self, ticker):
            return PriceSnapshot(
                ticker=ticker,
                price=100,
                time=f"{today.isoformat()}T15:00:00Z",
            )

    monkeypatch.setattr(streamlit_app, "YFinanceClient", FakeMarketData)

    streamlit_app._render_performance_tracker()

    assert "All 4 Sleeves Overview" in ui.headings
    for label in ("Sleeve 1 USA", "Sleeve 2 UK", "Sleeve 3 AI", "Sleeve 4 Dividends"):
        assert any(label in body for body in ui.markdown_bodies)
    assert sum(label == "View Individual Stocks" for label, _ in ui.buttons) == 4
    assert sum(key and key.startswith("sleeve-timeframe-") for _, key in ui.buttons) == 24
    assert "Individual Stock Performance" in ui.headings
    assert any("Example Company" in body for body in ui.markdown_bodies)
    assert any("Reference £80.00" in body for body in ui.markdown_bodies)
    stock_chart = next(body for body in ui.markdown_bodies if 'aria-label="stock-sleeve-1-usa-AAA performance chart"' in body)
    assert "<linearGradient" in stock_chart
    assert 'stroke-dasharray="4 4"' in stock_chart
    assert "<circle " in stock_chart
    assert ui.session_state["performance_selected_sleeve"] == "sleeve-1-usa"


def test_cash_sleeve_drilldown_uses_recent_trades_and_signals():
    signal = SimpleNamespace(ticker="AAA")
    record = SimpleNamespace(
        positions={},
        executed=SimpleNamespace(
            fills=[SimpleNamespace(ticker="BBB", side="sell", quantity=1, price=10)],
            strategies=[],
        ),
        decision=SimpleNamespace(
            strategies=[SimpleNamespace(signals=[signal])],
        ),
    )

    assert streamlit_app._recent_stock_tickers([record]) == ["AAA", "BBB"]
