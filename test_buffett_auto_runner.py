from types import SimpleNamespace

import buffett_auto_runner
from discover_buffett_stocks import Candidate
from hedge_fund.data.models import Price
from hedge_fund.data.yfinance import BuffettFundamentals


def test_once_mode_runs_one_cycle_and_exits(monkeypatch, capsys):
    calls = []

    def run_cycle(*, top):
        calls.append(top)
        return None

    monkeypatch.setattr(buffett_auto_runner, "run_cycle", run_cycle)

    assert buffett_auto_runner.main(["--once", "--top", "7"]) == 0
    assert calls == [7]
    assert "No ledger changes" in capsys.readouterr().out


def test_runner_modes_are_mutually_exclusive():
    try:
        buffett_auto_runner._parser().parse_args(["--once", "--continuous"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("runner should reject selecting both modes")


def test_four_sleeves_have_equal_capital_and_requested_analysts():
    specs = [buffett_auto_runner.build_sleeve_spec(name) for name in buffett_auto_runner.SLEEVE_NAMES]

    assert sum(spec.capital for spec in specs) == 100_000
    assert [spec.capital for spec in specs] == [25_000] * 4
    assert [[model.name for model in spec.strategies[0].models] for spec in specs] == [
        ["buffett", "munger"],
        ["buffett", "graham"],
        ["cathie_wood", "munger"],
        ["graham", "buffett"],
    ]
    assert [spec.benchmark for spec in specs] == ["SPY", "^FTSE", "SPY", "SPY"]


def test_one_cycle_deploys_and_ticks_four_independent_ledgers(monkeypatch, tmp_path):
    deployments = []
    ticks = []
    tick_clients = []
    sleeps = []

    class FakeMarketData:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(buffett_auto_runner, "apply_credentials", lambda: None)
    monkeypatch.setattr(buffett_auto_runner, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(buffett_auto_runner, "YFinanceClient", FakeMarketData)
    monkeypatch.setattr(buffett_auto_runner, "CachedDataClient", lambda client: client)
    monkeypatch.setattr(buffett_auto_runner, "next_session", lambda *_args: "2026-01-02")
    monkeypatch.setattr(
        buffett_auto_runner,
        "screen_sleeve",
        lambda *_args, **_kwargs: ([Candidate("AAA", "Example", "US", 0.2, 0.1, 1, 10, 0.2)], 0),
    )
    monkeypatch.setattr(
        buffett_auto_runner,
        "deploy",
        lambda name, spec, tickers, root: deployments.append((name, spec, tickers, root)),
    )

    def fake_tick(directory, data, **_kwargs):
        ticks.append(directory.name)
        tick_clients.append(data)
        return SimpleNamespace(session="2026-01-02", nav=25_000)

    monkeypatch.setattr(buffett_auto_runner, "tick", fake_tick)
    monkeypatch.setattr(buffett_auto_runner.time, "sleep", lambda seconds: sleeps.append(seconds))

    records = buffett_auto_runner.run_cycle()

    assert set(records) == set(buffett_auto_runner.SLEEVE_NAMES)
    assert [deployment[0] for deployment in deployments] == list(buffett_auto_runner.SLEEVE_NAMES)
    assert [deployment[1].capital for deployment in deployments] == [25_000] * 4
    assert ticks == list(buffett_auto_runner.SLEEVE_NAMES)
    assert sleeps == [60, 60, 60]
    assert all(isinstance(client, buffett_auto_runner.GBPUSDDataClient) for client in tick_clients)


def test_currency_data_client_converts_usd_prices_to_gbp_by_session_and_keeps_uk_prices():
    def price(day, close):
        return Price(open=close, high=close, low=close, close=close, volume=10, time=f"{day}T16:00:00+00:00")

    class FakeData:
        def get_prices(self, ticker, *_args):
            if ticker == "ABC.L":
                return [price("2026-01-02", 10), price("2026-01-05", 11)]
            if ticker == "GBPUSD=X":
                return [price("2026-01-02", 1.25), price("2026-01-05", 1.30)]
            return [price("2026-01-02", 100), price("2026-01-05", 130)]

    client = buffett_auto_runner.GBPUSDDataClient(FakeData())
    uk_prices = client.get_prices("ABC.L", "2026-01-02", "2026-01-05")
    us_prices = client.get_prices("ABC", "2026-01-02", "2026-01-05")

    assert [bar.close for bar in uk_prices] == [10, 11]
    assert [bar.close for bar in us_prices] == [80, 100]


def test_currency_data_client_converts_usd_snapshots_with_live_fx_and_keeps_uk():
    from hedge_fund.data.models import PriceSnapshot

    class FakeData:
        def get_snapshot(self, ticker):
            if ticker == "GBPUSD=X":
                return PriceSnapshot(ticker=ticker, price=1.25, time="2026-01-02T16:00:00Z", day_change=0.05)
            return PriceSnapshot(ticker=ticker, price=100, time="2026-01-02T16:00:00Z", day_change=10)

    client = buffett_auto_runner.GBPUSDDataClient(FakeData())
    us_snapshot = client.get_snapshot("ABC")
    uk_snapshot = client.get_snapshot("ABC.L")

    assert us_snapshot.price == 80
    assert us_snapshot.day_change == 80 - (90 / 1.2)
    assert uk_snapshot.price == 100


def test_ai_and_dividend_screens_apply_growth_margin_payout_and_rank_rules(monkeypatch):
    monkeypatch.setattr(
        buffett_auto_runner,
        "load_constituents",
        lambda **_kwargs: {"UK": [("AAA.L", "Dynamic UK Co")]},
    )

    class FakeClient:
        def get_buffett_fundamentals(self, ticker):
            if ticker == "NVDA":
                return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 30, 0.2, 0.3)
            if ticker == "JNJ":
                return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 18, dividend_yield=0.03, payout_ratio=0.75)
            if ticker == "KO":
                return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 18, dividend_yield=0.04, payout_ratio=0.5)
            if ticker == "AAA.L":
                return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 18, dividend_yield=0.06, payout_ratio=0.5)
            if ticker == "PEP":
                return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 18, dividend_yield=0.08, payout_ratio=0.76)
            if ticker == "MCD":
                return BuffettFundamentals(ticker, ticker, 0, 0, 0, 1000, 18, dividend_yield=0.1, payout_ratio=0.5)
            return BuffettFundamentals(ticker, ticker, 0.2, 0.2, 100, 1000, 18)

    ai, _ = buffett_auto_runner.screen_sleeve("sleeve-3-ai", top=10, client=FakeClient())
    dividends, _ = buffett_auto_runner.screen_sleeve("sleeve-4-dividends", top=10, client=FakeClient())

    assert [candidate.ticker for candidate in ai] == ["NVDA"]
    assert [candidate.ticker for candidate in dividends] == ["AAA.L", "KO", "JNJ"]
    assert [candidate.score for candidate in dividends] == [0.06, 0.04, 0.03]


def test_dividends_reinvest_into_the_same_stock_in_gbp(tmp_path):
    from hedge_fund.brokers.models import Order
    from hedge_fund.brokers.paper import PaperBroker

    def price(day, close):
        return Price(open=close, high=close, low=close, close=close, volume=10, time=f"{day}T16:00:00+00:00")

    class FakeData:
        def get_prices(self, ticker, start_date, end_date, **_kwargs):
            if ticker == "GBPUSD=X":
                return [price("2026-01-02", 1.25), price("2026-01-03", 1.2)]
            close = {"KO": 42, "NG.L": 11}[ticker]
            return [price("2026-01-05", close)]

    class FakeDividends:
        def get_dividends(self, ticker, start_date, end_date):
            return {
                "KO": [("2026-01-02", 0.5)],
                "NG.L": [("2026-01-03", 25)],
            }[ticker]

    broker = PaperBroker.create(tmp_path / "broker.json", 10_000)
    broker.place_order(Order(ticker="KO", side="buy", quantity=10, price=40))
    broker.place_order(Order(ticker="NG.L", side="buy", quantity=5, price=10))
    state = SimpleNamespace(last_session="2026-01-01", positions={"KO": 10, "NG.L": 5})
    record = SimpleNamespace(
        session="2026-01-05",
        positions={"KO": 10, "NG.L": 5},
        marks={"KO": 42, "NG.L": 11},
        cash=broker.cash(),
        nav=0,
        hash="",
        compute_hash=lambda: "updated",
    )

    events = buffett_auto_runner._dividend_drips(record, broker, state, FakeData(), FakeDividends())

    assert [event["ticker"] for event in events] == ["KO", "NG.L"]
    assert [event["amount_gbp"] for event in events] == [4.0, 1.25]
    assert broker.positions()["KO"].shares == 10 + 4 / 42
    assert broker.positions()["NG.L"].shares == 5 + 1.25 / 11
    assert broker.cash() == 9_550
    assert record.nav == 9_550 + (10 + 4 / 42) * 42 + (5 + 1.25 / 11) * 11
    assert record.hash == "updated"
