import os

import pandas as pd

from discover_buffett_stocks import (
    _qualify,
    _yahoo_symbol,
    Candidate,
    load_constituents,
    screen_constituents,
    start_paper_funds,
)
from hedge_fund.data import BuffettFundamentals


def test_market_symbols_map_to_yahoo_ticker_format():
    assert _yahoo_symbol("BRK.B", "US") == "BRK-B"
    assert _yahoo_symbol("BA.", "UK") == "BA.L"
    assert _yahoo_symbol("BT.A", "UK") == "BT-A.L"


def test_qualification_requires_all_buffett_thresholds():
    facts = BuffettFundamentals("TEST", "Test Co", 0.2, 0.3, 10, 100, 18)
    assert _qualify(facts, "US", "Test Co") is not None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.15, 0.3, 10, 100, 18), "US", "Test") is None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.51, 10, 100, 18), "US", "Test") is None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.3, 0, 100, 18), "US", "Test") is None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.3, 10, 100, 26), "US", "Test") is None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.3, 10, 100, 25), "US", "Test") is not None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.3, 10, 100, 0), "US", "Test") is None
    assert _qualify(BuffettFundamentals("TEST", "Test", 0.2, 0.3, 10, 100), "US", "Test") is None


def test_screen_ranks_qualifiers_and_limits_top_count():
    class FakeClient:
        def get_buffett_fundamentals(self, ticker):
            return BuffettFundamentals(ticker, ticker, {"A": 0.2, "B": 0.3, "C": 0.25}[ticker], 0.2, 10, 100, 18)

    candidates, failures = screen_constituents({"US": [("A", "A"), ("B", "B"), ("C", "C")]}, top=2, client=FakeClient())
    assert failures == 0
    assert [row.ticker for row in candidates] == ["B", "C"]


def test_load_constituents_handles_sp500_and_ftse_tables(monkeypatch):
    tables = [
        pd.DataFrame({"Symbol": ["BRK.B"], "Security": ["Berkshire"]}),
        pd.DataFrame({"EPIC": ["BA."], "Company": ["BAE"]}),
    ]
    monkeypatch.setattr(
        "discover_buffett_stocks.pd.read_html",
        lambda url, **kwargs: tables[:1] if "S%26P" in url else tables[1:],
    )
    assert load_constituents() == {
        "US": [("BRK-B", "Berkshire")],
        "UK": [("BA.L", "BAE")],
    }


def test_paper_funds_use_gemini_and_separate_benchmarks(monkeypatch, tmp_path):
    from hedge_fund import paper

    deployed = []
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(paper, "deploy", lambda name, spec, tickers, root: deployed.append((spec, tickers)) or tmp_path / name)
    monkeypatch.setattr(paper, "spawn_runner", lambda directory: 123)
    monkeypatch.setattr(paper, "is_running", lambda directory: True)
    candidates = [
        Candidate("AAA", "US Co", "US", 0.2, 0.1, 100, 1000, 0.2),
        Candidate("BBB.L", "UK Co", "UK", 0.2, 0.1, 100, 1000, 0.2),
    ]

    started = start_paper_funds(candidates, "test")

    assert len(started) == 2
    assert [spec.benchmark for spec, _ in deployed] == ["SPY", "^FTSE"]
    assert [tickers for _, tickers in deployed] == [["AAA"], ["BBB.L"]]
    assert os.environ["HEDGE_FUND_LLM_MODEL"] == "gemini-3.5-flash-lite"


def test_auto_fund_refreshes_candidates_without_resetting_its_paper_book(tmp_path):
    from buffett_auto_runner import AUTO_FUND_NAME, _update_universe, build_spec
    from hedge_fund.paper import deploy, load_deployed

    directory = deploy(AUTO_FUND_NAME, build_spec(), ["AAA"], root=tmp_path)
    candidate = Candidate("BBB", "New Co", "US", 0.2, 0.1, 100, 1000, 0.2, 18)

    _update_universe(directory, [candidate])

    deployed = load_deployed(directory)
    assert deployed.universe == ["BBB"]
    assert deployed.spec.strategies[0].model_weights == {"buffett": 1.0, "munger": 1.0}
    assert deployed.spec.capital == 100_000
