"""Yahoo Finance fallback tests, kept deterministic by monkeypatching yfinance."""

from types import SimpleNamespace

import pandas as pd

from hedge_fund.data.yfinance_client import YFinanceClient


def test_prices_convert_yahoo_history_to_price_models(monkeypatch):
    frame = pd.DataFrame(
        {"Open": [10], "High": [12], "Low": [9], "Close": [11], "Volume": [100]},
        index=pd.DatetimeIndex(["2024-01-02"], tz="UTC"),
    )
    monkeypatch.setattr("hedge_fund.data.yfinance_client.yf.Ticker", lambda ticker: SimpleNamespace(
        history=lambda **kwargs: frame,
    ))
    rows = YFinanceClient().get_prices("TEST", "2024-01-01", "2024-02-01")
    assert len(rows) == 1
    assert (rows[0].open, rows[0].close, rows[0].volume) == (10, 11, 100)


def test_metrics_convert_yahoo_ratio_conventions(monkeypatch):
    instrument = SimpleNamespace(info={
        "returnOnEquity": 0.2, "debtToEquity": 50, "trailingPE": 12,
        "marketCap": 1000, "freeCashflow": 100, "longName": "Test Corp",
    })
    monkeypatch.setattr("hedge_fund.data.yfinance_client.yf.Ticker", lambda ticker: instrument)
    client = YFinanceClient()
    metrics = client.get_financial_metrics("TEST", "2025-01-01")
    facts = client.get_company_facts("TEST")
    assert metrics[0].return_on_equity == 0.2
    assert metrics[0].debt_to_equity == 0.5
    assert metrics[0].free_cash_flow_yield == 0.1
    assert facts.name == "Test Corp"
