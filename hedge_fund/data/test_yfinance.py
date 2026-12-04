import pandas as pd
import pytest

from hedge_fund.data.yfinance import YFinanceClient, YFinanceClientError

_DATES = pd.to_datetime(
    [
        "2025-09-30",
        "2025-06-30",
        "2025-03-31",
        "2024-12-31",
        "2024-09-30",
        "2024-06-30",
        "2024-03-31",
        "2023-12-31",
    ]
)


class FakeTicker:
    def __init__(self, symbol):
        self.symbol = symbol
        self.session = None
        self.calls = []
        self.quarterly_income_stmt = pd.DataFrame(
            {
                period: {
                    "Net Income": 10_000_000,
                    "Total Revenue": 100_000_000,
                    "Gross Profit": 50_000_000,
                    "Operating Income": 20_000_000,
                    "Diluted EPS": 1.0,
                }
                for period in _DATES
            }
        )
        self.quarterly_balance_sheet = pd.DataFrame(
            {
                period: {
                    "Stockholders Equity": 100_000_000,
                    "Total Debt": 20_000_000,
                    "Total Assets": 200_000_000,
                    "Current Assets": 60_000_000,
                    "Current Liabilities": 30_000_000,
                }
                for period in _DATES
            }
        )
        self.quarterly_cashflow = pd.DataFrame({period: {"Free Cash Flow": 5_000_000} for period in _DATES})

    def get_info(self):
        return {
            "shortName": "Example Co",
            "returnOnEquity": 0.4,
            "debtToEquity": 20.0,
            "freeCashflow": 20_000_000,
            "marketCap": 1_000_000_000,
            "trailingPE": 18.0,
            "sharesOutstanding": 10_000_000,
            "revenueGrowth": 0.12,
            "operatingMargins": 0.2,
            "dividendYield": 0.04,
            "payoutRatio": 0.5,
            "currency": "USD",
        }

    def history(self, **kwargs):
        self.calls.append(kwargs)
        index = pd.to_datetime(["2025-01-02", "2025-01-03"])
        return pd.DataFrame(
            {"Open": [10, 11], "High": [12, 13], "Low": [9, 10], "Close": [11, 12], "Volume": [100, 200]},
            index=index,
        )


def _client():
    tickers = {}

    def factory(symbol):
        if symbol not in tickers:
            tickers[symbol] = FakeTicker(symbol)
        return tickers[symbol]

    return YFinanceClient(ticker_factory=factory), tickers


def test_prices_are_inclusive_on_requested_end_and_use_yahoo_end_exclusive():
    client, tickers = _client()
    prices = client.get_prices("TEST", "2025-01-02", "2025-01-02")
    assert len(prices) == 1
    assert prices[0].close == 11
    assert tickers["TEST"].calls[0]["end"] == "2025-01-03"


def test_london_prices_are_converted_from_pence_to_pounds():
    client, tickers = _client()
    tickers["TEST.L"] = FakeTicker("TEST.L")
    tickers["TEST.L"].get_info = lambda: {"currency": "GBp"}
    prices = client.get_prices("TEST.L", "2025-01-02", "2025-01-02")
    assert prices[0].close == 0.11


def test_dividends_are_filtered_by_ex_date_in_a_half_open_interval():
    client, tickers = _client()
    ticker = client._ticker("TEST")
    ticker.dividends = pd.Series(
        [0.25, 0.5, 0.75],
        index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05"]),
    )

    assert client.get_dividends("TEST", "2025-01-01", "2025-01-04") == [("2025-01-02", 0.5)]


def test_current_buffett_metrics_normalize_yahoo_debt_ratio():
    client, _ = _client()
    facts = client.get_buffett_fundamentals("TEST")
    assert facts.name == "Example Co"
    assert facts.return_on_equity == 0.4
    assert facts.debt_to_equity == 0.2
    assert facts.free_cash_flow == 20_000_000
    assert facts.trailing_pe == 18.0
    assert facts.revenue_growth == 0.12
    assert facts.operating_margin == 0.2
    assert facts.dividend_yield == 0.04
    assert facts.payout_ratio == 0.5


def test_quarterly_metrics_filter_using_conservative_estimated_filing_date():
    client, _ = _client()
    metrics = client.get_financial_metrics("TEST", "2025-11-30", limit=4)
    assert [row.report_period for row in metrics] == [
        "2025-09-30",
        "2025-06-30",
        "2025-03-31",
        "2024-12-31",
    ]
    assert metrics[0].filing_date == "2025-11-14"
    assert metrics[0].return_on_equity == pytest.approx(0.4)
    assert metrics[0].debt_to_equity == pytest.approx(0.2)
    assert metrics[0].free_cash_flow_per_share == pytest.approx(2.0)
    assert client.get_financial_metrics("TEST", "2025-10-01", limit=4)[0].report_period == "2025-06-30"


def test_provider_failures_are_raised_with_ticker_context():
    client, _ = _client()

    def fail(**kwargs):
        raise OSError("network unavailable")

    client._ticker("TEST").history = fail
    with pytest.raises(YFinanceClientError, match="history failed for TEST"):
        client.get_prices("TEST", "2025-01-02", "2025-01-02")
