"""Free Yahoo Finance adapter for the DataClient market-data subset.

Yahoo Finance is an unofficial source: availability, rate limits, coverage,
and historical values can change without notice. Its current fundamentals are
not point-in-time; do not use them to make historical backtests look-ahead-free.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from math import isfinite
from typing import Any

import pandas as pd
import yfinance as yf

from hedge_fund.data.models import CompanyFacts, FinancialMetrics, Price, PriceSnapshot
from hedge_fund.data.screener import SCREEN_LIMIT, ScreenerFields


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isfinite(result) else None


def _as_date(value: Any) -> str:
    if value is None or pd.isna(value):
        return date.today().isoformat()
    return pd.Timestamp(value).date().isoformat()


class YFinanceClient:
    """Yahoo Finance backed implementation of the project's DataClient."""

    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout

    @staticmethod
    def _ticker(ticker: str):
        return yf.Ticker(ticker.strip().upper())

    def get_prices(self, ticker, start_date, end_date, interval="day", interval_multiplier=1):
        interval_names = {
            "minute": "1m", "hour": "1h", "day": "1d", "week": "1wk", "month": "1mo",
        }
        base_interval = interval_names.get(interval, interval)
        multiplier = max(1, int(interval_multiplier or 1))
        if base_interval in {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}:
            if multiplier > 1:
                base_interval = f"{multiplier}{'m' if base_interval.endswith('m') else 'h'}"
        elif multiplier > 1:
            base_interval = {"1d": "1d", "1wk": "1wk", "1mo": "1mo"}.get(base_interval, base_interval)

        frame = self._ticker(ticker).history(
            start=start_date, end=end_date, interval=base_interval,
            auto_adjust=False, actions=False, raise_errors=True,
        )
        if frame is None or frame.empty:
            return []
        result = []
        for timestamp, row in frame.iterrows():
            values = {name: _number(row.get(name)) for name in ("Open", "High", "Low", "Close", "Volume")}
            if any(values[name] is None for name in ("Open", "High", "Low", "Close")):
                continue
            result.append(Price(
                open=values["Open"], high=values["High"], low=values["Low"],
                close=values["Close"], volume=int(values["Volume"] or 0),
                time=pd.Timestamp(timestamp).isoformat(),
            ))
        return result

    def get_snapshot(self, ticker):
        instrument = self._ticker(ticker)
        fast = instrument.fast_info
        price = _number(fast.get("lastPrice")) if fast else None
        if price is None:
            price = _number((instrument.info or {}).get("currentPrice"))
        if price is None:
            return None
        previous = _number(fast.get("previousClose")) if fast else None
        change = price - previous if previous is not None else None
        return PriceSnapshot(
            ticker=ticker.upper(), price=price,
            time=datetime.now(timezone.utc).isoformat(),
            day_change=change,
            day_change_percent=change / previous if change is not None and previous else None,
        )

    def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
        instrument = self._ticker(ticker)
        info = instrument.info or {}
        report_period = _as_date(info.get("mostRecentQuarter"))
        filing_date = _as_date(info.get("lastFiscalYearEnd"))
        roe = _number(info.get("returnOnEquity"))
        debt_equity = _number(info.get("debtToEquity"))
        if debt_equity is not None:
            # Yahoo reports debtToEquity in percent, while the app uses a ratio.
            debt_equity /= 100.0
        pe = _number(info.get("trailingPE"))
        market_cap = _number(info.get("marketCap"))
        fcf = _number(info.get("freeCashflow"))
        return [FinancialMetrics(
            ticker=ticker.upper(), report_period=report_period, filing_date=filing_date,
            period=period, currency=info.get("currency"), market_cap=market_cap,
            price_to_earnings_ratio=pe, return_on_equity=roe,
            debt_to_equity=debt_equity,
            free_cash_flow_yield=(fcf / market_cap if fcf is not None and market_cap else None),
            free_cash_flow_per_share=(fcf / _number(info.get("sharesOutstanding"))
                                      if fcf is not None and _number(info.get("sharesOutstanding")) else None),
            net_margin=_number(info.get("profitMargins")),
            gross_margin=_number(info.get("grossMargins")),
            operating_margin=_number(info.get("operatingMargins")),
            earnings_per_share=_number(info.get("trailingEps")),
            book_value_per_share=_number(info.get("bookValue")),
            current_ratio=_number(info.get("currentRatio")),
            quick_ratio=_number(info.get("quickRatio")),
            revenue_growth=_number(info.get("revenueGrowth")),
            earnings_growth=_number(info.get("earningsGrowth")),
        )]

    def get_company_facts(self, ticker):
        info = self._ticker(ticker).info or {}
        if not info:
            return None
        return CompanyFacts(
            ticker=ticker.upper(), name=info.get("longName") or info.get("shortName"),
            sector=info.get("sector"), industry=info.get("industry"),
            exchange=info.get("exchange") or info.get("fullExchangeName"),
            location=", ".join(str(v) for v in (info.get("city"), info.get("state"), info.get("country")) if v) or None,
            is_active=True,
        )

    def get_market_cap(self, ticker, end_date):
        return _number((self._ticker(ticker).info or {}).get("marketCap"))

    # These endpoints are not provided by this free data adapter. Empty results
    # are explicit and allow price/fundamental analyses to continue without
    # pretending Yahoo supplies the missing news, filing, or screener history.
    def get_news(self, ticker, end_date, start_date=None, limit=1000):
        return []

    def get_insider_trades(self, ticker, end_date, start_date=None, limit=1000):
        return []

    def get_earnings(self, ticker):
        return None

    def get_earnings_history(self, ticker, limit=12):
        return []

    def screen(self, as_of, filters, *, order_by=None, limit=SCREEN_LIMIT):
        raise NotImplementedError("Yahoo Finance does not provide the point-in-time company screener")

    def screener_fields(self):
        return ScreenerFields(numeric=frozenset(), sectors=frozenset(), industries=frozenset(), operators=frozenset())
