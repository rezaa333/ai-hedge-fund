"""Free market and fundamentals data from Yahoo Finance via yfinance.

Yahoo's historical financial statements do not include trustworthy filing
timestamps and may be restated. ``filing_date`` below is therefore an
estimate, not a point-in-time guarantee; do not treat yfinance fundamentals
as suitable for a point-in-time-honest historical backtest.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import yfinance as yf

from hedge_fund.data.models import (
    CompanyFacts,
    CompanyNews,
    Earnings,
    EarningsData,
    EarningsRecord,
    FinancialMetrics,
    InsiderTrade,
    Price,
    PriceSnapshot,
)
from hedge_fund.data.screener import (
    OrderBy,
    SCREEN_LIMIT,
    ScreenerFields,
    ScreenFilter,
    ScreenRow,
)
from hedge_fund.data.sessions import NEW_YORK


class YFinanceClientError(RuntimeError):
    """A Yahoo Finance request or response failed."""


@dataclass(frozen=True)
class BuffettFundamentals:
    """Current Yahoo Finance facts used by the paper-fund universe screens."""

    ticker: str
    name: str
    return_on_equity: float | None
    debt_to_equity: float | None
    free_cash_flow: float | None
    market_cap: float | None
    trailing_pe: float | None = None
    revenue_growth: float | None = None
    operating_margin: float | None = None
    dividend_yield: float | None = None
    payout_ratio: float | None = None


class YFinanceClient:
    """The project's data-provider interface backed by free Yahoo Finance."""

    _INTERVALS = {
        ("day", 1): "1d",
        ("minute", 1): "1m",
        ("minute", 2): "2m",
        ("minute", 5): "5m",
        ("minute", 15): "15m",
        ("minute", 30): "30m",
        ("minute", 60): "60m",
        ("minute", 90): "90m",
    }

    def __init__(self, meter=None, ticker_factory=None) -> None:
        self.meter = meter
        self._ticker_factory = ticker_factory or yf.Ticker
        self._tickers: dict[str, Any] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> YFinanceClient:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        """Close any underlying HTTP sessions."""
        for ticker in self._tickers.values():
            session = getattr(ticker, "session", None)
            close = getattr(session, "close", None)
            if callable(close):
                close()

    def _ticker(self, symbol: str):
        symbol = symbol.strip().upper()
        if not symbol:
            raise ValueError("ticker must not be empty")
        with self._lock:
            if symbol not in self._tickers:
                self._tickers[symbol] = self._ticker_factory(symbol)
            return self._tickers[symbol]

    def _record(self, method: str) -> None:
        if self.meter is not None:
            self.meter.record(f"yfinance/{method}")

    def _call(self, symbol: str, method: str, operation):
        self._record(method)
        try:
            return operation()
        except Exception as exc:
            raise YFinanceClientError(f"Yahoo Finance {method} failed for {symbol}: {exc}") from exc

    def get_prices(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "day",
        interval_multiplier: int = 1,
    ) -> list[Price]:
        try:
            yf_interval = self._INTERVALS[(interval, interval_multiplier)]
        except KeyError:
            raise ValueError(f"unsupported Yahoo Finance interval: {interval} x {interval_multiplier}") from None
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        if end < start:
            raise ValueError(f"end_date {end_date} is before start_date {start_date}")
        if interval == "minute" and start < datetime.now(NEW_YORK).date() - timedelta(days=30):
            raise YFinanceClientError("Yahoo Finance only provides recent minute history (about 30 days)")

        frame = self._call(
            ticker,
            "history",
            lambda: self._ticker(ticker).history(
                start=start_date,
                end=(end + timedelta(days=1)).isoformat(),
                interval=yf_interval,
                auto_adjust=False,
                actions=False,
                prepost=interval == "minute",
            ),
        )
        if frame is None or frame.empty:
            return []
        scale = 0.01 if ticker.upper().endswith(".L") and self._info(ticker).get("currency") in ("GBp", "GBX") else 1.0
        bars = []
        for moment, row in frame.iterrows():
            day = moment.date().isoformat()
            if not start_date <= day <= end_date:
                continue
            values = [_number(row.get(column)) for column in ("Open", "High", "Low", "Close")]
            volume = _number(row.get("Volume"))
            if any(value is None for value in values) or volume is None:
                continue
            bars.append(
                Price(
                    open=values[0] * scale,
                    high=values[1] * scale,
                    low=values[2] * scale,
                    close=values[3] * scale,
                    volume=max(0, int(volume)),
                    time=_timestamp(moment),
                )
            )
        return bars

    def get_dividends(self, ticker: str, start_date: str, end_date: str) -> list[tuple[str, float]]:
        """Return dividend-per-share amounts with ex-dates in (start, end]."""
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        if end < start:
            raise ValueError(f"end_date {end_date} is before start_date {start_date}")
        frame = self._call(
            ticker,
            "dividends",
            lambda: self._ticker(ticker).dividends,
        )
        if frame is None or frame.empty:
            return []
        dividends = []
        for moment, raw_amount in frame.items():
            day = moment.date() if hasattr(moment, "date") else date.fromisoformat(str(moment)[:10])
            amount = _number(raw_amount)
            if start < day <= end and amount is not None and amount > 0:
                dividends.append((day.isoformat(), amount))
        return sorted(dividends)

    def get_snapshot(self, ticker: str) -> PriceSnapshot | None:
        symbol = ticker.strip().upper()
        frame = self._call(
            symbol,
            "snapshot",
            lambda: self._ticker(symbol).history(
                period="1d",
                interval="1m",
                auto_adjust=False,
                prepost=True,
            ),
        )
        if frame is not None and not frame.empty:
            row = frame.iloc[-1]
            price = _number(row.get("Close"))
            if price is not None and price > 0:
                scale = 0.01 if symbol.endswith(".L") and self._info(symbol).get("currency") in ("GBp", "GBX") else 1.0
                price *= scale
                moment = frame.index[-1]
                previous = _number(frame.iloc[-2].get("Close")) * scale if len(frame) > 1 else None
                change = price - previous if previous is not None else None
                return PriceSnapshot(
                    ticker=symbol,
                    price=price,
                    time=_timestamp(moment),
                    day_change=change,
                    day_change_percent=(change / previous if change is not None and previous else None),
                )
        info = self._info(symbol)
        price = _number(info.get("regularMarketPrice") or info.get("currentPrice"))
        if price is None or price <= 0:
            return None
        if symbol.endswith(".L") and info.get("currency") in ("GBp", "GBX"):
            price /= 100
        stamp = _number(info.get("regularMarketTime"))
        moment = datetime.fromtimestamp(stamp, timezone.utc) if stamp else datetime.now(timezone.utc)
        previous = _number(info.get("regularMarketPreviousClose") or info.get("previousClose"))
        if previous is not None and symbol.endswith(".L") and info.get("currency") in ("GBp", "GBX"):
            previous /= 100
        change = price - previous if previous is not None else None
        return PriceSnapshot(
            ticker=symbol,
            price=price,
            time=moment.isoformat(),
            day_change=change,
            day_change_percent=(change / previous if change is not None and previous else None),
        )

    def get_financial_metrics(self, ticker: str, end_date: str, period: str = "ttm", limit: int = 10) -> list[FinancialMetrics]:
        if period not in ("ttm", "quarterly"):
            raise ValueError(f"unsupported financial period: {period}")
        end = date.fromisoformat(end_date)
        company = self._ticker(ticker)
        income = self._statement(ticker, "income statement", lambda: company.quarterly_income_stmt)
        balance = self._statement(ticker, "balance sheet", lambda: company.quarterly_balance_sheet)
        cashflow = self._statement(ticker, "cash flow", lambda: company.quarterly_cashflow)
        info = self._info(ticker)
        if income is None or income.empty:
            return []
        dates = list(income.columns)
        window = 4 if period == "ttm" else 1
        rows: list[FinancialMetrics] = []
        for index, period_end in enumerate(dates):
            if index + window > len(dates):
                break
            report_day = _date_of(period_end)
            estimated_filing = report_day + timedelta(days=45)
            if estimated_filing > end:
                continue

            def rolling(statement, labels):
                values = [_statement_value(statement, labels, dates[j]) for j in range(index, index + window)]
                return sum(values) if all(value is not None for value in values) else None

            net_income = rolling(income, ("Net Income", "Net Income Common Stockholders"))
            revenue = rolling(income, ("Total Revenue", "Operating Revenue"))
            gross_profit = rolling(income, ("Gross Profit",))
            operating_income = rolling(income, ("Operating Income", "Total Operating Income As Reported"))
            free_cash_flow = rolling(cashflow, ("Free Cash Flow",))
            if free_cash_flow is None:
                operating_cash_flow = rolling(cashflow, ("Operating Cash Flow",))
                capex = rolling(cashflow, ("Capital Expenditure",))
                if operating_cash_flow is not None and capex is not None:
                    free_cash_flow = operating_cash_flow + capex

            equity = _statement_value(balance, ("Stockholders Equity", "Total Equity Gross Minority Interest"), period_end)
            old_equity = _statement_value(
                balance,
                ("Stockholders Equity", "Total Equity Gross Minority Interest"),
                dates[min(index + 4, len(dates) - 1)],
            )
            debt = _statement_value(balance, ("Total Debt",), period_end)
            assets = _statement_value(balance, ("Total Assets",), period_end)
            current_assets = _statement_value(balance, ("Current Assets",), period_end)
            current_liabilities = _statement_value(balance, ("Current Liabilities",), period_end)
            roe_income = net_income * 4 if period == "quarterly" and net_income is not None else net_income
            roe = _safe_div(
                roe_income,
                ((equity + old_equity) / 2) if equity is not None and old_equity is not None else equity,
            )
            debt_to_equity = _safe_div(debt, equity)
            current_ratio = _safe_div(current_assets, current_liabilities)
            market_cap = _number(info.get("marketCap")) if end == datetime.now(NEW_YORK).date() else None
            rows.append(
                FinancialMetrics(
                    ticker=ticker.upper(),
                    report_period=report_day.isoformat(),
                    period=period,
                    filing_date=estimated_filing.isoformat(),
                    market_cap=market_cap,
                    gross_margin=_safe_div(gross_profit, revenue),
                    operating_margin=_safe_div(operating_income, revenue),
                    net_margin=_safe_div(net_income, revenue),
                    return_on_equity=roe,
                    current_ratio=current_ratio,
                    debt_to_equity=debt_to_equity,
                    debt_to_assets=_safe_div(debt, assets),
                    free_cash_flow_per_share=_safe_div(free_cash_flow, _number(info.get("sharesOutstanding"))),
                    free_cash_flow_yield=_safe_div(free_cash_flow, market_cap),
                    earnings_per_share=rolling(income, ("Diluted EPS", "Basic EPS")),
                    book_value_per_share=_safe_div(equity, _number(info.get("sharesOutstanding"))),
                )
            )
            if len(rows) >= limit:
                break
        return rows

    def get_buffett_fundamentals(self, ticker: str) -> BuffettFundamentals:
        """Fetch current ROE, debt/equity, free cash flow and market cap."""
        info = self._info(ticker)
        debt_to_equity = _number(info.get("debtToEquity"))
        if debt_to_equity is not None:
            debt_to_equity /= 100
        else:
            debt = _number(info.get("totalDebt"))
            equity = _number(info.get("totalStockholderEquity"))
            debt_to_equity = _safe_div(debt, equity)
        free_cash_flow = _number(info.get("freeCashflow"))
        if free_cash_flow is None:
            company = self._ticker(ticker)
            cashflow = self._statement(ticker, "cash flow", lambda: company.quarterly_cashflow)
            values = [_statement_value(cashflow, ("Free Cash Flow",), column) for column in list(cashflow.columns[:4]) if cashflow is not None and not cashflow.empty] if cashflow is not None and not cashflow.empty else []
            if values and all(value is not None for value in values):
                free_cash_flow = sum(values)
        return BuffettFundamentals(
            ticker=ticker.upper(),
            name=str(info.get("shortName") or info.get("longName") or ticker.upper()),
            return_on_equity=_number(info.get("returnOnEquity")),
            debt_to_equity=debt_to_equity,
            free_cash_flow=free_cash_flow,
            market_cap=_number(info.get("marketCap")),
            trailing_pe=_number(info.get("trailingPE")),
            revenue_growth=_number(info.get("revenueGrowth")),
            operating_margin=_number(info.get("operatingMargins")),
            dividend_yield=_number(info.get("dividendYield")),
            payout_ratio=_number(info.get("payoutRatio")),
        )

    def get_news(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list[CompanyNews]:
        items = self._call(ticker, "news", lambda: self._ticker(ticker).news)
        out = []
        for entry in items or []:
            content = entry.get("content", entry)
            stamp = content.get("pubDate") or content.get("providerPublishTime")
            try:
                published = datetime.fromtimestamp(float(stamp), timezone.utc).isoformat() if isinstance(stamp, (int, float)) else str(stamp)
                day = datetime.fromisoformat(published.replace("Z", "+00:00")).date().isoformat()
            except (TypeError, ValueError, OverflowError):
                continue
            if day > end_date or (start_date is not None and day < start_date):
                continue
            title = content.get("title")
            if title:
                out.append(
                    CompanyNews(
                        ticker=ticker.upper(),
                        title=str(title),
                        source=str(content.get("publisher") or "Yahoo Finance"),
                        date=published,
                        url=content.get("canonicalUrl", {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else content.get("link"),
                    )
                )
        return out[:limit]

    def get_insider_trades(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list[InsiderTrade]:
        transactions = self._call(
            ticker,
            "insider transactions",
            lambda: self._ticker(ticker).insider_transactions,
        )
        if transactions is None or transactions.empty:
            return []
        out = []
        for _, row in transactions.iterrows():
            stamp = row.get("Start Date") or row.get("Date")
            if stamp is None:
                continue
            day = _date_of(stamp).isoformat()
            if day > end_date or (start_date is not None and day < start_date):
                continue
            out.append(
                InsiderTrade(
                    ticker=ticker.upper(),
                    name=str(row.get("Insider") or "Unknown"),
                    filing_date=day,
                    title=str(row.get("Position") or "") or None,
                    transaction_type=str(row.get("Transaction") or "") or None,
                    transaction_shares=_number(row.get("Shares")),
                    transaction_value=_number(row.get("Value")),
                )
            )
            if len(out) >= limit:
                break
        return out

    def get_company_facts(self, ticker: str) -> CompanyFacts | None:
        info = self._info(ticker)
        if not info:
            return None
        return CompanyFacts(
            ticker=ticker.upper(),
            name=info.get("shortName") or info.get("longName"),
            sector=info.get("sector"),
            industry=info.get("industry"),
            exchange=info.get("exchange"),
            location=info.get("country"),
        )

    def get_earnings(self, ticker: str) -> Earnings | None:
        records = self.get_earnings_history(ticker, limit=1)
        if not records:
            return None
        record = records[0]
        return Earnings(
            ticker=ticker.upper(),
            report_period=record.report_period,
            quarterly=record.quarterly,
            annual=record.annual,
        )

    def get_earnings_history(self, ticker: str, limit: int = 12) -> list[EarningsRecord]:
        frame = self._call(
            ticker,
            "earnings dates",
            lambda: self._ticker(ticker).get_earnings_dates(limit=limit),
        )
        if frame is None or frame.empty:
            return []
        records = []
        for moment, row in frame.iterrows():
            day = _date_of(moment)
            reported = _number(row.get("Reported EPS"))
            estimate = _number(row.get("EPS Estimate"))
            records.append(
                EarningsRecord(
                    ticker=ticker.upper(),
                    report_period=day.isoformat(),
                    source_type="Yahoo earnings calendar",
                    filing_date=day.isoformat(),
                    quarterly=EarningsData(
                        earnings_per_share=reported,
                        estimated_earnings_per_share=estimate,
                        eps_surprise="BEAT" if reported is not None and estimate is not None and reported > estimate else "MISS" if reported is not None and estimate is not None and reported < estimate else "MEET" if reported is not None and estimate is not None else None,
                    ),
                )
            )
        return records[:limit]

    def get_market_cap(self, ticker: str, end_date: str) -> float | None:
        if end_date != datetime.now(NEW_YORK).date().isoformat():
            return None
        return _number(self._info(ticker).get("marketCap"))

    def screen(
        self,
        as_of: str,
        filters: list[ScreenFilter],
        *,
        order_by: OrderBy | None = None,
        limit: int = SCREEN_LIMIT,
    ) -> list[ScreenRow]:
        raise NotImplementedError("Yahoo Finance does not provide the Financial Datasets screener")

    def screener_fields(self) -> ScreenerFields:
        raise NotImplementedError("Yahoo Finance does not provide the Financial Datasets screener")

    def _info(self, ticker: str) -> dict[str, Any]:
        result = self._call(ticker, "company information", lambda: self._ticker(ticker).get_info())
        return result if isinstance(result, dict) else {}

    def _statement(self, ticker: str, name: str, load: Callable):
        result = self._call(ticker, name, load)
        return result


def _number(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _statement_value(statement, names: tuple[str, ...], period) -> float | None:
    if statement is None or statement.empty:
        return None
    for name in names:
        if name in statement.index and period in statement.columns:
            value = _number(statement.at[name, period])
            if value is not None:
                return value
    return None


def _date_of(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return value.date()


def _timestamp(value) -> str:
    if getattr(value, "tzinfo", None) is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()
