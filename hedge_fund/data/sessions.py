"""Completed daily data and benchmark-observed trading sessions."""

import os
from datetime import date, datetime, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from hedge_fund.data.protocol import DataClient

NEW_YORK = ZoneInfo("America/New_York")


def completed_through(now: datetime | None = None) -> str:
    """Return the latest completed New York date.

    Normally the current date stays excluded. A scheduled paper cycle may opt
    in after the 16:30 ET close buffer with HEDGE_FUND_INCLUDE_TODAY_CLOSE=1.
    """
    moment = now.astimezone(NEW_YORK) if now is not None else datetime.now(NEW_YORK)
    if os.environ.get("HEDGE_FUND_INCLUDE_TODAY_CLOSE") == "1" and moment.weekday() < 5 and (moment.hour, moment.minute) >= (16, 30):
        return moment.date().isoformat()
    return (moment.date() - timedelta(days=1)).isoformat()


def previous_day(day: str) -> str:
    return (date.fromisoformat(day) - timedelta(days=1)).isoformat()


def session_closes(data: DataClient, benchmark: str, start: str, end: str) -> dict[str, float]:
    end = min(end, completed_through())
    if start > end:
        return {}
    bars = data.get_prices(benchmark, start, end)
    closes = {bar.time[:10]: bar.close for bar in bars if start <= bar.time[:10] <= end}
    for day, close in closes.items():
        if not isfinite(close) or close <= 0:
            raise ValueError(f"{benchmark}: close on {day} must be finite and positive")
    return dict(sorted(closes.items()))
