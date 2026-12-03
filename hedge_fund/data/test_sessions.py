from datetime import datetime

from hedge_fund.data.sessions import completed_through, NEW_YORK


def test_scheduled_cycle_can_include_today_only_after_the_close(monkeypatch):
    monkeypatch.setenv("HEDGE_FUND_INCLUDE_TODAY_CLOSE", "1")
    before_close = datetime(2024, 6, 10, 16, 29, tzinfo=NEW_YORK)
    after_close = datetime(2024, 6, 10, 16, 30, tzinfo=NEW_YORK)

    assert completed_through(before_close) == "2024-06-09"
    assert completed_through(after_close) == "2024-06-10"


def test_scheduled_cycle_does_not_include_weekends(monkeypatch):
    monkeypatch.setenv("HEDGE_FUND_INCLUDE_TODAY_CLOSE", "1")
    saturday_after_close = datetime(2024, 6, 8, 17, 0, tzinfo=NEW_YORK)

    assert completed_through(saturday_after_close) == "2024-06-07"


def test_current_date_remains_excluded_without_opt_in(monkeypatch):
    monkeypatch.delenv("HEDGE_FUND_INCLUDE_TODAY_CLOSE", raising=False)
    after_close = datetime(2024, 6, 10, 17, 0, tzinfo=NEW_YORK)

    assert completed_through(after_close) == "2024-06-09"
