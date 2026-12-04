from types import SimpleNamespace

import pandas as pd

import streamlit_app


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
