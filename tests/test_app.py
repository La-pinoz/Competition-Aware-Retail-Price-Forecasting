"""Smoke test: the dashboard renders and produces a recommendation without errors."""
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


def test_dashboard_end_to_end():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.metric) == 0  # nothing until the button is pressed

    at.sidebar.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["Last Month's Price", "Chance of a Price Change", "Expected Change",
                      "Recommended Unit Price"]
    assert at.metric[3].value.startswith("$")
