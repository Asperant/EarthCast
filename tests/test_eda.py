from __future__ import annotations

from earthcast.eda import analyze_training_data
from tests.weather_fixtures import weather_frame


def test_eda_uses_only_configured_training_interval() -> None:
    source = weather_frame(3 * 365 * 24, "2015-01-01T00:00:00Z")
    findings = analyze_training_data(
        source,
        training_start="2015-01-01",
        training_end="2016-12-31",
    )["findings"]
    assert findings["training_record_count"] == (365 + 366) * 24
    assert findings["analysis_period_utc"]["start"].startswith("2015-01-01T00:00:00")
    assert findings["analysis_period_utc"]["end"].startswith("2016-12-31T23:00:00")
    assert findings["seasonal_decomposition"]["period"] == 12
    assert findings["seasonal_decomposition"]["training_only"] is True
