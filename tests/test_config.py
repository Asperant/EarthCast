from datetime import date

import pytest

from earthcast.config import WeatherRequest, expected_hour_count, iter_year_chunks


def test_year_chunks_include_partial_first_and_last_year():
    assert list(iter_year_chunks(date(2015, 6, 1), date(2017, 2, 2))) == [
        (date(2015, 6, 1), date(2015, 12, 31)),
        (date(2016, 1, 1), date(2016, 12, 31)),
        (date(2017, 1, 1), date(2017, 2, 2)),
    ]


def test_expected_hours_include_leap_day():
    assert expected_hour_count(date(2020, 2, 28), date(2020, 3, 1)) == 72


def test_request_rejects_invalid_coordinates_and_range():
    with pytest.raises(ValueError):
        WeatherRequest("Antalya", 91, 30, date(2020, 1, 1), date(2020, 1, 2))
    with pytest.raises(ValueError):
        WeatherRequest("Antalya", 36, 30, date(2020, 1, 2), date(2020, 1, 1))
