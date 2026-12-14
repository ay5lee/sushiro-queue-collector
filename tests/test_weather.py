from predictor.weather import parse_hko_payloads


def test_parse_hko_payloads_normal_and_rainstorm():
    rhrread = {
        "temperature": {
            "data": [
                {"place": "King's Park", "value": 24},
                {"place": "Hong Kong Observatory", "value": 23},
            ]
        },
        "rainfall": {
            "data": [
                {"place": "Central & Western District", "max": 2},
                {"place": "Kwun Tong", "max": 18.5},
            ]
        },
    }
    warnsum = {
        "WRAIN": {"name": "Amber Rainstorm Warning Signal"},
    }
    w = parse_hko_payloads(rhrread, warnsum, now_ts=1000.0)
    assert w.temp_c == 23.0
    assert w.max_rainfall_mm == 18.5
    assert w.is_raining is True
    assert w.severe_warning is True
    assert w.warnings == ("Amber Rainstorm Warning Signal",)


def test_parse_hko_payloads_empty_safe():
    w = parse_hko_payloads({}, {}, now_ts=1000.0)
    assert w.temp_c is None
    assert w.max_rainfall_mm == 0.0
    assert w.is_raining is False
    assert w.severe_warning is False
    assert w.warnings == ()
