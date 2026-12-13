"""Tests for the pure "rich input" helpers."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from custom_components.predictive_heating import inputs
from custom_components.predictive_heating.control import mpc
from custom_components.predictive_heating.forecast import _extract_price_points
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C

T0 = datetime(2026, 12, 13, 9, 0, tzinfo=timezone.utc)


def _state(state="0", attributes=None, entity_id="sensor.x"):
    return SimpleNamespace(
        state=state, attributes=attributes or {}, entity_id=entity_id
    )


def _grid(n=8, step=30, start=T0):
    return [start + timedelta(minutes=step * k) for k in range(n)]


def _pvnode_series(start, n, watts):
    return [
        {"datetime": (start + timedelta(minutes=15 * k)).isoformat(), "watts": watts(k)}
        for k in range(n)
    ]


# ------------------------------------------------------------ series parsing
def test_parse_pvnode_shape_including_past_points():
    series = _pvnode_series(T0 - timedelta(hours=3), 24, lambda k: 100.0 * k)
    times, values = inputs.parse_forecast_series({"forecast": series})
    assert len(times) == 24
    assert values[:3] == [0.0, 100.0, 200.0]
    assert times[0] < T0  # past points are kept


def test_parse_clearsky_key():
    series = [{"datetime": T0.isoformat(), "watts_clearsky": 321.0}]
    _, values = inputs.parse_forecast_series({"forecast": series})
    assert values == [321.0]


def test_parse_solcast_like_shape():
    series = [
        {
            "period_start": (T0 + timedelta(minutes=30 * k)).isoformat(),
            "pv_estimate": 0.5 * k,
            "pv_estimate10": 0.1,
        }
        for k in range(4)
    ]
    times, values = inputs.parse_forecast_series({"detailedForecast": series})
    assert values == [0.0, 0.5, 1.0, 1.5]
    assert len(times) == 4


def test_parse_explicit_value_key_and_datetime_objects():
    series = [{"start": T0, "a": 1.0, "b": 2.0}]
    _, values = inputs.parse_forecast_series({"forecast": series}, value_key="b")
    assert values == [2.0]


def test_parse_skips_garbage_and_missing():
    series = [
        "nope",
        {"datetime": "not a date", "watts": 1},
        {"datetime": T0.isoformat(), "watts": "abc"},
        {"datetime": T0.isoformat(), "watts": 5},
    ]
    _, values = inputs.parse_forecast_series({"forecast": series})
    assert values == [5.0]
    assert inputs.parse_forecast_series({}) == ([], [])
    assert inputs.parse_forecast_series({"forecast": "x"}) == ([], [])


# ---------------------------------------------------------------- solar mix
def test_solar_forecast_interpolates_scales_and_sums():
    # 15-min series starting 2 h in the past, 500 W flat, covering 4 h in total.
    series = _pvnode_series(T0 - timedelta(hours=2), 16, lambda k: 500.0)
    a = _state(attributes={"forecast": series})
    b = _state(attributes={"forecast": series})
    out = inputs.solar_forecast([a, b], _grid(5), scale=1000.0)
    # Two entities x 500 W / 1000 inside the covered span (to T0+1h45).
    assert out[:4].tolist() == pytest.approx([1.0] * 4)
    # Beyond the end of the series: night -> 0, not held.
    assert out[4] == 0.0


def test_solar_forecast_clips_and_handles_missing_series():
    series = _pvnode_series(T0, 8, lambda k: 5000.0)
    out = inputs.solar_forecast([_state(attributes={"forecast": series})], _grid(2), 1000.0)
    assert np.all(out == inputs.SOL_MAX)
    # Entities without any series -> None (caller falls back to the proxy).
    assert inputs.solar_forecast([_state("5"), None], _grid(2), 1000.0) is None
    # One entity with a series, one without: the empty one contributes 0.
    out = inputs.solar_forecast(
        [_state("5"), _state(attributes={"forecast": _pvnode_series(T0, 8, lambda k: 250.0)})],
        _grid(2),
        1000.0,
    )
    assert out[0] == pytest.approx(0.25)


def test_solar_now_needs_every_entity_to_read():
    states = [_state("400"), _state("200")]
    assert inputs.solar_now(states, 1000.0) == pytest.approx(0.6)
    # A partial roof must not enter a learning sample.
    assert inputs.solar_now([_state("400"), _state("unavailable")], 1000.0) is None
    assert inputs.solar_now([_state("400"), None], 1000.0) is None
    assert inputs.solar_now([_state("unknown")], 1000.0) is None
    assert inputs.solar_now([_state("90000")], 1000.0) == inputs.SOL_MAX


def test_solar_now_uses_each_entitys_own_series_at_now():
    # State says 9999 (e.g. Solcast's daily kWh); the series is what counts.
    series = _pvnode_series(T0 - timedelta(hours=1), 16, lambda k: 100.0 * k)
    st = _state("9999", {"forecast": series})
    # T0 is 4 points (= 400 W) after the first point.
    assert inputs.solar_now([st], 1000.0, now=T0) == pytest.approx(0.4)
    # Between two points: linear.
    mid = T0 + timedelta(minutes=7.5)
    assert inputs.solar_now([st], 1000.0, now=mid) == pytest.approx(0.45)
    # Outside the series: the entity's numeric state is the fallback.
    assert inputs.solar_now([st], 100000.0, now=T0 + timedelta(days=2)) == pytest.approx(0.09999)
    # Two roofs: each at its own series, summed.
    other = _state("0", {"forecast": _pvnode_series(T0 - timedelta(hours=1), 16, lambda k: 50.0)})
    assert inputs.solar_now([st, other], 1000.0, now=T0) == pytest.approx(0.45)


def test_solar_clipping_is_reported():
    st = _state("6000", {"forecast": _pvnode_series(T0, 8, lambda k: 6000.0)})
    val, clipped = inputs.solar_now_ex([st], 1000.0, now=T0)
    assert val == inputs.SOL_MAX and clipped
    fc, fc_clipped = inputs.solar_forecast_ex([st], _grid(2), 1000.0)
    assert fc.max() == inputs.SOL_MAX and fc_clipped
    val, clipped = inputs.solar_now_ex([st], 10000.0, now=T0)
    assert val == pytest.approx(0.6) and not clipped
    assert inputs.ZoneInputs().solar_scale == 10000.0


def test_solar_scale_is_applied_consistently_now_and_forecast():
    series = _pvnode_series(T0, 8, lambda k: 800.0)
    st = _state("800", {"forecast": series})
    for scale in (500.0, 1000.0, 2000.0):
        now = inputs.solar_now([st], scale)
        fc = inputs.solar_forecast([st], _grid(2), scale)
        assert fc[0] == pytest.approx(now)


# ------------------------------------------------------------------- duty
@pytest.mark.parametrize(
    "value, unit, expected",
    [
        (0.4, None, 0.4),
        (40, None, 0.4),
        (100, None, 1.0),
        (1.0, None, 1.0),
        (0.5, "%", 0.005),
        (150, None, 1.0),
        (-3, None, 0.0),
        ("abc", None, None),
        (None, None, None),
        (float("nan"), None, None),
    ],
)
def test_normalise_duty(value, unit, expected):
    got = inputs.normalise_duty(value, unit)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_read_duty_sensor_attribute_and_climate():
    assert inputs.read_duty(_state("37", {"unit_of_measurement": "%"})) == pytest.approx(0.37)
    assert inputs.read_duty(_state("unavailable")) is None
    climate = _state("heat", {"power_percent": 25.0}, entity_id="climate.vt")
    assert inputs.read_duty(climate) == pytest.approx(0.25)
    climate = _state("heat", {"on_percent": 0.5}, entity_id="climate.vt")
    assert inputs.read_duty(climate) == pytest.approx(0.5)
    assert inputs.read_duty(_state("heat", {}, entity_id="climate.vt")) is None
    assert inputs.read_duty(climate, "power_percent") is None
    assert inputs.read_duty(_state("x", {"duty": 80}), "duty") == pytest.approx(0.8)


@pytest.mark.parametrize("power_percent", [0.0, 0.5, 1.0, 2.0, 40.0, 100.0])
def test_power_percent_attribute_is_always_percent(power_percent):
    """VT's power_percent is 0..100: 1.0 means 1 %, never 100 %."""
    climate = _state(
        "heat", {"power_percent": power_percent}, entity_id="climate.vt"
    )
    assert inputs.read_duty(climate, "power_percent") == pytest.approx(power_percent / 100)
    assert inputs.read_duty(climate) == pytest.approx(power_percent / 100)


@pytest.mark.parametrize("on_percent", [0.0, 0.01, 0.5, 1.0])
def test_on_percent_attribute_is_always_a_ratio(on_percent):
    climate = _state("heat", {"on_percent": on_percent}, entity_id="climate.vt")
    assert inputs.read_duty(climate, "on_percent") == pytest.approx(on_percent)
    assert inputs.read_duty(climate) == pytest.approx(on_percent)


def test_climate_prefers_power_percent_over_on_percent():
    climate = _state(
        "heat", {"power_percent": 30.0, "on_percent": 0.6}, entity_id="climate.vt"
    )
    assert inputs.read_duty(climate) == pytest.approx(0.3)


def test_duty_counts_only_while_heating():
    vt = lambda mode, **a: _state(  # noqa: E731
        mode, {"power_percent": 50.0, **a}, entity_id="climate.vt"
    )
    assert inputs.read_heat_duty(vt("heat"), "power_percent") == pytest.approx(0.5)
    assert inputs.read_heat_duty(vt("cool"), "power_percent") == 0.0
    assert inputs.read_heat_duty(vt("off"), "power_percent") == 0.0
    assert inputs.read_heat_duty(vt("heat", hvac_action="cooling"), "power_percent") == 0.0
    assert inputs.read_heat_duty(vt("heat", hvac_action="idle"), "power_percent") == pytest.approx(0.5)
    assert inputs.read_heat_duty(vt("unavailable"), "power_percent") is None
    # A sensor takes the operating mode from the zone's climate entity.
    sensor = _state("40", {"unit_of_measurement": "%"})
    assert inputs.read_heat_duty(sensor, None, vt("heat")) == pytest.approx(0.4)
    assert inputs.read_heat_duty(sensor, None, vt("cool")) == 0.0
    assert inputs.read_heat_duty(sensor, None, vt("unknown")) is None
    assert inputs.read_heat_duty(sensor, None, None) == pytest.approx(0.4)
    assert inputs.read_heat_duty(_state("unavailable"), None, vt("heat")) is None


def test_effective_u():
    assert inputs.effective_u(0.5, None, 21.0, 10.0) == 0.5
    assert inputs.effective_u(1.0, 31.0, 21.0, 10.0) == pytest.approx(1.0)
    assert inputs.effective_u(0.5, 26.0, 21.0, 10.0) == pytest.approx(0.25)
    assert inputs.effective_u(1.0, 20.0, 21.0, 10.0) == 0.0


# --------------------------------------------------------------- lookahead
def test_lookahead_setpoint_picks_planned_temperature():
    plan = [20.0, 20.5, 21.0, 21.5, 22.0]
    # 60 min / 30 min step -> round(2)-1 = index 1.
    assert inputs.lookahead_setpoint(plan, 30, 60, 19.0, 23.0, False, 20.0) == 20.5
    # 90 min -> index 2.
    assert inputs.lookahead_setpoint(plan, 30, 90, 19.0, 23.0, False, 20.0) == 21.0
    # Beyond the horizon -> last point.
    assert inputs.lookahead_setpoint(plan, 30, 600, 19.0, 23.0, False, 20.0) == 22.0
    # Smaller than a step -> first point.
    assert inputs.lookahead_setpoint(plan, 30, 10, 19.0, 23.0, False, 20.0) == 20.0


def test_lookahead_setpoint_clamps_coasts_and_handles_empty():
    assert inputs.lookahead_setpoint([25.0, 26.0], 30, 60, 19.0, 23.0, False, 20.0) == 23.0
    assert inputs.lookahead_setpoint([15.0, 16.0], 30, 60, 19.0, 23.0, False, 20.0) == 19.0
    assert inputs.lookahead_setpoint([22.0, 22.0], 30, 60, 19.0, 23.0, True, 20.0) == 19.0
    assert inputs.lookahead_setpoint([], 30, 60, 19.0, 23.0, False, 20.0) == 20.0


# ------------------------------------------------------------ heating curve
def _curve_rows(n, a=40.0, b=-0.8, indoor=21.0, ref=10.0, duty=0.6, with_flow=True):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        t_out = -5.0 + 15.0 * i / max(1, n - 1)
        flow = a + b * t_out + rng.normal(0, 0.05)
        u_eff = duty * (flow - indoor) / ref
        row = [indoor, t_out, 0.0, u_eff, indoor, i % 24, None]
        if with_flow:
            row.append(flow)
        rows.append(row)
    return rows


def test_heating_curve_fit_recovers_line():
    a, b, n = inputs.fit_heating_curve(_curve_rows(48), 10.0)
    assert n == 48
    assert a == pytest.approx(40.0, abs=0.2)
    assert b == pytest.approx(-0.8, abs=0.03)


def test_heating_curve_fallbacks():
    # Too few points.
    assert inputs.fit_heating_curve(_curve_rows(23), 10.0) is None
    # Old 7-column rows carry no flow value.
    assert inputs.fit_heating_curve(_curve_rows(48, with_flow=False), 10.0) is None
    # Low duty rows are excluded.
    assert inputs.fit_heating_curve(_curve_rows(48, duty=0.1), 10.0) is None
    # Non-negative slope is rejected.
    assert inputs.fit_heating_curve(_curve_rows(48, b=0.5), 10.0) is None
    # No outdoor variation.
    rows = _curve_rows(48)
    for r in rows:
        r[1] = 5.0
    assert inputs.fit_heating_curve(rows, 10.0) is None


def test_predict_flow_and_u_max():
    curve = (40.0, -1.0, 30)
    flow = inputs.predict_flow(curve, 33.0, np.array([0.0, 10.0]))
    assert flow.tolist() == [40.0, 30.0]
    assert inputs.predict_flow(None, 33.0, np.array([0.0, 10.0])).tolist() == [33.0, 33.0]
    u_max = inputs.flow_u_max(np.array([41.0, 21.0, 18.0]), 21.0, 10.0)
    assert u_max.tolist() == [2.0, 0.25, 0.25]  # floored, never all-zero
    # The lift is measured against the value passed (comfort_max in the coordinator).
    assert inputs.flow_u_max(np.array([31.0]), 24.0, 10.0).tolist() == [0.7]


# ---------------------------------------------------------------- signature
def test_signature_matching_rules():
    legacy = inputs.input_signature("proxy", "weather", False)
    irr = inputs.input_signature("proxy", "irradiance", False)
    rich = inputs.input_signature("measured", "entities:sensor.a", False, 1000.0)
    flow = inputs.input_signature("measured+flow", "entities:sensor.a", True, 1000.0, 10.0)
    assert inputs.is_legacy_signature(legacy) and inputs.is_legacy_signature(irr)
    assert not inputs.is_legacy_signature(rich)
    # Data stored before signatures existed only fits a legacy setup.
    assert inputs.signature_matches(None, legacy)
    assert not inputs.signature_matches(None, rich)
    assert inputs.signature_matches(rich, rich)
    assert not inputs.signature_matches(rich, flow)
    assert not inputs.signature_matches(legacy, rich)
    # Weather proxy <-> irradiance sensor on a legacy zone: same class, keep the model.
    assert inputs.signature_matches(legacy, irr) and inputs.signature_matches(irr, legacy)
    assert not inputs.signature_matches(irr, rich)
    assert not inputs.signature_matches(
        irr, inputs.input_signature("measured", "irradiance", False)
    )
    # Scale changes alter the semantics of sol.
    assert not inputs.signature_matches(
        rich, inputs.input_signature("measured", "entities:sensor.a", False, 500.0)
    )


# --------------------------------------------------------------- MPC / price
def test_mpc_accepts_array_u_max():
    model = RCModel3R2C(params=np.array([0.08, 0.4, 0.35, 0.0, 0.08, 0.02]))
    n = 12
    u_max = np.full(n, 1.0)
    u_max[:4] = 0.2
    u_max[8:] = 0.0
    common = dict(
        model=model,
        t0=15.0,
        t_out=np.full(n, -2.0),
        sol=np.zeros(n),
        price=np.ones(n),
        comfort_target=21.0,
        comfort_min=20.0,
        comfort_max=23.0,
        w_comfort=5.0,
        w_energy=0.1,
    )
    res = mpc.solve(u_max=u_max, **common)
    assert np.all(res.u <= u_max + 1e-9)
    assert np.all(res.u[8:] == 0.0)
    assert res.u[:4].max() == pytest.approx(0.2)
    # A short array is padded with its last value; scalar path unchanged.
    short = mpc.solve(u_max=np.array([0.3, 0.5]), **common)
    assert np.all(short.u <= 0.5 + 1e-9)
    scalar = mpc.solve(u_max=0.5, **common)
    same = mpc.solve(u_max=np.full(n, 0.5), **common)
    assert np.allclose(scalar.u, same.u)


def test_price_points_accept_datetime_key_in_forecast_attribute():
    state = SimpleNamespace(
        attributes={
            "forecast": [
                {"datetime": T0.isoformat(), "price": 0.25},
                {"datetime": (T0 + timedelta(hours=1)).isoformat(), "value": 0.3},
            ]
        }
    )
    times, values = _extract_price_points(state)
    assert len(times) == 2
    assert values == [0.25, 0.3]


# ------------------------------------------------- evcc compact price shape
EVCC_RATES = {
    "start_utc": "2026-12-12T23:00:00+00:00",
    "deltas_in_minutes": [15, 15, 15, 15, 15, 15, 15],
    "values": [0.4059, 0.3821, 0.3700, 0.3650, 0.3500, 0.3400, 0.3300, 0.3200],
}


def test_price_points_parse_evcc_compact_rates():
    state = SimpleNamespace(attributes={"rates": EVCC_RATES})
    times, values = _extract_price_points(state)
    assert values == EVCC_RATES["values"]
    start = datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)
    assert times[0] == start
    assert times[1] == start + timedelta(minutes=15)
    assert times[-1] == start + timedelta(minutes=105)


def test_price_points_deltas_as_long_as_values_and_irregular():
    rates = {
        "start_utc": "2026-12-12T23:00:00+00:00",
        "deltas_in_minutes": [15, 45, 60],
        "values": [1.0, 2.0, 3.0],
    }
    times, values = _extract_price_points(SimpleNamespace(attributes={"rates": rates}))
    start = datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)
    assert [t - start for t in times] == [
        timedelta(0), timedelta(minutes=15), timedelta(minutes=60),
    ]
    assert values == [1.0, 2.0, 3.0]
    # Malformed -> nothing, no exception.
    assert _extract_price_points(SimpleNamespace(attributes={"rates": {"values": [1]}})) == ([], [])


def test_price_forecast_holds_last_value_and_reports_coverage():
    from custom_components.predictive_heating.forecast import (
        _interp_step,
        price_coverage_hours,
    )

    state = SimpleNamespace(attributes={"rates": EVCC_RATES}, state="9.9")
    times, values = _extract_price_points(state)
    grid = [times[0] + timedelta(minutes=30 * k) for k in range(8)]
    series = _interp_step(times, values, grid, fill=9.9)
    assert series[0] == pytest.approx(0.4059)
    assert series[-1] == pytest.approx(0.32)  # last value, not the state (9.9)
    # The last point (+105 min) still prices its own 15 min slot: ends at +120 min.
    assert price_coverage_hours(state, now=times[0] + timedelta(minutes=45)) == 1.25
    assert price_coverage_hours(state, now=times[0] + timedelta(hours=5)) == 0.0
    assert price_coverage_hours(SimpleNamespace(attributes={}), now=T0) is None
    assert price_coverage_hours(None) is None


def test_prices_are_piecewise_constant_not_interpolated():
    from custom_components.predictive_heating.forecast import _interp_step

    times = [T0 + timedelta(minutes=15 * k) for k in range(3)]
    values = [0.10, 0.50, 0.20]
    grid = [T0 + timedelta(minutes=m) for m in (-30, 0, 7, 14, 15, 22, 29, 30, 200)]
    out = _interp_step(times, values, grid, fill=9.9)
    assert out.tolist() == [0.10, 0.10, 0.10, 0.10, 0.50, 0.50, 0.50, 0.20, 0.20]
    assert _interp_step([], [], grid, fill=9.9).tolist() == [9.9] * len(grid)


def test_compact_rates_start_without_offset_is_utc():
    from custom_components.predictive_heating.forecast import _extract_compact_rates

    times, _ = _extract_compact_rates(
        {"start_utc": "2026-12-12T23:00:00", "deltas_in_minutes": [15], "values": [1, 2]}
    )
    assert times[0] == datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)


def test_price_coverage_of_list_shapes_includes_the_last_slot():
    from custom_components.predictive_heating.forecast import price_coverage_hours

    hourly = SimpleNamespace(
        attributes={
            "raw_today": [
                {"start": (T0 + timedelta(hours=h)).isoformat(), "value": 0.2}
                for h in range(3)
            ]
        }
    )
    # Last point at +2 h, slot of 1 h: prices reach +3 h.
    assert price_coverage_hours(hourly, now=T0) == 3.0


def test_mpc_preheats_into_cheap_window_with_duty_u_max():
    model = RCModel3R2C(params=np.array([0.05, 0.0, 1.5, 0.0, 0.05, 0.01]))
    n = 24
    common = dict(
        model=model,
        t0=21.0,
        t_out=np.full(n, 0.0),
        sol=np.zeros(n),
        comfort_target=21.0,
        comfort_min=19.0,
        comfort_max=23.0,
        w_comfort=0.2,
        w_energy=4.0,
        u_max=1.0,
    )
    flat = mpc.solve(price=np.full(n, 0.4), **common)
    price = np.full(n, 0.8)
    price[:6] = 0.1  # cheap window now, expensive afterwards
    shifted = mpc.solve(price=price, **common)
    # More heat in the cheap window than with a flat price...
    assert shifted.u[:6].sum() > flat.u[:6].sum() + 0.5
    # ...and less in the expensive part, with the room kept inside the band.
    assert shifted.u[6:].sum() < flat.u[6:].sum()
    assert shifted.temperature[:6].max() > flat.temperature[:6].max() + 0.5
    assert shifted.temperature.max() <= 23.3
    assert shifted.temperature.min() >= 18.7
    assert np.all(shifted.u <= 1.0 + 1e-9)
