"""Integration tests for the rich inputs (solar forecast, measured heat input,
flow temperature) wired through the coordinator, storage and services."""

from datetime import timedelta
from unittest.mock import patch

import numpy as np
from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util

from custom_components.predictive_heating import services
from custom_components.predictive_heating.const import (
    CONF_CLIMATE_ENTITY,
    CONF_COMFORT_MAX,
    CONF_COMFORT_MIN,
    CONF_COMFORT_TARGET,
    CONF_FLOW_TEMP_REFERENCE_DELTA,
    CONF_FLOW_TEMP_SENSOR,
    CONF_HEAT_INPUT_ATTRIBUTE,
    CONF_HEAT_INPUT_ENTITY,
    CONF_IRRADIANCE_SENSOR,
    CONF_SOLAR_FORECAST_ENTITIES,
    CONF_SOLAR_SCALE_W,
    CONF_WEATHER_ENTITY,
    CONF_ZONE_ENABLED,
    CONF_ZONE_ID,
    CONF_ZONES,
    DOMAIN,
    STORAGE_KEY,
)
from custom_components.predictive_heating.inputs import ZoneInputs
from custom_components.predictive_heating.models.identification import batch_fit_auto

ENTRY_ID = "rich_entry"


def _zone(**extra) -> dict:
    zone = {
        CONF_ZONE_ID: "vt",
        CONF_CLIMATE_ENTITY: "climate.vt",
        "name": "Vt",
        CONF_COMFORT_MIN: 19.0,
        CONF_COMFORT_TARGET: 21.0,
        CONF_COMFORT_MAX: 23.0,
        CONF_ZONE_ENABLED: True,
    }
    zone.update(extra)
    return zone


def _entry(zone: dict, **data) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        entry_id=ENTRY_ID,
        data={CONF_WEATHER_ENTITY: "weather.home", **data},
        options={CONF_ZONES: [zone]},
    )


def _set_states(hass: HomeAssistant, power_percent=40.0, flow="35") -> None:
    hass.services.async_register("climate", "set_temperature", lambda call: None)
    hass.states.async_set(
        "climate.vt",
        "heat",
        {
            "current_temperature": 20.0,
            "temperature": 21.0,
            "min_temp": 14,
            "max_temp": 26,
            "target_temp_step": 0.5,
            "supported_features": 1,
            "power_percent": power_percent,
        },
    )
    hass.states.async_set(
        "weather.home", "cloudy", {"temperature": 4.0, "cloud_coverage": 80, "uv_index": 1}
    )
    hass.states.async_set("sensor.flow", flow)
    start = dt_util.now() - timedelta(hours=3)
    series = [
        {
            "datetime": (start + timedelta(minutes=15 * k)).isoformat(),
            "watts": 500.0,
        }
        for k in range(24 * 4)
    ]
    hass.states.async_set("sensor.pv_se", "500", {"forecast": series})
    hass.states.async_set("sensor.irr", "300")


RICH_ZONE = dict(
    **{
        CONF_HEAT_INPUT_ENTITY: "climate.vt",
        CONF_HEAT_INPUT_ATTRIBUTE: "power_percent",
        CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_se"],
        CONF_SOLAR_SCALE_W: 1000,
    }
)


async def _setup(hass: HomeAssistant, entry: MockConfigEntry):
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return hass.data[DOMAIN][entry.entry_id]["coordinator"]


# ---------------------------------------------------------------- end to end
async def test_rich_zone_cycle_publishes_diagnostics(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    entry = _entry(
        _zone(**RICH_ZONE),
        **{CONF_FLOW_TEMP_SENSOR: "sensor.flow", CONF_FLOW_TEMP_REFERENCE_DELTA: 10},
    )
    coordinator = await _setup(hass, entry)
    res = coordinator.data["vt"]
    assert res.u_source == "measured+flow"
    assert res.solar_source == "entities"
    assert res.sol_now == 0.5
    # duty 0.4 * (flow 35 - indoor 20) / 10 K
    assert res.u_now == 0.6
    assert res.sol_forecast and abs(res.sol_forecast[0] - 0.5) < 1e-6
    assert len(res.sol_forecast) == 8
    assert 19.0 <= res.recommended_setpoint <= 23.0
    # Savings compare a duty with a temperature offset: not published.
    assert res.estimated_savings is None and res.baseline_heat_demand is None

    sensors = [s for s in hass.states.async_all("sensor") if "recommended" in s.entity_id]
    assert sensors
    attrs = sensors[0].attributes
    assert attrs["u_source"] == "measured+flow"
    assert attrs["solar_source"] == "entities"
    assert attrs["sol_now"] == 0.5
    assert attrs["u_now"] == 0.6
    assert len(attrs["sol_forecast"]) == 8


async def test_legacy_zone_keeps_proxy_semantics(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone()))
    res = coordinator.data["vt"]
    assert res.u_source == "proxy"
    assert res.solar_source == "weather"
    assert res.u_now == 1.0  # setpoint 21 - indoor 20
    assert res.estimated_savings is not None
    assert res.baseline_heat_demand is not None


async def test_measured_u_and_flow_are_buffered_with_flow_column(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(
        hass,
        _entry(_zone(**RICH_ZONE), **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"}),
    )
    core = coordinator._zones["vt"]
    assert core.last_buffer_obs is not None
    core.last_buffer_obs["time"] -= timedelta(minutes=40)
    await coordinator.async_refresh()
    assert core.buffer
    row = core.buffer[-1]
    assert len(row) == 8
    assert row[3] == 0.6  # effective u
    assert row[7] == 35.0  # raw flow
    assert row[2] == 0.5  # solar from the entity, /1000


async def test_unreadable_solar_entity_skips_the_sample(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    hass.states.async_set("sensor.pv_se", "unavailable")
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    assert core.last_obs is None and not core.buffer
    assert coordinator.data["vt"].sol_now is None


async def test_solar_precedence(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(
        hass,
        _entry(
            _zone(
                **{
                    CONF_IRRADIANCE_SENSOR: "sensor.irr",
                    CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_se"],
                    CONF_SOLAR_SCALE_W: 2000,
                }
            )
        ),
    )
    cfg = coordinator._zone_configs()[0]
    zi = coordinator.zone_inputs(cfg)
    # entities > irradiance sensor
    assert coordinator._current_outdoor_solar(cfg, zi)[1] == 0.25
    # irradiance sensor > weather proxy
    cfg2 = {k: v for k, v in cfg.items() if k != CONF_SOLAR_FORECAST_ENTITIES}
    zi2 = coordinator.zone_inputs(cfg2)
    assert zi2.solar_source == "irradiance"
    assert coordinator._current_outdoor_solar(cfg2, zi2)[1] == 0.3
    # weather proxy otherwise
    cfg3 = {k: v for k, v in cfg2.items() if k != CONF_IRRADIANCE_SENSOR}
    zi3 = coordinator.zone_inputs(cfg3)
    sol = coordinator._current_outdoor_solar(cfg3, zi3)[1]
    assert zi3.solar_source == "weather"
    assert 0.0 <= sol < 0.2


async def test_flow_is_ignored_for_zones_without_measured_heat_input(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(
        hass, _entry(_zone(), **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"})
    )
    res = coordinator.data["vt"]
    assert res.u_source == "proxy"
    assert res.u_now == 1.0
    assert len(coordinator._zones["vt"].buffer) == 0


# ------------------------------------------------------ signature / storage
def _stored(hass_storage, signature, rows, with_model=True):
    zone = {"buffer": rows}
    if with_model:
        zone["model"] = {
            "params": [0.06, 0.2, 0.2, 0.2, 0.08, 0.02, 0.0],
            "rmse": 0.2,
            "n_samples": len(rows),
            "step_minutes": 30,
            "tw": 20.0,
        }
    if signature is not None:
        zone["signature"] = signature
    key = f"{STORAGE_KEY}_{ENTRY_ID}"
    hass_storage[key] = {
        "version": 1,
        "minor_version": 1,
        "key": key,
        "data": {"zones": {"vt": zone}, "meta": {}},
    }


ROWS7 = [[20.0, 5.0, 0.1, 0.5, 20.1, 8, None] for _ in range(60)]


async def test_signature_mismatch_clears_model_and_buffer(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    old = ZoneInputs().signature  # learned with the setpoint proxy
    _stored(hass_storage, old, ROWS7)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    assert core.model is None
    assert len(core.buffer) == 0  # cleared (a fresh cycle adds nothing yet)
    assert coordinator.store.get_signature("vt") == coordinator.zone_inputs(
        coordinator._zone_configs()[0]
    ).signature


async def test_matching_signature_keeps_model_and_buffer(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    zone = _zone(**RICH_ZONE)
    sig = ZoneInputs(
        solar_entities=("sensor.pv_se",),
        solar_scale=1000.0,
        heat_entity="climate.vt",
        heat_attribute="power_percent",
    ).signature
    _stored(hass_storage, sig, ROWS7)
    coordinator = await _setup(hass, _entry(zone))
    core = coordinator._zones["vt"]
    assert core.model is not None
    assert len(core.buffer) == 60


async def test_scale_change_clears_zone(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    sig = ZoneInputs(
        solar_entities=("sensor.pv_se",),
        solar_scale=500.0,
        heat_entity="climate.vt",
        heat_attribute="power_percent",
    ).signature
    _stored(hass_storage, sig, ROWS7)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    assert coordinator._zones["vt"].model is None


async def test_unsigned_legacy_data_survives_when_nothing_is_configured(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    _stored(hass_storage, None, ROWS7)
    coordinator = await _setup(hass, _entry(_zone()))
    core = coordinator._zones["vt"]
    assert core.model is not None and len(core.buffer) == 60
    assert coordinator.store.get_signature("vt") == ZoneInputs().signature


async def test_unsigned_data_is_cleared_when_rich_inputs_are_enabled(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    _stored(hass_storage, None, ROWS7)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    assert coordinator._zones["vt"].model is None


async def test_old_seven_column_buffer_loads_with_flow_enabled(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    """Rows without a flow value stay loadable; the curve just has no data."""
    _set_states(hass)
    zone = _zone(**RICH_ZONE)
    flow_zone = ZoneInputs(
        solar_entities=("sensor.pv_se",),
        solar_scale=1000.0,
        heat_entity="climate.vt",
        heat_attribute="power_percent",
        flow_sensor="sensor.flow",
    )
    _stored(hass_storage, flow_zone.signature, ROWS7)
    coordinator = await _setup(
        hass, _entry(zone, **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"})
    )
    core = coordinator._zones["vt"]
    assert len(core.buffer) == 60 and len(core.buffer[0]) == 7
    assert core.flow_curve is None
    assert coordinator.data["vt"].flow_curve_n is None
    # Mixed 7/8 column rows are accepted by the identification, too.
    mixed = [list(r) for r in ROWS7] + [[20.0, 5.0, 0.1, 0.5, 20.1, 8, None, 35.0]] * 5
    assert batch_fit_auto(mixed, step_minutes=30).n_samples == 65


async def test_flow_curve_is_fitted_and_exposed(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    rows = []
    for i in range(40):
        t_out = -5.0 + 0.4 * i
        flow = 40.0 - 0.8 * t_out
        rows.append([20.0, t_out, 0.0, 0.7 * (flow - 20.0) / 10.0, 20.0, i % 24, None, flow])
    sig = ZoneInputs(
        solar_entities=("sensor.pv_se",),
        solar_scale=1000.0,
        heat_entity="climate.vt",
        heat_attribute="power_percent",
        flow_sensor="sensor.flow",
    ).signature
    _stored(hass_storage, sig, rows, with_model=False)
    coordinator = await _setup(
        hass, _entry(_zone(**RICH_ZONE), **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"})
    )
    res = coordinator.data["vt"]
    assert res.flow_curve_n == 40
    assert abs(res.flow_curve_b + 0.8) < 0.05
    fit = [s for s in hass.states.async_all("sensor") if "rmse" in s.entity_id]
    assert fit and fit[0].attributes["flow_curve_n"] == 40


# ----------------------------------------------------------------- bootstrap
async def test_bootstrap_uses_rich_input_histories(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    zone = _zone(**RICH_ZONE)
    coordinator = await _setup(
        hass, _entry(zone, **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"})
    )
    start = dt_util.utcnow() - timedelta(days=2)

    def hist(entity, fn, hours=48):
        return [
            fn(State(entity, "x", last_changed=start + timedelta(hours=h), last_updated=start + timedelta(hours=h)), h)
            for h in range(hours)
        ]

    def mk(entity, state, attrs, h):
        ts = start + timedelta(hours=h)
        return State(entity, state, attrs, last_changed=ts, last_updated=ts)

    raw = {
        "climate.vt": [
            mk(
                "climate.vt",
                "heat",
                {"current_temperature": 20.0 + 0.5 * np.sin(h / 4.0), "temperature": 21.0, "power_percent": 50.0},
                h,
            )
            for h in range(48)
        ],
        "sensor.pv_se": [
            mk(
                "sensor.pv_se",
                "9999",  # a daily-total-like state: must not be used as power
                {
                    "forecast": [
                        {"datetime": (start + timedelta(hours=h - 1)).isoformat(),
                         "watts": 200.0 * (h % 24 > 8)},
                        {"datetime": (start + timedelta(hours=h + 2)).isoformat(),
                         "watts": 200.0 * (h % 24 > 8)},
                    ]
                },
                h,
            )
            for h in range(48)
        ],
        "sensor.flow": [mk("sensor.flow", "36", {}, h) for h in range(48)],
    }

    class _Instance:
        async def async_add_executor_job(self, fn, *args):
            return raw

    with patch("homeassistant.components.recorder.get_instance", return_value=_Instance()):
        await services._bootstrap_zone(hass, coordinator, coordinator._zone_configs()[0], 2)

    core = coordinator._zones["vt"]
    assert core.buffer
    row = core.buffer[len(core.buffer) // 2]
    assert len(row) == 8
    assert row[7] == 36.0
    # duty 0.5 * (36 - indoor ~20) / 10 K
    assert abs(row[3] - 0.5 * (36.0 - row[0]) / 10.0) < 1e-6
    assert row[2] in (0.0, 0.2)  # solar entity / 1000, not clear-sky
    assert coordinator.store.get_signature("vt") == coordinator.zone_inputs(
        coordinator._zone_configs()[0]
    ).signature


async def test_price_coverage_hours_is_published(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    start = dt_util.utcnow() - timedelta(hours=1)
    hass.states.async_set(
        "sensor.evcc_forecast_planner",
        "0.30",
        {
            "rates": {
                "start_utc": start.isoformat(),
                "deltas_in_minutes": [15] * 11,
                "values": [0.30 + 0.01 * i for i in range(12)],
            }
        },
    )
    coordinator = await _setup(
        hass, _entry(_zone(), price_entity="sensor.evcc_forecast_planner")
    )
    cov = coordinator.data["vt"].price_coverage_hours
    # 12 points, 15 min apart, first one an hour ago -> last one ~1.75 h ahead.
    assert cov is not None and 1.5 <= cov <= 2.0
    rec = [s for s in hass.states.async_all("sensor") if "recommended" in s.entity_id]
    assert rec[0].attributes["price_coverage_hours"] == cov


# ------------------------------------------------- bootstrap: stamps and mode
def _mk_state(entity, state, attrs, changed, updated=None):
    return State(
        entity, state, attrs, last_changed=changed, last_updated=updated or changed
    )


async def _bootstrap(hass, coordinator, raw, days=2):
    class _Instance:
        async def async_add_executor_job(self, fn, *args):
            return raw

    with patch(
        "homeassistant.components.recorder.get_instance", return_value=_Instance()
    ):
        await services._bootstrap_zone(
            hass, coordinator, coordinator._zone_configs()[0], days
        )
    return coordinator._zones["vt"]


async def test_bootstrap_stamps_attribute_pairs_with_last_updated(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    """Attribute-only updates keep ``last_changed``; the series must follow ``last_updated``."""
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone()))
    start = dt_util.utcnow() - timedelta(days=2)
    raw = {
        "climate.vt": [
            _mk_state(
                "climate.vt",
                "heat",
                {
                    "current_temperature": 19.0 + 2.0 * (h / 47.0),
                    "temperature": 21.0,
                },
                changed=start,  # the state string never changed
                updated=start + timedelta(hours=h),
            )
            for h in range(48)
        ]
    }
    core = await _bootstrap(hass, coordinator, raw)
    indoor = [row[0] for row in core.buffer]
    assert core.buffer
    assert max(indoor) - min(indoor) > 1.5  # the ramp survives resampling


async def test_bootstrap_zeroes_duty_when_the_zone_is_not_heating(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    zone = _zone(**{CONF_HEAT_INPUT_ENTITY: "sensor.vt_power"})
    coordinator = await _setup(hass, _entry(zone))
    start = dt_util.utcnow() - timedelta(days=2)
    raw = {
        "climate.vt": [
            _mk_state(
                "climate.vt",
                "heat" if h < 24 else "cool",
                {"current_temperature": 20.0 + 0.3 * np.sin(h / 3.0), "temperature": 21.0},
                start + timedelta(hours=h),
            )
            for h in range(48)
        ],
        "sensor.vt_power": [
            _mk_state("sensor.vt_power", "50", {"unit_of_measurement": "%"}, start + timedelta(hours=h))
            for h in range(48)
        ],
    }
    core = await _bootstrap(hass, coordinator, raw)
    assert core.buffer
    first, last = core.buffer[2], core.buffer[-3]
    assert first[3] == 0.5  # heating: 50 %
    assert last[3] == 0.0  # cooling mode: the duty is not heat input
