"""Round 3 review fixes."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.core import HomeAssistant

from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone
from custom_components.predictive_heating.const import (
    CONF_ALLOW_AUTONOMOUS_WRITES,
    CONF_CLIMATE_ENTITY,
    CONF_HEAT_INPUT_ENTITY,
    CONF_STEP_MINUTES,
    CONF_UPDATE_INTERVAL,
    CONF_WEATHER_ENTITY,
    CONF_ZONE_MODE,
    CONF_ZONES,
    DOMAIN,
    ZONE_MODE_AUTO,
)
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C


async def test_ui_created_measured_zone_is_not_autonomous(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    calls = []
    hass.services.async_register("climate", "set_temperature", lambda call: calls.append(call))
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})
    hass.states.async_set(
        "climate.vt",
        "heat",
        {"current_temperature": 18.0, "temperature": 18.0, "min_temp": 14, "max_temp": 26,
         "target_temp_step": 0.5, "supported_features": 1, "power_percent": 40.0},
    )
    entry = MockConfigEntry(
        domain=DOMAIN, data={CONF_WEATHER_ENTITY: "weather.home"}, options={CONF_ZONES: []}
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "add_zone"}
    )
    # The form offers the opt-in.
    assert CONF_ALLOW_AUTONOMOUS_WRITES in {str(k) for k in result["data_schema"].schema}
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_CLIMATE_ENTITY: "climate.vt", CONF_HEAT_INPUT_ENTITY: "climate.vt"},
    )
    zone = result["data"][CONF_ZONES][0]
    assert zone[CONF_ALLOW_AUTONOMOUS_WRITES] is False
    assert zone[CONF_ZONE_MODE] == ZONE_MODE_AUTO  # the mode default alone must not suffice
    await hass.async_block_till_done()

    coordinator = hass.data[DOMAIN][entry.entry_id]["coordinator"]
    core = coordinator._zones["vt"]
    core.model = RCModel3R2C(
        params=np.array([0.02, 0.1, 0.25, 0.0, 0.05, 0.01, 0.0]),
        rmse=0.1, n_samples=500, step_minutes=30,
    )
    calls.clear()
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert coordinator.data["vt"].advisory is True
    assert calls == []


# ------------------------------------------------------------ 2: buffer gap
@pytest.mark.parametrize(
    "step,interval",
    [(15, u) for u in (25, 30, 45, 60)]
    + [(30, u) for u in (25, 50, 55, 60)]
    + [(45, 35), (45, 40), (60, 50)],
)
async def test_buffer_fills_for_any_step_update_combination(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, step, interval
):
    _set_states(hass)
    coordinator = await _setup(
        hass,
        _entry(
            _zone(**RICH_ZONE),
            **{CONF_STEP_MINUTES: step, CONF_UPDATE_INTERVAL: interval},
        ),
    )
    core = coordinator._zones["vt"]
    assert core.last_buffer_obs is not None
    for _ in range(4):
        # One update interval passes (shift all stored times instead of waiting).
        shift = timedelta(minutes=interval)
        core.last_obs["time"] -= shift
        if core.last_buffer_obs is not None:
            core.last_buffer_obs["time"] -= shift
        await coordinator.async_refresh()
        if core.buffer:
            break
    assert core.buffer, f"buffer never filled for step={step} update={interval}"


# --------------------------------------------- 5: bootstrap solar w/o history series
def _hist_raw(h_range=48, pv_attrs=None, pv_state="9999"):
    from datetime import timedelta as td

    from homeassistant.core import State
    from homeassistant.util import dt as dt_util

    start = dt_util.utcnow() - td(days=2)

    def mk(entity, state, attrs, h):
        ts = start + td(hours=h)
        return State(entity, state, attrs, last_changed=ts, last_updated=ts)

    return {
        "climate.vt": [
            mk("climate.vt", "heat",
               {"current_temperature": 20.0 + 0.5 * np.sin(h / 4.0), "temperature": 21.0,
                "power_percent": 50.0}, h)
            for h in range(h_range)
        ],
        "sensor.pv_se": [mk("sensor.pv_se", pv_state, pv_attrs or {}, h) for h in range(h_range)],
    }


async def _run_bootstrap(hass, coordinator, raw):
    from unittest.mock import patch

    from custom_components.predictive_heating import services

    class _Instance:
        async def async_add_executor_job(self, fn, *args):
            return raw

    with patch("homeassistant.components.recorder.get_instance", return_value=_Instance()):
        await services._bootstrap_zone(hass, coordinator, coordinator._zone_configs()[0], 2)
    return coordinator._zones["vt"]


async def test_bootstrap_skips_rows_when_a_series_entity_has_no_series_in_history(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    # Live: Solcast-like sensor with a forecast series (state = daily total).
    _set_states(hass)
    pv = hass.states.get("sensor.pv_se")
    hass.states.async_set("sensor.pv_se", "12.4", dict(pv.attributes))
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    core.buffer.clear()
    await _run_bootstrap(hass, coordinator, _hist_raw())  # history: state only
    assert not core.buffer  # no row may carry the daily total as "power"


async def test_bootstrap_falls_back_to_state_for_entities_without_a_live_series(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    hass.states.async_set("sensor.pv_se", "500")  # plain power sensor, no series
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    core.buffer.clear()
    await _run_bootstrap(hass, coordinator, _hist_raw(pv_state="200"))
    assert core.buffer
    assert {row[2] for row in core.buffer} == {0.2}  # 200 / scale 1000


async def test_bootstrap_uses_state_history_when_state_tracks_its_series(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    # PVnode: series attribute is not recorded, but the state is the current power.
    _set_states(hass)  # live state 500 == series value 500
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    core.buffer.clear()
    await _run_bootstrap(hass, coordinator, _hist_raw(pv_state="200"))
    assert core.buffer
    assert {row[2] for row in core.buffer} == {0.2}
