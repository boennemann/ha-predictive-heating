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
