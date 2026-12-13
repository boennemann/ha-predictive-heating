"""Review fixes: measured duty only counts while the zone heats (live path)."""

import pytest
from homeassistant.core import HomeAssistant

from custom_components.predictive_heating.const import (
    CONF_HEAT_INPUT_ATTRIBUTE,
    CONF_HEAT_INPUT_ENTITY,
)

from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone


async def test_duty_is_zero_while_the_climate_is_cooling(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass, power_percent=40.0)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    assert coordinator.data["vt"].u_now == pytest.approx(0.4)

    attrs = dict(hass.states.get("climate.vt").attributes)
    hass.states.async_set("climate.vt", "cool", attrs)  # VT in ac_mode
    await coordinator.async_refresh()
    assert coordinator.data["vt"].u_now == 0.0


async def test_sensor_heat_input_takes_the_mode_from_the_climate_entity(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    hass.states.async_set("sensor.vt_power", "50", {"unit_of_measurement": "%"})
    zone = _zone(
        **{**RICH_ZONE, CONF_HEAT_INPUT_ENTITY: "sensor.vt_power", CONF_HEAT_INPUT_ATTRIBUTE: ""}
    )
    coordinator = await _setup(hass, _entry(zone))
    assert coordinator.data["vt"].u_now == pytest.approx(0.5)

    attrs = dict(hass.states.get("climate.vt").attributes)
    hass.states.async_set("climate.vt", "off", attrs)
    await coordinator.async_refresh()
    assert coordinator.data["vt"].u_now == 0.0
