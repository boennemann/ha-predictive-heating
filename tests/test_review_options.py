"""Review fixes: optional entity fields of the options flow must be clearable."""

from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from custom_components.predictive_heating.const import (
    CONF_CLIMATE_ENTITY,
    CONF_FLOW_TEMP_SENSOR,
    CONF_HEAT_INPUT_ENTITY,
    CONF_PRICE_ENTITY,
    CONF_SOLAR_FORECAST_ENTITIES,
    CONF_VENTILATION_SENSOR,
    CONF_WEATHER_ENTITY,
    CONF_ZONES,
    DOMAIN,
)


async def _open(hass, entry, step):
    result = await hass.config_entries.options.async_init(entry.entry_id)
    return await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": step}
    )


async def _entry_with_values(hass: HomeAssistant):
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_WEATHER_ENTITY: "weather.home",
            CONF_PRICE_ENTITY: "sensor.price",  # set during initial setup
        },
        options={
            CONF_ZONES: [],
            CONF_FLOW_TEMP_SENSOR: "sensor.flow",
            CONF_VENTILATION_SENSOR: "sensor.vent",
        },
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_global_form_suggests_values_instead_of_defaulting(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    entry = await _entry_with_values(hass)
    result = await _open(hass, entry, "global")
    markers = {str(k): k for k in result["data_schema"].schema}
    flow = markers[CONF_FLOW_TEMP_SENSOR]
    assert flow.description == {"suggested_value": "sensor.flow"}
    # No default means a cleared field stays cleared.
    from voluptuous import UNDEFINED

    assert flow.default is UNDEFINED
    assert markers[CONF_PRICE_ENTITY].default is UNDEFINED


async def test_clearing_global_optional_entities_removes_them(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    entry = await _entry_with_values(hass)
    result = await _open(hass, entry, "global")
    # Everything optional is submitted empty (the fields are not in user_input).
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_WEATHER_ENTITY: "weather.home"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY, result
    data = result["data"]
    assert CONF_FLOW_TEMP_SENSOR not in data
    assert CONF_VENTILATION_SENSOR not in data
    # The price entity lives in entry.data: it is shadowed, not resurrected.
    assert data.get(CONF_PRICE_ENTITY) is None
    await hass.async_block_till_done()
    merged = {**entry.data, **entry.options}
    assert not merged.get(CONF_PRICE_ENTITY)
    assert not merged.get(CONF_FLOW_TEMP_SENSOR)


async def test_kept_global_values_survive_a_resubmit(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    entry = await _entry_with_values(hass)
    result = await _open(hass, entry, "global")
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_WEATHER_ENTITY: "weather.home", CONF_FLOW_TEMP_SENSOR: "sensor.flow"},
    )
    assert result["data"][CONF_FLOW_TEMP_SENSOR] == "sensor.flow"
    assert CONF_VENTILATION_SENSOR not in result["data"]


async def test_zone_resubmitted_without_optional_entities_drops_them(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    entry = await _entry_with_values(hass)
    hass.states.async_set(
        "climate.vt",
        "heat",
        {"current_temperature": 20.0, "temperature": 21.0, "min_temp": 14, "max_temp": 26,
         "target_temp_step": 0.5, "supported_features": 1},
    )
    result = await _open(hass, entry, "add_zone")
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_CLIMATE_ENTITY: "climate.vt",
            CONF_HEAT_INPUT_ENTITY: "climate.vt",
            CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_a"],
        },
    )
    assert CONF_HEAT_INPUT_ENTITY in result["data"][CONF_ZONES][0]
    await hass.async_block_till_done()
    result = await _open(hass, entry, "add_zone")
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_CLIMATE_ENTITY: "climate.vt", CONF_SOLAR_FORECAST_ENTITIES: []},
    )
    zone = result["data"][CONF_ZONES][0]
    assert CONF_HEAT_INPUT_ENTITY not in zone
    assert CONF_SOLAR_FORECAST_ENTITIES not in zone
