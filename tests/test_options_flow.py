"""Reproduce the options flow: open the menu and add a zone."""

from pathlib import Path

from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from custom_components.predictive_heating.const import (
    CONF_CLIMATE_ENTITY,
    CONF_WEATHER_ENTITY,
    CONF_ZONES,
    DOMAIN,
)


async def test_options_menu_and_add_zone(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    hass.states.async_set(
        "climate.stue_ka",
        "off",
        {
            "current_temperature": 21.0,
            "temperature": 21.5,
            "min_temp": 5,
            "max_temp": 30,
            "target_temp_step": 0.1,
            "supported_features": 1,
        },
    )
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})

    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_WEATHER_ENTITY: "weather.home"},
        options={CONF_ZONES: []},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Open the options flow -> should present a MENU with add_zone.
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] == FlowResultType.MENU, result
    assert "add_zone" in result["menu_options"]

    # Choose add_zone -> should show the zone form.
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "add_zone"}
    )
    assert result["type"] == FlowResultType.FORM, result
    assert result["step_id"] == "add_zone"

    # Submit a zone.
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_CLIMATE_ENTITY: "climate.stue_ka", "name": "Stue"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY, result
    zones = result["data"][CONF_ZONES]
    assert len(zones) == 1
    assert zones[0][CONF_CLIMATE_ENTITY] == "climate.stue_ka"


def test_options_flow_never_sets_reserved_config_entry():
    """Guard: assigning ``self.config_entry`` in an OptionsFlow hits a deprecated
    setter that breaks in newer HA (-> 500 when opening the dialog). We must use a
    private attribute instead."""
    src = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "predictive_heating"
        / "config_flow.py"
    ).read_text(encoding="utf-8")
    assert "self.config_entry =" not in src, (
        "Do not assign self.config_entry in OptionsFlow; use self._entry instead."
    )


async def test_options_flow_accepts_rich_input_fields(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    from custom_components.predictive_heating.const import (
        CONF_FLOW_TEMP_REFERENCE_DELTA,
        CONF_FLOW_TEMP_SENSOR,
        CONF_HEAT_INPUT_ATTRIBUTE,
        CONF_HEAT_INPUT_ENTITY,
        CONF_SETPOINT_LOOKAHEAD_MINUTES,
        CONF_SOLAR_FORECAST_ENTITIES,
        CONF_SOLAR_SCALE_W,
    )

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
            "power_percent": 30,
        },
    )
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})
    for ent in ("sensor.pv_a", "sensor.pv_b", "sensor.flow"):
        hass.states.async_set(ent, "1")

    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_WEATHER_ENTITY: "weather.home"},
        options={CONF_ZONES: []},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # Global step: flow temperature sensor + reference lift.
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "global"}
    )
    assert result["step_id"] == "global"
    schema_keys = {str(k) for k in result["data_schema"].schema}
    assert CONF_FLOW_TEMP_SENSOR in schema_keys
    assert CONF_FLOW_TEMP_REFERENCE_DELTA in schema_keys
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_WEATHER_ENTITY: "weather.home",
            CONF_FLOW_TEMP_SENSOR: "sensor.flow",
            CONF_FLOW_TEMP_REFERENCE_DELTA: 8,
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY, result
    assert result["data"][CONF_FLOW_TEMP_SENSOR] == "sensor.flow"
    assert result["data"][CONF_FLOW_TEMP_REFERENCE_DELTA] == 8
    await hass.async_block_till_done()

    # Zone step: solar forecast entities, measured heat input, lookahead.
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "add_zone"}
    )
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_CLIMATE_ENTITY: "climate.vt",
            CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_a", "sensor.pv_b"],
            CONF_SOLAR_SCALE_W: 2000,
            CONF_HEAT_INPUT_ENTITY: "climate.vt",
            CONF_HEAT_INPUT_ATTRIBUTE: "power_percent",
            CONF_SETPOINT_LOOKAHEAD_MINUTES: 90,
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY, result
    zone = result["data"][CONF_ZONES][0]
    assert zone[CONF_SOLAR_FORECAST_ENTITIES] == ["sensor.pv_a", "sensor.pv_b"]
    assert zone[CONF_SOLAR_SCALE_W] == 2000
    assert zone[CONF_HEAT_INPUT_ENTITY] == "climate.vt"
    assert zone[CONF_HEAT_INPUT_ATTRIBUTE] == "power_percent"
    assert zone[CONF_SETPOINT_LOOKAHEAD_MINUTES] == 90
    # Everything unset keeps its documented default.
    await hass.async_block_till_done()


async def test_zone_form_defaults_do_not_enable_rich_inputs(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    from custom_components.predictive_heating.const import (
        CONF_HEAT_INPUT_ENTITY,
        CONF_SOLAR_FORECAST_ENTITIES,
    )

    hass.states.async_set(
        "climate.stue_ka",
        "off",
        {"current_temperature": 21.0, "temperature": 21.5, "min_temp": 5, "max_temp": 30,
         "target_temp_step": 0.1, "supported_features": 1},
    )
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})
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
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_CLIMATE_ENTITY: "climate.stue_ka"}
    )
    zone = result["data"][CONF_ZONES][0]
    assert CONF_HEAT_INPUT_ENTITY not in zone
    assert CONF_SOLAR_FORECAST_ENTITIES not in zone
