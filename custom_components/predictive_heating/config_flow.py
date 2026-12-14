"""Config and options flow for Predictive Floor Heating."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    OptionsFlow,
)
from homeassistant.core import callback
from homeassistant.helpers import selector

from .const import (
    CONF_CLIMATE_ENTITY,
    CONF_CO2_ENTITY,
    CONF_CO2_OPTIMIZE,
    CONF_COMFORT_MAX,
    CONF_COMFORT_MIN,
    CONF_COMFORT_TARGET,
    CONF_FLOW_TEMP_REFERENCE_DELTA,
    CONF_FLOW_TEMP_SENSOR,
    CONF_HEAT_INPUT_ATTRIBUTE,
    CONF_HEAT_INPUT_ENTITY,
    CONF_HORIZON_HOURS,
    CONF_IRRADIANCE_SENSOR,
    CONF_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_PRICE_ENTITY,
    CONF_PRICE_OPTIMIZE,
    CONF_SETPOINT_LOOKAHEAD_MINUTES,
    CONF_SOLAR_FORECAST_ENTITIES,
    CONF_SOLAR_SCALE_W,
    CONF_STEP_MINUTES,
    CONF_TEMP_SENSOR,
    CONF_UPDATE_INTERVAL,
    CONF_VENTILATION_SENSOR,
    CONF_WEATHER_ENTITY,
    CONF_WINDOW_SENSORS,
    CONF_ALLOW_AUTONOMOUS_WRITES,
    CONF_ZONE_ENABLED,
    CONF_ZONE_ID,
    CONF_ZONE_MODE,
    CONF_ZONES,
    DEFAULT_COMFORT_MAX,
    DEFAULT_COMFORT_MIN,
    DEFAULT_COMFORT_TARGET,
    DEFAULT_CO2_OPTIMIZE,
    DEFAULT_FLOW_TEMP_REFERENCE_DELTA,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_MODE,
    DEFAULT_PRICE_OPTIMIZE,
    DEFAULT_SETPOINT_LOOKAHEAD_MINUTES,
    DEFAULT_SOLAR_SCALE_W,
    DEFAULT_STEP_MINUTES,
    DEFAULT_UPDATE_INTERVAL,
    DOMAIN,
    MAX_ZONES,
    MODES,
    ZONE_MODE_ADVISORY,
    ZONE_MODE_AUTO,
    ZONE_MODES,
)


def _opt(key: str, value: Any) -> vol.Marker:
    """Optional key whose current value is only *suggested* in the form.

    A ``default`` would silently refill a field the user cleared (voluptuous
    inserts the default for a missing key), so an optional entity could never
    be removed. ``suggested_value`` pre-fills the field but leaves it clearable.
    It also avoids feeding ``None`` into selectors, which would fail validation.
    """
    if value is None:
        return vol.Optional(key)
    return vol.Optional(key, description={"suggested_value": value})


# Optional entity fields: left empty in the form means "remove".
GLOBAL_OPTIONAL_KEYS = (
    CONF_PRICE_ENTITY,
    CONF_CO2_ENTITY,
    CONF_OUTDOOR_SENSOR,
    CONF_VENTILATION_SENSOR,
    CONF_FLOW_TEMP_SENSOR,
)
ZONE_OPTIONAL_KEYS = (
    CONF_TEMP_SENSOR,
    CONF_OUTDOOR_SENSOR,
    CONF_IRRADIANCE_SENSOR,
    CONF_SOLAR_FORECAST_ENTITIES,
    CONF_HEAT_INPUT_ENTITY,
    CONF_WINDOW_SENSORS,
)


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == []


def _apply_cleared(
    merged: dict[str, Any],
    user_input: dict[str, Any],
    keys: tuple[str, ...],
    entry_data: dict[str, Any],
) -> None:
    """Drop optional keys the user left empty from the merged options.

    The merged dict also carries the old value (from the entry data or earlier
    options); a key missing in ``user_input`` or submitted empty means cleared.
    A value that lives in ``entry.data`` (initial setup) would shine through
    again when data and options are merged on read, so it is shadowed by
    ``None`` instead of being dropped.
    """
    for key in keys:
        if not _is_empty(user_input.get(key)):
            continue
        merged.pop(key, None)
        if key in entry_data and not _is_empty(entry_data[key]):
            merged[key] = None


def _req(key: str, value: Any) -> vol.Marker:
    if value is None:
        return vol.Required(key)
    return vol.Required(key, default=value)


def _global_schema(defaults: dict[str, Any]) -> vol.Schema:
    return vol.Schema(
        {
            _req(
                CONF_WEATHER_ENTITY, defaults.get(CONF_WEATHER_ENTITY)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="weather")
            ),
            _opt(
                CONF_PRICE_ENTITY, defaults.get(CONF_PRICE_ENTITY)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_CO2_ENTITY, defaults.get(CONF_CO2_ENTITY)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_OUTDOOR_SENSOR, defaults.get(CONF_OUTDOOR_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_VENTILATION_SENSOR, defaults.get(CONF_VENTILATION_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_FLOW_TEMP_SENSOR, defaults.get(CONF_FLOW_TEMP_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            vol.Optional(
                CONF_FLOW_TEMP_REFERENCE_DELTA,
                default=defaults.get(
                    CONF_FLOW_TEMP_REFERENCE_DELTA, DEFAULT_FLOW_TEMP_REFERENCE_DELTA
                ),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=1, max=40, step=0.5, unit_of_measurement="K"
                )
            ),
            vol.Optional(
                CONF_PRICE_OPTIMIZE,
                default=defaults.get(CONF_PRICE_OPTIMIZE, DEFAULT_PRICE_OPTIMIZE),
            ): selector.BooleanSelector(),
            vol.Optional(
                CONF_CO2_OPTIMIZE,
                default=defaults.get(CONF_CO2_OPTIMIZE, DEFAULT_CO2_OPTIMIZE),
            ): selector.BooleanSelector(),
            vol.Optional(
                CONF_MODE, default=defaults.get(CONF_MODE, DEFAULT_MODE)
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(options=MODES, translation_key="mode")
            ),
            vol.Optional(
                CONF_HORIZON_HOURS,
                default=defaults.get(CONF_HORIZON_HOURS, DEFAULT_HORIZON_HOURS),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=4, max=48, step=1, unit_of_measurement="h")
            ),
            vol.Optional(
                CONF_STEP_MINUTES,
                default=defaults.get(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=15, max=60, step=15, unit_of_measurement="min")
            ),
            vol.Optional(
                CONF_UPDATE_INTERVAL,
                default=defaults.get(CONF_UPDATE_INTERVAL, DEFAULT_UPDATE_INTERVAL),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=5, max=60, step=5, unit_of_measurement="min")
            ),
        }
    )


def _zone_schema(defaults: dict[str, Any]) -> vol.Schema:
    return vol.Schema(
        {
            _req(
                CONF_CLIMATE_ENTITY, defaults.get(CONF_CLIMATE_ENTITY)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="climate")
            ),
            vol.Optional("name", default=defaults.get("name", "")): selector.TextSelector(),
            _opt(
                CONF_TEMP_SENSOR, defaults.get(CONF_TEMP_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_OUTDOOR_SENSOR, defaults.get(CONF_OUTDOOR_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_IRRADIANCE_SENSOR, defaults.get(CONF_IRRADIANCE_SENSOR)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor")
            ),
            _opt(
                CONF_SOLAR_FORECAST_ENTITIES,
                defaults.get(CONF_SOLAR_FORECAST_ENTITIES) or None,
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor", multiple=True)
            ),
            vol.Optional(
                CONF_SOLAR_SCALE_W,
                default=defaults.get(CONF_SOLAR_SCALE_W, DEFAULT_SOLAR_SCALE_W),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0.001, max=1000000, step="any", mode=selector.NumberSelectorMode.BOX
                )
            ),
            _opt(
                CONF_HEAT_INPUT_ENTITY, defaults.get(CONF_HEAT_INPUT_ENTITY)
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain=["sensor", "climate"])
            ),
            vol.Optional(
                CONF_HEAT_INPUT_ATTRIBUTE,
                default=defaults.get(CONF_HEAT_INPUT_ATTRIBUTE, ""),
            ): selector.TextSelector(),
            _opt(
                CONF_WINDOW_SENSORS,
                defaults.get(CONF_WINDOW_SENSORS) or None,
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="binary_sensor", multiple=True)
            ),
            vol.Optional(
                CONF_SETPOINT_LOOKAHEAD_MINUTES,
                default=defaults.get(
                    CONF_SETPOINT_LOOKAHEAD_MINUTES, DEFAULT_SETPOINT_LOOKAHEAD_MINUTES
                ),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=15, max=360, step=15, unit_of_measurement="min"
                )
            ),
            vol.Optional(
                CONF_COMFORT_MIN,
                default=defaults.get(CONF_COMFORT_MIN, DEFAULT_COMFORT_MIN),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=5, max=30, step=0.5, unit_of_measurement="°C")
            ),
            vol.Optional(
                CONF_COMFORT_TARGET,
                default=defaults.get(CONF_COMFORT_TARGET, DEFAULT_COMFORT_TARGET),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=5, max=30, step=0.5, unit_of_measurement="°C")
            ),
            vol.Optional(
                CONF_COMFORT_MAX,
                default=defaults.get(CONF_COMFORT_MAX, DEFAULT_COMFORT_MAX),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(min=5, max=30, step=0.5, unit_of_measurement="°C")
            ),
            vol.Optional(
                CONF_ZONE_MODE,
                default=defaults.get(
                    CONF_ZONE_MODE,
                    # Zones with a measured heat input start advisory: the user
                    # has to opt in to autonomous setpoint writes.
                    ZONE_MODE_ADVISORY
                    if defaults.get(CONF_HEAT_INPUT_ENTITY)
                    else ZONE_MODE_AUTO,
                ),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=ZONE_MODES, translation_key="zone_mode"
                )
            ),
            vol.Optional(
                CONF_ALLOW_AUTONOMOUS_WRITES,
                default=bool(defaults.get(CONF_ALLOW_AUTONOMOUS_WRITES, False)),
            ): selector.BooleanSelector(),
            vol.Optional(
                CONF_ZONE_ENABLED, default=defaults.get(CONF_ZONE_ENABLED, True)
            ): selector.BooleanSelector(),
        }
    )


class PredictiveHeatingConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle the initial configuration."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        if self._async_current_entries():
            return self.async_abort(reason="single_instance_allowed")
        if user_input is not None:
            return self.async_create_entry(
                title="Predictive Floor Heating",
                data=user_input,
                options={CONF_ZONES: []},
            )
        return self.async_show_form(
            step_id="user", data_schema=_global_schema({})
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return PredictiveHeatingOptionsFlow(config_entry)


class PredictiveHeatingOptionsFlow(OptionsFlow):
    """Manage global settings and zones after setup."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        # NB: never assign ``self.config_entry`` -- it is a reserved property on
        # OptionsFlow whose explicit setter is deprecated and removed in newer HA
        # (raises -> 500 when opening the options dialog). Use our own attribute.
        self._entry = config_entry
        self._options = dict(config_entry.options)
        self._options.setdefault(CONF_ZONES, list(config_entry.options.get(CONF_ZONES, [])))

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="init",
            menu_options=["global", "add_zone", "remove_zone"],
        )

    async def async_step_global(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            merged = {**self._entry.data, **self._options, **user_input}
            merged[CONF_ZONES] = self._options.get(CONF_ZONES, [])
            _apply_cleared(merged, user_input, GLOBAL_OPTIONAL_KEYS, dict(self._entry.data))
            return self.async_create_entry(title="", data=merged)
        defaults = {**self._entry.data, **self._options}
        return self.async_show_form(
            step_id="global", data_schema=_global_schema(defaults)
        )

    async def async_step_add_zone(self, user_input: dict[str, Any] | None = None) -> Any:
        zones = self._options.get(CONF_ZONES, [])
        if len(zones) >= MAX_ZONES:
            return self.async_abort(reason="max_zones_reached")
        if user_input is not None:
            zone = dict(user_input)
            for key in ZONE_OPTIONAL_KEYS:
                if _is_empty(zone.get(key)):
                    zone.pop(key, None)
            climate_entity = zone[CONF_CLIMATE_ENTITY]
            zone[CONF_ZONE_ID] = climate_entity.split(".", 1)[-1]
            if not zone.get("name"):
                zone["name"] = zone[CONF_ZONE_ID].replace("_", " ").title()
            zones = [z for z in zones if z.get(CONF_ZONE_ID) != zone[CONF_ZONE_ID]]
            zones.append(zone)
            self._options[CONF_ZONES] = zones
            merged = {**self._entry.data, **self._options}
            return self.async_create_entry(title="", data=merged)
        return self.async_show_form(
            step_id="add_zone", data_schema=_zone_schema({})
        )

    async def async_step_remove_zone(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        zones = self._options.get(CONF_ZONES, [])
        if not zones:
            return self.async_abort(reason="no_zones")
        if user_input is not None:
            keep = set(user_input.get("zones", []))
            self._options[CONF_ZONES] = [
                z for z in zones if z[CONF_ZONE_ID] in keep
            ]
            merged = {**self._entry.data, **self._options}
            return self.async_create_entry(title="", data=merged)
        options = [
            selector.SelectOptionDict(value=z[CONF_ZONE_ID], label=z.get("name", z[CONF_ZONE_ID]))
            for z in zones
        ]
        schema = vol.Schema(
            {
                vol.Optional(
                    "zones", default=[z[CONF_ZONE_ID] for z in zones]
                ): selector.SelectSelector(
                    selector.SelectSelectorConfig(options=options, multiple=True)
                )
            }
        )
        return self.async_show_form(step_id="remove_zone", data_schema=schema)
