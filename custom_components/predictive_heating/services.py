"""Services: bootstrap training, model reset, and comfort-profile updates."""

from __future__ import annotations

from datetime import timedelta
import logging

import voluptuous as vol

from homeassistant.core import HomeAssistant, ServiceCall
import homeassistant.helpers.config_validation as cv
from homeassistant.util import dt as dt_util

from .const import (
    CONF_CLIMATE_ENTITY,
    CONF_COMFORT_MAX,
    CONF_COMFORT_MIN,
    CONF_COMFORT_TARGET,
    CONF_OUTDOOR_SENSOR,
    CONF_STEP_MINUTES,
    CONF_TEMP_SENSOR,
    CONF_VENTILATION_SENSOR,
    CONF_WEATHER_ENTITY,
    CONF_WINDOW_SENSORS,
    CONF_ZONE_ID,
    DEFAULT_STEP_MINUTES,
    DOMAIN,
    FLOW_TEMP_MAX,
    FLOW_TEMP_MIN,
    PLAUSIBLE_TEMP_MAX,
    PLAUSIBLE_TEMP_MIN,
    WINDOW_RECOVERY_HOLD,
)
from . import inputs
from .climate_io import setpoint_from_attributes
from .forecast import clear_sky_index
from .models.identification import batch_fit_auto
from .models.rc_model_3r2c import RCModel3R2C
from .models.residual_tracker import ResidualTracker

_LOGGER = logging.getLogger(__name__)

SERVICE_TRAIN_NOW = "train_now"
SERVICE_RESET_MODEL = "reset_model"
SERVICE_SET_COMFORT_PROFILE = "set_comfort_profile"

TRAIN_SCHEMA = vol.Schema(
    {
        vol.Optional("zone_id"): cv.string,
        vol.Optional("days", default=7): vol.All(int, vol.Range(min=1, max=60)),
    }
)
RESET_SCHEMA = vol.Schema({vol.Optional("zone_id"): cv.string})
COMFORT_SCHEMA = vol.Schema(
    {
        vol.Required("zone_id"): cv.string,
        vol.Optional(CONF_COMFORT_MIN): vol.Coerce(float),
        vol.Optional(CONF_COMFORT_TARGET): vol.Coerce(float),
        vol.Optional(CONF_COMFORT_MAX): vol.Coerce(float),
    }
)


def _iter_coordinators(hass: HomeAssistant):
    for key, value in hass.data.get(DOMAIN, {}).items():
        if key == "master_enabled":
            continue
        yield value["coordinator"]


def _plausible(value: float) -> bool:
    return PLAUSIBLE_TEMP_MIN <= value <= PLAUSIBLE_TEMP_MAX


def _stamp(state):
    """Time of an attribute-bearing history state (``last_updated``).

    ``last_changed`` only moves when the state string changes, so it is stale
    for series that live in attributes (current_temperature, power_percent).
    """
    return getattr(state, "last_updated", None) or state.last_changed


def _resample(pairs, grid):
    """Zero-order-hold a list of (time, value) pairs onto grid times."""
    out = []
    pairs = sorted(pairs, key=lambda p: p[0])
    idx = 0
    last = None
    for t in grid:
        while idx < len(pairs) and pairs[idx][0] <= t:
            last = pairs[idx][1]
            idx += 1
        out.append(last)
    return out


def _solar_resample(states, grid, require_series: bool = False):
    """Each grid time takes the latest state at or before it and evaluates its
    forecast series at that time (same rule as the live ``solar_now_ex``).

    ``require_series``: the entity has a forecast series live, so its *state*
    is not a usable power value (Solcast: a daily kWh total) -- a history state
    without a series (the recorder may exclude the attribute) yields ``None``
    instead of falling back to the state.
    """
    out = []
    idx = 0
    last = None
    for t in grid:
        while idx < len(states) and _stamp(states[idx]) <= t:
            last = states[idx]
            idx += 1
        if last is None:
            out.append(None)
        elif require_series:
            out.append(inputs._series_value_at(last, t, None))
        else:
            out.append(inputs.solar_value_at(last, t))
    return out


async def _bootstrap_zone(hass: HomeAssistant, coordinator, cfg: dict, days: int) -> None:
    from homeassistant.components.recorder import get_instance, history

    climate_entity = cfg[CONF_CLIMATE_ENTITY]
    temp_sensor = cfg.get(CONF_TEMP_SENSOR)
    outdoor_sensor = cfg.get(CONF_OUTDOOR_SENSOR) or coordinator._global(
        CONF_OUTDOOR_SENSOR
    )
    vent_sensor = coordinator._global(CONF_VENTILATION_SENSOR)
    step_min = coordinator._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
    weather_entity = (
        None if outdoor_sensor else coordinator._global(CONF_WEATHER_ENTITY)
    )

    end = dt_util.utcnow()
    start = end - timedelta(days=days)
    entity_ids = [climate_entity]
    if temp_sensor:
        entity_ids.append(temp_sensor)
    if outdoor_sensor:
        entity_ids.append(outdoor_sensor)
    elif weather_entity:
        entity_ids.append(weather_entity)
    if vent_sensor:
        entity_ids.append(vent_sensor)
    zi = coordinator.zone_inputs(cfg)
    for extra in (
        *zi.solar_entities,
        zi.heat_entity,
        zi.flow_sensor if zi.flow_on else None,
    ):
        if extra and extra not in entity_ids:
            entity_ids.append(extra)
    window_sensors = inputs.window_sensor_ids(cfg.get(CONF_WINDOW_SENSORS))
    for extra in window_sensors:
        if extra not in entity_ids:
            entity_ids.append(extra)

    raw = await get_instance(hass).async_add_executor_job(
        history.get_significant_states,
        hass,
        start,
        end,
        entity_ids,
        None,
        True,
    )

    # History pairs read from *attributes* are stamped with ``last_updated``:
    # ``last_changed`` only moves when the state string changes (e.g. "heat"),
    # so an attribute-only update (a new current_temperature) would keep an old
    # timestamp and smear the resampled series.
    indoor_pairs, setpoint_pairs, outdoor_pairs, vent_pairs = [], [], [], []
    mode_pairs = []
    for state in raw.get(climate_entity, []):
        ts = _stamp(state)
        mode_pairs.append((ts, inputs.heating_active(state)))
        try:
            if temp_sensor is None:
                cur = state.attributes.get("current_temperature")
                if cur is not None and _plausible(float(cur)):
                    indoor_pairs.append((ts, float(cur)))
            sp = setpoint_from_attributes(state.attributes)
            if sp is not None:
                setpoint_pairs.append((ts, sp))
        except (TypeError, ValueError):
            continue
    if temp_sensor:
        for state in raw.get(temp_sensor, []):
            try:
                if _plausible(float(state.state)):
                    indoor_pairs.append((state.last_changed, float(state.state)))
            except (TypeError, ValueError):
                continue
    if outdoor_sensor:
        for state in raw.get(outdoor_sensor, []):
            try:
                if _plausible(float(state.state)):
                    outdoor_pairs.append((state.last_changed, float(state.state)))
            except (TypeError, ValueError):
                continue
    elif weather_entity:
        for state in raw.get(weather_entity, []):
            temp = state.attributes.get("temperature")
            if temp is None:
                continue
            try:
                if _plausible(float(temp)):
                    outdoor_pairs.append((_stamp(state), float(temp)))
            except (TypeError, ValueError):
                continue
    if vent_sensor:
        for state in raw.get(vent_sensor, []):
            try:
                if _plausible(float(state.state)):
                    vent_pairs.append((state.last_changed, float(state.state)))
            except (TypeError, ValueError):
                continue

    # Rich inputs: measured duty, flow temperature and solar entity histories.
    duty_pairs, flow_pairs = [], []
    if zi.measured:
        for state in raw.get(zi.heat_entity, []):
            # Gated by the operating mode for a climate entity; a sensor's
            # mode comes from the zone's climate history (applied below).
            duty = (
                inputs.read_heat_duty(state, zi.heat_attribute, state)
                if state.entity_id.startswith("climate.")
                else inputs.read_duty(state, zi.heat_attribute)
            )
            if duty is not None:
                stamp = (
                    _stamp(state)
                    if (zi.heat_attribute or state.entity_id.startswith("climate."))
                    else state.last_changed
                )
                duty_pairs.append((stamp, duty))
    if zi.flow_on:
        for state in raw.get(zi.flow_sensor, []):
            try:
                value = float(state.state)
            except (TypeError, ValueError):
                continue
            if FLOW_TEMP_MIN <= value <= FLOW_TEMP_MAX:
                flow_pairs.append((state.last_changed, value))
    solar_states = []
    live_series = []
    for entity in zi.solar_entities:
        solar_states.append(sorted(raw.get(entity, []), key=_stamp))
        live = hass.states.get(entity)
        # A series is required for history only when the state is NOT itself the
        # current power (e.g. Solcast's daily kWh state). PVnode-style sensors whose
        # state tracks their own series can be bootstrapped from state history.
        live_series.append(
            live is not None
            and bool(inputs.parse_forecast_series(live.attributes)[0])
            and not inputs.state_tracks_series(live)
        )
    missing = [
        e
        for e, states, has_live in zip(zi.solar_entities, solar_states, live_series)
        if has_live and not any(inputs.parse_forecast_series(s.attributes)[0] for s in states)
    ]
    if missing:
        _LOGGER.warning(
            "Zone %s: %s publish a forecast series live but none in the recorder "
            "history; bootstrap rows that need their solar value are skipped",
            cfg.get(CONF_ZONE_ID),
            ", ".join(missing),
        )

    if len(indoor_pairs) < 10:
        _LOGGER.warning(
            "Not enough history to bootstrap zone %s", cfg.get(CONF_ZONE_ID)
        )
        return

    n = int(days * 24 * 60 / step_min)
    grid = [start + timedelta(minutes=step_min * k) for k in range(n)]
    indoor = _resample(indoor_pairs, grid)
    setpoint = _resample(setpoint_pairs, grid)
    outdoor = _resample(outdoor_pairs, grid) if outdoor_pairs else [None] * n
    vent = _resample(vent_pairs, grid) if vent_pairs else [None] * n
    first_outdoor = next((v for v in outdoor if v is not None), None)
    if first_outdoor is not None:
        for k in range(n):
            if outdoor[k] is None:
                outdoor[k] = first_outdoor
            else:
                break

    lat = hass.config.latitude if hass.config.latitude is not None else 0.0
    lon = hass.config.longitude if hass.config.longitude is not None else 0.0

    duty = _resample(duty_pairs, grid) if duty_pairs else [None] * n
    flow = _resample(flow_pairs, grid) if flow_pairs else [None] * n
    solar_series = [
        _solar_resample(states, grid, require_series=has_live)
        for states, has_live in zip(solar_states, live_series)
    ]
    # A sensor-type heat input takes the operating mode from the climate history.
    mode = (
        _resample(mode_pairs, grid)
        if zi.measured and not zi.heat_entity.startswith("climate.")
        else None
    )

    # Rows that touch an open window, its recovery, or a time before the
    # contact's first reading are not learned from (same rule as the live path).
    window_blocks = (
        inputs.window_freeze_blocks(
            [raw.get(entity, []) for entity in window_sensors],
            start,
            end,
            WINDOW_RECOVERY_HOLD,
        )
        if window_sensors
        else []
    )
    window_skipped = 0

    samples = []
    for k in range(n - 1):
        if indoor[k] is None or indoor[k + 1] is None:
            continue
        if window_blocks and inputs.in_blocks(window_blocks, grid[k], grid[k + 1]):
            window_skipped += 1
            continue
        if zi.measured:
            if duty[k] is None or (zi.flow_on and flow[k] is None):
                continue
            duty_k = duty[k]
            if mode is not None:
                if mode[k] is None:
                    continue
                if not mode[k]:
                    duty_k = 0.0
            u = inputs.effective_u(
                duty_k,
                flow[k] if zi.flow_on else None,
                indoor[k],
                zi.flow_ref_delta,
            )
        else:
            if setpoint[k] is None:
                continue
            u = RCModel3R2C.heat_demand(setpoint[k], indoor[k])
        t_out = outdoor[k] if outdoor[k] is not None else 8.0
        if zi.solar_entities:
            # Same rule as the live path: every configured entity must have a
            # value, otherwise part of the roof is missing from this sample.
            values = [s[k] for s in solar_series]
            if len(values) < len(zi.solar_entities) or any(v is None for v in values):
                continue
            sol = max(
                inputs.SOL_MIN,
                min(inputs.SOL_MAX, sum(values) / zi.solar_scale),
            )
        else:
            sol = clear_sky_index(grid[k], lat, lon)
        hour = grid[k].hour
        row = (indoor[k], t_out, sol, u, indoor[k + 1], hour, vent[k])
        if zi.flow_on:
            row = (*row, flow[k])
        samples.append(row)

    if not samples and (zi.measured or zi.solar_entities or window_sensors):
        # Keep the current model: fitting nothing would replace it with the prior.
        _LOGGER.warning(
            "No usable history of the configured rich inputs for zone %s "
            "(%d rows skipped for open or unknown window contacts)",
            cfg.get(CONF_ZONE_ID),
            window_skipped,
        )
        return

    model = batch_fit_auto(samples, step_minutes=step_min, duty_input=zi.measured)
    zone_id = cfg[CONF_ZONE_ID]
    core = coordinator._zones.get(zone_id)
    if core is not None:
        core.residual_tracker = ResidualTracker(init_scale=model.rmse if model.rmse else 0.1)
        core.last_obs = None
        core.last_buffer_obs = None
        core.disturbance_until = None
        core.hold_setpoint = None
        core.model = model
        core.buffer = [list(s) for s in samples]
        core.coasting = False
        core.hourly_bias = model.hourly_bias.copy()
        if hasattr(model, 'tw'):
            core.tw = model.tw
    if core is not None:
        core.flow_curve = None
    coordinator.store.set_model(zone_id, model)
    coordinator.store.set_signature(zone_id, zi.signature)
    coordinator.store.set_buffer(zone_id, [list(s) for s in samples])
    _LOGGER.info(
        "Bootstrapped zone %s from %d samples (rmse=%s, %d rows skipped for "
        "window contacts)",
        zone_id,
        len(samples),
        model.rmse,
        window_skipped,
    )


def async_register_services(hass: HomeAssistant) -> None:
    if hass.services.has_service(DOMAIN, SERVICE_TRAIN_NOW):
        return

    async def _train(call: ServiceCall) -> None:
        zone_id = call.data.get("zone_id")
        days = call.data.get("days", 7)
        for coordinator in _iter_coordinators(hass):
            for cfg in coordinator._zone_configs():
                if zone_id and cfg[CONF_ZONE_ID] != zone_id:
                    continue
                await _bootstrap_zone(hass, coordinator, cfg, days)
            await coordinator.store.async_save()
            await coordinator.async_request_refresh()

    async def _reset(call: ServiceCall) -> None:
        zone_id = call.data.get("zone_id")
        for coordinator in _iter_coordinators(hass):
            for cfg in coordinator._zone_configs():
                if zone_id and cfg[CONF_ZONE_ID] != zone_id:
                    continue
                coordinator.reset_zone(cfg[CONF_ZONE_ID])
            await coordinator.store.async_save()
            await coordinator.async_request_refresh()

    async def _set_comfort(call: ServiceCall) -> None:
        zone_id = call.data["zone_id"]
        for coordinator in _iter_coordinators(hass):
            for key in (CONF_COMFORT_MIN, CONF_COMFORT_TARGET, CONF_COMFORT_MAX):
                if key in call.data:
                    coordinator.set_zone_override(zone_id, key, float(call.data[key]))
            await coordinator.async_request_refresh()

    hass.services.async_register(DOMAIN, SERVICE_TRAIN_NOW, _train, schema=TRAIN_SCHEMA)
    hass.services.async_register(DOMAIN, SERVICE_RESET_MODEL, _reset, schema=RESET_SCHEMA)
    hass.services.async_register(
        DOMAIN, SERVICE_SET_COMFORT_PROFILE, _set_comfort, schema=COMFORT_SCHEMA
    )


def async_unregister_services(hass: HomeAssistant) -> None:
    for service in (SERVICE_TRAIN_NOW, SERVICE_RESET_MODEL, SERVICE_SET_COMFORT_PROFILE):
        if hass.services.has_service(DOMAIN, service):
            hass.services.async_remove(DOMAIN, service)
