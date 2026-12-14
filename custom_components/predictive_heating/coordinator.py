"""DataUpdateCoordinator: the predictive control loop."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
import logging

import numpy as np

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from . import climate_io, inputs
from .const import (
    BUFFER_DAYS,
    CO2_BASELINE,
    CO2_SCALE,
    COAST_HYSTERESIS,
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
    CONF_WINDOW_SENSORS,
    CONF_WEATHER_ENTITY,
    CONF_ALLOW_AUTONOMOUS_WRITES,
    CONF_ZONE_ENABLED,
    CONF_ZONE_ID,
    CONF_ZONE_MODE,
    CONF_ZONES,
    DEFAULT_COMFORT_MAX,
    DEFAULT_COMFORT_MIN,
    DEFAULT_COMFORT_TARGET,
    DEFAULT_FLOW_TEMP_REFERENCE_DELTA,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_MODE,
    DEFAULT_SETPOINT_LOOKAHEAD_MINUTES,
    DEFAULT_SOLAR_SCALE_W,
    DEFAULT_STEP_MINUTES,
    DEFAULT_UPDATE_INTERVAL,
    DISTURBANCE_DROP_MIN,
    DISTURBANCE_DROP_SIGMA,
    DISTURBANCE_HOLD,
    SETPOINT_SETTLE,
    WINDOW_RECOVERY_HOLD,
    WINDOW_RETURN_SETTLE,
    DOMAIN,
    DUTY_KH_MIN_FRACTION,
    DUTY_KH_PRIOR_K_PER_H,
    DUTY_U_MAX,
    FIT_RMSE_AUTONOMY_THRESHOLD,
    FLOW_CURVE_MIN_DUTY,
    FLOW_CURVE_MIN_POINTS,
    KH_PRIOR_LEGACY,
    FLOW_TEMP_MAX,
    FLOW_TEMP_MIN,
    HBIAS_ALPHA,
    MAX_SAMPLE_JUMP,
    MIN_REFIT_SAMPLES,
    MODE_WEIGHTS,
    STALE_OBS_FACTOR,
    OUTLIER_ABS_CAP,
    REFIT_INTERVAL_HOURS,
    SETPOINT_READBACK_TOLERANCE,
    ZONE_MODE_ADVISORY,
    ZONE_MODE_AUTO,
)
from .control import mpc
from .forecast import (
    async_get_co2_forecast,
    async_get_price_forecast,
    async_get_weather_forecast,
    price_coverage_hours,
    solar_proxy,
)
from .models.identification import batch_fit_auto
from .models.rc_model_3r2c import RCModel3R2C
from .models.residual_tracker import ResidualTracker
from .storage import ModelStore

_LOGGER = logging.getLogger(__name__)

SAVE_EVERY = 8


def recommended_setpoint(
    indoor: float,
    comfort_min: float,
    comfort_target: float,
    comfort_max: float,
    u0: float,
    coasting: bool,
) -> float:
    """Setpoint to write this cycle.

    While coasting the heating is fully off (``comfort_min``). Otherwise track
    the target: never hold above the current temperature (let free gains cool
    the room) and add the MPC's near-term heat demand when heating is needed.
    """
    if coasting:
        return comfort_min
    base = min(indoor, comfort_target)
    return max(comfort_min, min(comfort_max, base + u0))


def update_coasting(coasting: bool, free_float, comfort_max: float) -> bool:
    """Latch the coasting state with asymmetric thresholds.

    Enter only when the whole free-float horizon stays ``COAST_HYSTERESIS`` above
    the comfort maximum; leave only when it drops ``COAST_HYSTERESIS`` below it.
    This stops the recommendation churning between ``comfort_min`` and the
    target every cycle, which also caused needless writes and overrides.
    """
    values = np.asarray(free_float, dtype=float)
    if len(values) == 0:
        return False
    if coasting:
        return bool(float(np.min(values)) >= comfort_max - COAST_HYSTERESIS)
    return bool(np.all(values >= comfort_max + COAST_HYSTERESIS))


@dataclass
class ZoneResult:
    """Published per-zone state consumed by entities."""

    zone_id: str
    name: str
    enabled: bool
    indoor: float | None = None
    current_setpoint: float | None = None
    recommended_setpoint: float | None = None
    predicted_temperature: float | None = None
    has_authority: bool = True
    manual_override: bool = False
    applied: bool = False
    advisory: bool = False
    fit_rmse: float | None = None
    estimated_savings: float | None = None
    baseline_heat_demand: float | None = None
    planned_heat_demand: float | None = None
    disturbance: bool = False
    # "window" (a contact is open, unknown or just closed), "temperature_drop"
    # (the residual heuristic) or None.
    disturbance_cause: str | None = None
    # State of the zone's window contacts; None when none are configured.
    window_open: bool | None = None
    prediction_error: float | None = None
    applied_setpoint: float | None = None
    override_remaining_min: float | None = None
    setpoint_in_sync: bool | None = None
    k_vent: float | None = None
    forecast: list[dict] = field(default_factory=list)
    horizon_hours: float | None = None
    step_minutes: int | None = None
    u_source: str = inputs.U_SOURCE_PROXY
    solar_source: str = inputs.SOLAR_SOURCE_WEATHER
    sol_now: float | None = None
    u_now: float | None = None
    sol_forecast: list[float] = field(default_factory=list)
    sol_clipped: bool = False
    flow_unavailable_since: str | None = None
    flow_curve_a: float | None = None
    flow_curve_b: float | None = None
    flow_curve_n: int | None = None
    price_coverage_hours: float | None = None


@dataclass
class _ZoneCore:
    """Internal learning/runtime state for one zone."""

    config: dict
    residual_tracker: ResidualTracker
    runtime: climate_io.ZoneRuntime
    last_obs: dict | None = None
    extra: dict = field(default_factory=dict)
    disturbance_until: object | None = None
    hold_setpoint: float | None = None
    model: RCModel3R2C | None = None
    buffer: list = field(default_factory=list)
    coasting: bool = False
    hourly_bias: np.ndarray = field(default_factory=lambda: np.zeros(24))
    tw: float = 0.0
    last_buffer_obs: dict | None = None
    flow_curve: tuple[float, float, int] | None = None
    flow_unavailable_since: object | None = None
    windows: inputs.WindowTracker = field(default_factory=inputs.WindowTracker)
    freeze_tw_at: object | None = None
    windows_missing: set = field(default_factory=set)
    # Setpoint of the thermostat at the last cycle with the windows closed.
    closed_setpoint: float | None = None
    sp_hysteresis: inputs.SetpointHysteresis = field(
        default_factory=inputs.SetpointHysteresis
    )


class PredictiveHeatingCoordinator(DataUpdateCoordinator):
    """Coordinates forecasting, learning and predictive setpoint control."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, store: ModelStore) -> None:
        self.entry = entry
        self.store = store
        self._zones: dict[str, _ZoneCore] = {}
        self.overrides: dict[str, dict] = dict(store.get_overrides())
        self.mode_override: str | None = store.get_mode_override()
        self.global_comfort: dict = {
            CONF_COMFORT_MIN: DEFAULT_COMFORT_MIN,
            CONF_COMFORT_TARGET: DEFAULT_COMFORT_TARGET,
            CONF_COMFORT_MAX: DEFAULT_COMFORT_MAX,
            **store.get_global_comfort(),
        }
        self._save_pending = False
        self._cycle = 0
        interval = self._global(CONF_UPDATE_INTERVAL, DEFAULT_UPDATE_INTERVAL)
        self._refit_cycles = max(1, int(round(REFIT_INTERVAL_HOURS * 60 / interval)))
        super().__init__(
            hass,
            _LOGGER,
            name=DOMAIN,
            update_interval=timedelta(minutes=interval),
        )

    # ----------------------------------------------------------------- config
    def _global(self, key: str, default=None):
        return {**self.entry.data, **self.entry.options}.get(key, default)

    def _zone_configs(self) -> list[dict]:
        merged = {**self.entry.data, **self.entry.options}
        return list(merged.get(CONF_ZONES, []))

    @property
    def horizon_steps(self) -> int:
        hours = self._global(CONF_HORIZON_HOURS, DEFAULT_HORIZON_HOURS)
        step = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        return max(1, int(round(hours * 60 / step)))

    # ------------------------------------------------------------- bootstrap
    def init_zones(self) -> None:
        """Initialise learning state, loading any persisted models."""
        self._zones = {}
        for cfg in self._zone_configs():
            zone_id = cfg[CONF_ZONE_ID]
            signature = self.zone_inputs(cfg).signature
            model = self.store.get_model(zone_id)
            stored_buffer = self.store.get_buffer(zone_id)
            if (model is not None or stored_buffer) and not inputs.signature_matches(
                self.store.get_signature(zone_id), signature
            ):
                _LOGGER.info(
                    "Zone %s: input configuration changed (%s -> %s); "
                    "clearing its learned model and buffer",
                    zone_id,
                    self.store.get_signature(zone_id) or "legacy",
                    signature,
                )
                self.store.clear_zone(zone_id)
                model = None
                stored_buffer = []
            self.store.set_signature(zone_id, signature)
            init_scale = model.rmse if (model is not None and model.rmse is not None) else 0.1
            self._zones[zone_id] = _ZoneCore(
                config=cfg,
                residual_tracker=ResidualTracker(init_scale=init_scale),
                runtime=climate_io.ZoneRuntime(zone_id=zone_id),
                model=model,
                buffer=[list(row) for row in stored_buffer],
                hourly_bias=model.hourly_bias.copy() if (model is not None and model.hourly_bias is not None) else np.zeros(24),
                tw=model.tw if (model is not None and hasattr(model, 'tw')) else 0.0,
            )

    def async_track_windows(self):
        """Watch the window contacts for returns from a dropout.

        A cycle only sees a contact's current state. That it was unavailable
        in between -- after which a "closed" reading is not believed for a
        while -- shows only in its state changes. Returns the unsubscribe
        callback.
        """
        watched = sorted(
            {
                entity
                for core in self._zones.values()
                for entity in inputs.window_sensor_ids(
                    core.config.get(CONF_WINDOW_SENSORS)
                )
            }
        )
        if not watched:
            return lambda: None

        @callback
        def _changed(event) -> None:
            entity_id = event.data["entity_id"]
            old = getattr(event.data.get("old_state"), "state", None)
            new = getattr(event.data.get("new_state"), "state", None)
            for core in self._zones.values():
                if entity_id in inputs.window_sensor_ids(
                    core.config.get(CONF_WINDOW_SENSORS)
                ):
                    core.windows.observe(entity_id, old, new, dt_util.utcnow())

        return async_track_state_change_event(self.hass, watched, _changed)

    def zone_param(self, zone_id: str, key: str, default):
        override = self.overrides.get(zone_id, {})
        if key in override:
            return override[key]
        for cfg in self._zone_configs():
            if cfg.get(CONF_ZONE_ID) == zone_id and key in cfg:
                return cfg[key]
        if key in self.global_comfort:
            return self.global_comfort[key]
        return default

    def set_zone_override(self, zone_id: str, key: str, value) -> None:
        self.overrides.setdefault(zone_id, {})[key] = value
        self._mark_dirty()

    def global_comfort_value(self, key: str):
        return self.global_comfort.get(key)

    def set_global_comfort(self, key: str, value: float) -> None:
        """Set a comfort bound globally and push it to every configured zone.

        Individual zones can still be adjusted afterwards; their override simply
        wins until the next ``set_global_comfort`` call.
        """
        value = float(value)
        self.global_comfort[key] = value
        self.store.set_global_comfort(self.global_comfort)
        for cfg in self._zone_configs():
            self.overrides.setdefault(cfg[CONF_ZONE_ID], {})[key] = value
        self._mark_dirty()

    def set_mode_override(self, mode: str | None) -> None:
        self.mode_override = mode
        self.store.set_mode_override(mode)
        self._mark_dirty()

    def set_master_enabled(self, enabled: bool) -> None:
        self.hass.data.setdefault(DOMAIN, {})["master_enabled"] = bool(enabled)
        self.store.set_master_enabled(bool(enabled))
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        """Persist overrides to the store and schedule a background save."""
        self.store.set_overrides(self.overrides)
        if self._save_pending:
            return
        self._save_pending = True

        async def _save() -> None:
            try:
                await self.store.async_save()
            finally:
                self._save_pending = False

        self.hass.async_create_task(_save())

    # ---------------------------------------------------------------- inputs
    def zone_inputs(self, cfg: dict) -> inputs.ZoneInputs:
        """Rich-input configuration of a zone (defaults when unconfigured)."""
        entities = cfg.get(CONF_SOLAR_FORECAST_ENTITIES) or ()
        if isinstance(entities, str):
            entities = (entities,)
        try:
            scale = float(cfg.get(CONF_SOLAR_SCALE_W) or DEFAULT_SOLAR_SCALE_W)
        except (TypeError, ValueError):
            scale = DEFAULT_SOLAR_SCALE_W
        try:
            lookahead = float(
                cfg.get(CONF_SETPOINT_LOOKAHEAD_MINUTES)
                or DEFAULT_SETPOINT_LOOKAHEAD_MINUTES
            )
        except (TypeError, ValueError):
            lookahead = float(DEFAULT_SETPOINT_LOOKAHEAD_MINUTES)
        try:
            ref = float(
                self._global(CONF_FLOW_TEMP_REFERENCE_DELTA)
                or DEFAULT_FLOW_TEMP_REFERENCE_DELTA
            )
        except (TypeError, ValueError):
            ref = DEFAULT_FLOW_TEMP_REFERENCE_DELTA
        return inputs.ZoneInputs(
            solar_entities=tuple(entities),
            solar_scale=scale,
            irradiance_sensor=cfg.get(CONF_IRRADIANCE_SENSOR) or None,
            heat_entity=cfg.get(CONF_HEAT_INPUT_ENTITY) or None,
            heat_attribute=cfg.get(CONF_HEAT_INPUT_ATTRIBUTE) or None,
            lookahead_minutes=lookahead,
            flow_sensor=self._global(CONF_FLOW_TEMP_SENSOR) or None,
            flow_ref_delta=ref,
        )

    def _read_flow(self, entity_id: str | None) -> float | None:
        """Read the heating flow temperature, or None when unusable."""
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None:
            return None
        try:
            value = float(state.state)
        except (TypeError, ValueError):
            return None
        return value if FLOW_TEMP_MIN <= value <= FLOW_TEMP_MAX else None

    def _current_outdoor_solar(
        self, cfg: dict, zi: inputs.ZoneInputs | None = None
    ) -> tuple[float, float | None, bool]:
        """Current outdoor temperature, solar input and whether sol was clipped.

        Solar precedence: solar forecast entities > irradiance sensor > weather
        proxy. With solar entities configured, each entity's own forecast series
        at "now" is used (state only for entities without a series); if any
        entity cannot be read, ``sol`` is None so the caller skips the learning
        sample instead of learning from a partial roof.
        """
        weather = self._global(CONF_WEATHER_ENTITY)
        t_out = 10.0
        sol = 0.0
        wstate = self.hass.states.get(weather) if weather else None
        if wstate is not None:
            try:
                t_out = float(wstate.attributes.get("temperature", t_out))
            except (TypeError, ValueError):
                pass
            sol = solar_proxy(
                wstate.attributes.get("cloud_coverage"),
                wstate.attributes.get("uv_index"),
            )
        outdoor_sensor = cfg.get(CONF_OUTDOOR_SENSOR) or self._global(
            CONF_OUTDOOR_SENSOR
        )
        if outdoor_sensor:
            ostate = self.hass.states.get(outdoor_sensor)
            if ostate is not None:
                try:
                    t_out = float(ostate.state)
                except (TypeError, ValueError):
                    pass
        irr_sensor = cfg.get(CONF_IRRADIANCE_SENSOR)
        if irr_sensor:
            istate = self.hass.states.get(irr_sensor)
            if istate is not None:
                try:
                    sol = max(0.0, min(1.0, float(istate.state) / 1000.0))
                except (TypeError, ValueError):
                    pass
        clipped = False
        if zi is not None and zi.solar_entities:
            sol, clipped = inputs.solar_now_ex(
                [self.hass.states.get(e) for e in zi.solar_entities], zi.solar_scale
            )
            if sol is None:
                _LOGGER.debug(
                    "Zone %s: a solar forecast entity is unreadable; "
                    "skipping this learning sample",
                    cfg.get(CONF_ZONE_ID),
                )
        return t_out, sol, clipped

    def _read_optional_temp(self, entity_id: str | None) -> float | None:
        """Read a plausible temperature from an optional sensor, else None."""
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None:
            return None
        try:
            value = float(state.state)
        except (TypeError, ValueError):
            return None
        return value if -50.0 < value < 60.0 else None

    @property
    def active_mode(self) -> str:
        return self.mode_override or self._global(CONF_MODE, DEFAULT_MODE)

    def _weights(self) -> tuple[float, float]:
        mode = self.active_mode
        w_comfort, w_energy = MODE_WEIGHTS.get(mode, MODE_WEIGHTS[DEFAULT_MODE])
        if not self._global(CONF_PRICE_OPTIMIZE, False):
            w_energy = min(w_energy, 0.05)
        return w_comfort, w_energy

    # ----------------------------------------------------------------- cycle
    async def _async_update_data(self) -> dict[str, ZoneResult]:
        self._cycle += 1
        n = self.horizon_steps
        step_min = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        weather = self._global(CONF_WEATHER_ENTITY)
        price_entity = self._global(CONF_PRICE_ENTITY)
        w_comfort, w_energy = self._weights()

        t_out_fc, sol_fc = (np.array([]), np.array([]))
        price_fc = np.array([])
        co2_entity = self._global(CONF_CO2_ENTITY)
        co2_enabled = self._global(CONF_CO2_OPTIMIZE, False)
        if weather:
            anchor = self._read_optional_temp(self._global(CONF_OUTDOOR_SENSOR))
            t_out_fc, sol_fc = await async_get_weather_forecast(
                self.hass, weather, n, step_min, anchor_temp=anchor
            )
        price_fc = await async_get_price_forecast(
            self.hass, price_entity, n, step_min
        )
        if co2_entity and co2_enabled:
            co2_fc = await async_get_co2_forecast(self.hass, co2_entity, n)
            price_fc = price_fc * (1.0 + CO2_SCALE * co2_fc / CO2_BASELINE)

        coverage = (
            price_coverage_hours(self.hass.states.get(price_entity))
            if price_entity
            else None
        )
        results: dict[str, ZoneResult] = {}
        for zone_id, core in self._zones.items():
            results[zone_id] = await self._update_zone(
                core, t_out_fc, sol_fc, price_fc, w_comfort, w_energy
            )
            results[zone_id].price_coverage_hours = coverage

        if self._cycle % SAVE_EVERY == 0:
            await self._persist()
        return results

    async def _update_zone(
        self,
        core: _ZoneCore,
        t_out_fc: np.ndarray,
        sol_fc: np.ndarray,
        price_fc: np.ndarray,
        w_comfort: float,
        w_energy: float,
    ) -> ZoneResult:
        cfg = core.config
        zone_id = cfg[CONF_ZONE_ID]
        climate_entity = cfg[CONF_CLIMATE_ENTITY]
        name = cfg.get("name", zone_id)
        enabled = bool(self.zone_param(zone_id, CONF_ZONE_ENABLED, True))

        climate_io.read_limits(self.hass, climate_entity, core.runtime)
        indoor = climate_io.read_indoor(
            self.hass, climate_entity, cfg.get(CONF_TEMP_SENSOR)
        )
        # Reject single-sample spikes (e.g. a sensor glitching to 0 C) that would
        # otherwise poison the residual tracker and the learning buffer. The last
        # accepted observation is kept, so the control loop simply coasts one step.
        if (
            indoor is not None
            and core.last_obs is not None
            and abs(indoor - core.last_obs["indoor"]) > MAX_SAMPLE_JUMP
        ):
            _LOGGER.debug(
                "Zone %s: ignoring implausible %.2f C jump (prev %.2f)",
                zone_id,
                indoor - core.last_obs["indoor"],
                core.last_obs["indoor"],
            )
            indoor = None
        current_setpoint = climate_io.read_setpoint(self.hass, climate_entity)
        zi = self.zone_inputs(cfg)
        t_out_now, sol_now, sol_clipped = self._current_outdoor_solar(cfg, zi)
        vent_now = self._read_optional_temp(self._global(CONF_VENTILATION_SENSOR))
        now = dt_util.utcnow()

        # Window/door contacts: while one is open the zone neither learns nor
        # writes a setpoint; learning stays frozen while the room recovers.
        window_sensors = inputs.window_sensor_ids(cfg.get(CONF_WINDOW_SENSORS))
        window_open = window_freeze = False
        if window_sensors:
            window_states = {
                entity: self.hass.states.get(entity) for entity in window_sensors
            }
            for entity, state in window_states.items():
                # A contact that does not exist pauses learning for good: say so.
                if state is None and entity not in core.windows_missing:
                    core.windows_missing.add(entity)
                    _LOGGER.warning(
                        "Zone %s: window contact %s has no state; learning is "
                        "paused until it reports",
                        zone_id,
                        entity,
                    )
                elif state is not None:
                    core.windows_missing.discard(entity)
            window_open, window_freeze = core.windows.update(
                window_states, now, WINDOW_RECOVERY_HOLD, WINDOW_RETURN_SETTLE
            )

        # Heat input u: measured duty (optionally scaled by the flow-temperature
        # lift) for zones with a heat-input entity, else the setpoint proxy.
        flow_now = None
        if zi.flow_on:
            flow_now = self._read_flow(zi.flow_sensor)
            if flow_now is not None:
                core.flow_unavailable_since = None
            elif core.flow_unavailable_since is None:
                core.flow_unavailable_since = now
        else:
            core.flow_unavailable_since = None
        u_now: float | None = None
        if indoor is not None:
            if zi.measured:
                duty = inputs.read_heat_duty(
                    self.hass.states.get(zi.heat_entity),
                    zi.heat_attribute,
                    self.hass.states.get(climate_entity),
                )
                if duty is not None and (flow_now is not None or not zi.flow_on):
                    u_now = inputs.effective_u(
                        duty, flow_now, indoor, zi.flow_ref_delta
                    )
            elif current_setpoint is not None:
                u_now = RCModel3R2C.heat_demand(current_setpoint, indoor)
        # Without a usable u or solar value the sample is not recorded (mixing
        # sources would corrupt the model).
        sample_ok = indoor is not None and u_now is not None and sol_now is not None

        result = ZoneResult(
            zone_id=zone_id,
            name=name,
            enabled=enabled,
            indoor=indoor,
            current_setpoint=current_setpoint,
            u_source=zi.u_source,
            solar_source=zi.solar_source,
            sol_now=None if sol_now is None else round(float(sol_now), 3),
            u_now=None if u_now is None else round(float(u_now), 3),
            flow_unavailable_since=(
                core.flow_unavailable_since.isoformat()
                if core.flow_unavailable_since is not None
                else None
            ),
        )

        result.window_open = window_open if window_sensors else None

        # 1) Disturbance detection from one-step residual.
        in_hold = core.disturbance_until is not None and now < core.disturbance_until
        disturbance = in_hold
        step_min = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        # An observation older than this (skipped cycles in between) no longer
        # describes the state one update ago: never pair it with the current one.
        max_gap = timedelta(
            minutes=STALE_OBS_FACTOR
            * self._global(CONF_UPDATE_INTERVAL, DEFAULT_UPDATE_INTERVAL)
        )
        # Buffer rows span one model step, but cycles only come every update
        # interval: the first cycle past 0.9 steps can be up to one interval
        # late, so a start older than 1.5 steps + one interval is stale.
        update_min = self._global(CONF_UPDATE_INTERVAL, DEFAULT_UPDATE_INTERVAL)
        buffer_max_gap = timedelta(minutes=STALE_OBS_FACTOR * step_min + update_min)
        prev_obs = core.last_obs
        if (
            prev_obs is not None
            and prev_obs.get("time") is not None
            and now - prev_obs["time"] > max_gap
        ):
            prev_obs = None
        if prev_obs is not None and indoor is not None:
            prev = prev_obs
            # Predicted temperature change from the batch model (or default if cold start).
            if core.model is not None:
                predicted_delta = core.model.predict_delta(
                    prev["indoor"], prev["t_out"], prev["sol"], prev["u"],
                    core.tw, prev.get("vent"),
                )
            else:
                predicted_delta = 0.0
            measured_delta = indoor - prev["indoor"]
            residual = measured_delta - predicted_delta
            result.prediction_error = round(residual, 3)

            scale = core.residual_tracker.scale
            drop_threshold = max(
                DISTURBANCE_DROP_MIN, DISTURBANCE_DROP_SIGMA * scale
            )
            if window_freeze:
                # The cause is known: the residual heuristic stays out of it.
                pass
            elif residual < -drop_threshold:
                disturbance = True
                core.disturbance_until = now + DISTURBANCE_HOLD
            elif in_hold and residual > -DISTURBANCE_DROP_MIN:
                disturbance = False
                core.disturbance_until = None

            if not disturbance and not window_freeze:
                core.residual_tracker.update(residual)

        if window_freeze:
            # A contact explains the deviation. No residual hold on top of it:
            # its held setpoint would be hours old when the window closes, and
            # control is to resume with a fresh plan at that moment.
            disturbance = False
            core.disturbance_until = None
        # No learning in either case; only the residual hold pins the setpoint.
        frozen = disturbance or window_freeze
        result.disturbance = frozen
        if window_freeze:
            result.disturbance_cause = "window"
        elif disturbance:
            result.disturbance_cause = "temperature_drop"

        # ---- Step-spaced buffering for the stable batch fit ------------------
        if sample_ok:
            lb = core.last_buffer_obs
            if lb is not None and now - lb["time"] > buffer_max_gap:
                # Stale start of a transition (skipped cycles in between).
                core.last_buffer_obs = lb = None
            elapsed_ok = (
                lb is not None
                and (now - lb["time"]).total_seconds() >= 0.9 * step_min * 60
            )
            if frozen:
                core.last_buffer_obs = None
            elif elapsed_ok:
                hour = lb["time"].hour
                row = [
                    lb["indoor"], lb["t_out"], lb["sol"], lb["u"], indoor,
                    hour, lb.get("vent"),
                ]
                if zi.flow_on:
                    row.append(lb.get("flow"))
                core.buffer.append(row)
                # Online per-hour bias update.
                if core.model is not None:
                    phi_lb = core.model.regressor(
                        lb["indoor"], lb["t_out"], lb["sol"], lb["u"],
                        tw=core.tw, vent=lb.get("vent"),
                    )
                    r = (indoor - lb["indoor"]) - float(phi_lb @ core.model.params)
                    if abs(r) <= OUTLIER_ABS_CAP and 0 <= hour < 24:
                        core.hourly_bias[hour] = (
                            (1.0 - HBIAS_ALPHA) * core.hourly_bias[hour]
                            + HBIAS_ALPHA * r
                        )
                        core.hourly_bias = np.clip(core.hourly_bias, -0.5, 0.5)
                    # Update wall temperature.
                    core.model.tw = core.tw
                    core.model.step(
                        lb["indoor"], lb["t_out"], lb["sol"], lb["u"],
                        hour=hour, vent=lb.get("vent"),
                    )
                    core.tw = core.model.tw
                core.last_buffer_obs = None
            # A row never starts inside a window freeze.
            if core.last_buffer_obs is None and not window_freeze:
                core.last_buffer_obs = {
                    "indoor": indoor,
                    "t_out": t_out_now,
                    "sol": sol_now,
                    "u": u_now,
                    "vent": vent_now,
                    "flow": flow_now,
                    "time": now,
                }
        elif indoor is not None:
            # Skipped for a missing u/sol: the next row must not start from an
            # observation taken before the gap.
            core.last_buffer_obs = None

        # No row steps the slow node during a window freeze, which would leave
        # it at its evening value for a whole night: let it follow the measured
        # room temperature instead.
        if window_freeze:
            if core.model is not None and indoor is not None:
                if core.freeze_tw_at is not None:
                    core.tw = inputs.relax_tw(
                        core.tw,
                        indoor,
                        core.model.k_wa,
                        (now - core.freeze_tw_at).total_seconds() / (step_min * 60.0),
                    )
                core.freeze_tw_at = now
        else:
            core.freeze_tw_at = None

        # Cap the rolling buffer.
        max_samples = max(MIN_REFIT_SAMPLES, int(BUFFER_DAYS * 24 * 60 / step_min))
        if len(core.buffer) > max_samples:
            del core.buffer[: len(core.buffer) - max_samples]

        # Periodically re-identify the batch model.
        if (
            self._cycle % self._refit_cycles == 0
            and len(core.buffer) >= MIN_REFIT_SAMPLES
        ):
            first_fit = core.model is None
            core.model = batch_fit_auto(
                core.buffer, step_minutes=step_min, duty_input=zi.measured,
            )
            if first_fit:
                core.hourly_bias = core.model.hourly_bias.copy()
                core.tw = core.model.tw

        if zi.flow_on:
            core.flow_curve = inputs.fit_heating_curve(
                core.buffer,
                zi.flow_ref_delta,
                min_points=FLOW_CURVE_MIN_POINTS,
                min_duty=FLOW_CURVE_MIN_DUTY,
            )
            if core.flow_curve is not None:
                result.flow_curve_a = round(core.flow_curve[0], 3)
                result.flow_curve_b = round(core.flow_curve[1], 4)
                result.flow_curve_n = core.flow_curve[2]

        # Record this observation for next cycle.
        if sample_ok:
            core.last_obs = {
                "indoor": indoor,
                "t_out": t_out_now,
                "sol": sol_now,
                "u": u_now,
                "vent": vent_now,
                "time": now,
            }
        elif indoor is not None:
            core.last_obs = None

        # Forecast/control from the batch model + online hourly bias.
        if core.model is not None:
            kwargs = dict(hourly_bias=np.clip(core.hourly_bias, -0.5, 0.5))
            kwargs['tw'] = core.tw
            model = replace(core.model, **kwargs)
        else:
            model = RCModel3R2C(
                rmse=None, n_samples=0,
                step_minutes=step_min, model_type="auto",
            )
        result.fit_rmse = model.rmse
        result.k_vent = model.k_vent

        if indoor is None or len(t_out_fc) == 0:
            return result

        comfort_target = float(
            self.zone_param(zone_id, CONF_COMFORT_TARGET, DEFAULT_COMFORT_TARGET)
        )
        comfort_min = float(
            self.zone_param(zone_id, CONF_COMFORT_MIN, DEFAULT_COMFORT_MIN)
        )
        comfort_max = float(
            self.zone_param(zone_id, CONF_COMFORT_MAX, DEFAULT_COMFORT_MAX)
        )

        first_step = now + timedelta(minutes=step_min)
        start_hour = first_step.hour
        vent_fc = (
            None if vent_now is None else np.full(len(t_out_fc), vent_now, dtype=float)
        )

        # Solar forecast for this zone: forecast entities when configured (with
        # the weather proxy as fallback only if they yield no series at all),
        # otherwise the weather proxy. An irradiance sensor has no forecast, so
        # the proxy stays the forecast source in that case.
        sol_zone = sol_fc
        if zi.solar_entities:
            grid = [
                dt_util.now() + timedelta(minutes=step_min * k)
                for k in range(len(t_out_fc))
            ]
            series, fc_clipped = inputs.solar_forecast_ex(
                [self.hass.states.get(e) for e in zi.solar_entities],
                grid,
                zi.solar_scale,
            )
            result.sol_clipped = bool(sol_clipped or fc_clipped)
            if series is not None:
                sol_zone = series
            else:
                _LOGGER.debug(
                    "Zone %s: solar entities provide no forecast series; "
                    "using the weather proxy",
                    zone_id,
                )
        result.sol_forecast = [round(float(v), 3) for v in sol_zone[:8]]

        solve_kwargs: dict = {}
        if zi.measured:
            if zi.flow_on and core.flow_curve is not None:
                # Only a fitted heating curve is trusted to bound the input; the
                # lift is measured against comfort_max (the warmest room the
                # plan may ask for), not the target. With a curve the forecast
                # depends on the outdoor temperature only.
                flow_pred = inputs.predict_flow(core.flow_curve, 0.0, t_out_fc)
                solve_kwargs["u_max"] = inputs.flow_u_max(
                    flow_pred, comfort_max, zi.flow_ref_delta
                )
            else:
                solve_kwargs["u_max"] = DUTY_U_MAX

        plan = mpc.solve(
            model=model,
            t0=indoor,
            t_out=t_out_fc,
            sol=sol_zone,
            price=price_fc,
            comfort_target=comfort_target,
            comfort_min=comfort_min,
            comfort_max=comfort_max,
            w_comfort=w_comfort,
            # u is a 0..1 duty for measured zones: scale the energy weight by the
            # heating gain so a kelvin costs the same as in a legacy zone.
            w_energy=w_energy
            * (max(model.kh, 1e-3) / KH_PRIOR_LEGACY if zi.measured else 1.0),
            start_hour=start_hour,
            vent=vent_fc,
            **solve_kwargs,
        )

        free_float = np.asarray(plan.free_float, dtype=float)
        core.coasting = update_coasting(core.coasting, free_float, comfort_max)
        has_authority = not core.coasting

        if zi.measured:
            # The thermostat's own loop tracks a reference: hand it the planned
            # temperature a little ahead instead of adding heat demand to it.
            u_max_cfg = solve_kwargs.get("u_max", DUTY_U_MAX)
            u_max0 = float(np.atleast_1d(u_max_cfg)[0])
            heating_plan = inputs.is_heating_plan(
                float(plan.u0), u_max0, previous=core.sp_hysteresis.heating
            )
            recommended = inputs.lookahead_setpoint(
                plan.temperature,
                step_min,
                zi.lookahead_minutes,
                comfort_min,
                comfort_max,
                core.coasting,
                fallback=indoor,
                heating=heating_plan,
                comfort_target=comfort_target,
                quantum=core.runtime.effective_step or core.runtime.step or None,
                saturated=float(plan.u0) >= inputs.SATURATED_FRACTION * u_max0,
            )
            # Hold against one-cycle plan jitter (see SetpointHysteresis).
            recommended = core.sp_hysteresis.update(
                recommended,
                heating_plan,
                core.runtime.effective_step or core.runtime.step or 0.1,
                comfort_min,
                comfort_max,
                comfort_target,
            )
        else:
            recommended = recommended_setpoint(
                indoor,
                comfort_min,
                comfort_target,
                comfort_max,
                plan.u0,
                core.coasting,
            )

        if disturbance and core.hold_setpoint is not None:
            recommended = core.hold_setpoint
        if window_open:
            # Never steer against an open window: leave the thermostat as it
            # is. Shown is what it had with the windows closed: in its own
            # window-open mode a thermostat may report a frost setpoint.
            held = core.closed_setpoint
            if held is None:
                held = current_setpoint
            if held is not None:
                recommended = held

        result.recommended_setpoint = climate_io.quantise(recommended, core.runtime)
        result.applied_setpoint = current_setpoint
        tolerance = max(
            SETPOINT_READBACK_TOLERANCE,
            core.runtime.effective_step or core.runtime.step or 0.1,
        )
        result.setpoint_in_sync = (
            current_setpoint is not None
            and result.recommended_setpoint is not None
            and abs(current_setpoint - result.recommended_setpoint) <= tolerance
        )
        result.predicted_temperature = (
            float(plan.temperature[0]) if len(plan.temperature) else None
        )
        result.has_authority = has_authority

        step_min = int(self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES))
        forecast: list[dict] = []
        for k in range(len(plan.temperature)):
            point = {
                "datetime": (now + timedelta(minutes=step_min * (k + 1))).isoformat(),
                "predicted": round(float(plan.temperature[k]), 2),
            }
            if k < len(plan.free_float):
                point["free_float"] = round(float(plan.free_float[k]), 2)
            if k < len(t_out_fc):
                point["outdoor"] = round(float(t_out_fc[k]), 2)
            forecast.append(point)
        result.forecast = forecast
        result.horizon_hours = self._global(CONF_HORIZON_HOURS, DEFAULT_HORIZON_HOURS)
        result.step_minutes = step_min

        if zi.measured:
            # u is a duty here, not a temperature offset: the "baseline minus
            # planned" comparison would mix units, so only the plan is shown.
            result.planned_heat_demand = round(float(plan.u0), 2)
        else:
            baseline_u = max(0.0, comfort_target - indoor)
            result.baseline_heat_demand = round(baseline_u, 2)
            result.planned_heat_demand = round(float(plan.u0), 2)
            result.estimated_savings = round(max(0.0, baseline_u - plan.u0), 2)

        # 2) Guardrails.
        # Just closed: the thermostat may not have reported its old setpoint yet.
        window_settling = (
            bool(window_sensors)
            and not window_open
            and core.windows.last_open is not None
            and now - core.windows.last_open < SETPOINT_SETTLE
        )
        if window_open or window_settling:
            # A thermostat switched to its window-open mode reports a frost
            # setpoint, and its old one again afterwards: that is not the user.
            # A setpoint that is still different once the windows are closed
            # is found then.
            manual = climate_io.override_active(core.runtime)
        else:
            manual = climate_io.detect_manual_override(
                self.hass, climate_entity, core.runtime
            )
        result.manual_override = manual
        if core.runtime.override_until is not None:
            remaining = (core.runtime.override_until - dt_util.now()).total_seconds() / 60.0
            result.override_remaining_min = max(0.0, round(remaining, 1))
        zone_mode = cfg.get(CONF_ZONE_MODE)
        fit_ok = model.rmse is not None and model.rmse <= FIT_RMSE_AUTONOMY_THRESHOLD
        if zi.measured:
            # Measured heat input: advisory unless the user explicitly chose an
            # autonomous mode, and only with a plausible heating gain.
            kh_prior = DUTY_KH_PRIOR_K_PER_H * step_min / 60.0
            fit_ok = fit_ok and model.kh >= DUTY_KH_MIN_FRACTION * kh_prior
            if zone_mode != ZONE_MODE_AUTO or not bool(
                cfg.get(CONF_ALLOW_AUTONOMOUS_WRITES, False)
            ):
                zone_mode = ZONE_MODE_ADVISORY
        advisory = (
            not enabled
            or zone_mode == ZONE_MODE_ADVISORY
            or manual
            or not fit_ok
            or not self._master_enabled()
        )
        result.advisory = advisory

        if not advisory and not window_open:
            result.applied = await climate_io.async_write_setpoint(
                self.hass, climate_entity, core.runtime, result.recommended_setpoint
            )
            if not disturbance:
                core.hold_setpoint = result.recommended_setpoint
        if result.applied:
            core.closed_setpoint = result.recommended_setpoint
        elif not window_open and not window_settling and current_setpoint is not None:
            core.closed_setpoint = current_setpoint
        return result

    # --------------------------------------------------------------- helpers
    def _master_enabled(self) -> bool:
        return bool(self.hass.data.get(DOMAIN, {}).get("master_enabled", True))

    async def _persist(self) -> None:
        for zone_id, core in self._zones.items():
            if core.model is not None:
                kwargs = dict(hourly_bias=np.clip(core.hourly_bias, -0.5, 0.5))
                kwargs['tw'] = core.tw
                model = replace(core.model, **kwargs)
                self.store.set_model(zone_id, model)
            self.store.set_buffer(zone_id, [list(row) for row in core.buffer])
            self.store.set_signature(
                zone_id, self.zone_inputs(core.config).signature
            )
        await self.store.async_save()

    async def async_train_zone_from_history(self, zone_id: str) -> None:
        return None

    def reset_zone(self, zone_id: str) -> None:
        core = self._zones.get(zone_id)
        if core is not None:
            core.residual_tracker = ResidualTracker(init_scale=0.1)
            core.last_obs = None
            core.last_buffer_obs = None
            core.disturbance_until = None
            core.freeze_tw_at = None
            core.hold_setpoint = None
            core.model = None
            core.buffer = []
            core.coasting = False
            core.hourly_bias = np.zeros(24)
            core.tw = 0.0
            core.flow_curve = None
            self.store.clear_zone(zone_id)
            self.store.set_signature(
                zone_id, self.zone_inputs(core.config).signature
            )
