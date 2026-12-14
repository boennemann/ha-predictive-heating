"""Pure helpers for the optional "rich inputs" (solar forecast, measured heat
input, flow temperature).

Everything here is free of Home Assistant I/O so it can be unit tested: callers
pass state objects (anything with ``.state`` / ``.attributes``) and datetimes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math

import numpy as np

from homeassistant.util import dt as dt_util

from .const import DEFAULT_SOLAR_SCALE_W, FLOW_U_MAX_FLOOR

# Attribute names that commonly carry a timestamped forecast list.
SERIES_ATTRIBUTES = ("forecast", "detailedForecast")
# Keys that identify the time of one point, in order of preference.
TIME_KEYS = ("datetime", "period_start", "start", "time")
# Attributes a climate entity (e.g. Versatile Thermostat) may expose its duty in.
CLIMATE_DUTY_ATTRIBUTES = ("power_percent", "on_percent")
# Divisor that turns each known duty attribute into 0..1.
DUTY_ATTRIBUTE_DIVISOR = {"power_percent": 100.0, "on_percent": 1.0}

SOL_MIN = 0.0
SOL_MAX = 2.0

U_SOURCE_PROXY = "proxy"
U_SOURCE_MEASURED = "measured"
U_SOURCE_MEASURED_FLOW = "measured+flow"

SOLAR_SOURCE_WEATHER = "weather"
SOLAR_SOURCE_IRRADIANCE = "irradiance"
SOLAR_SOURCE_ENTITIES = "entities"


def _to_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_datetime(value) -> datetime | None:
    if isinstance(value, datetime):
        return dt_util.as_local(value)
    if isinstance(value, str):
        parsed = dt_util.parse_datetime(value)
        return None if parsed is None else dt_util.as_local(parsed)
    return None


# ----------------------------------------------------------- forecast series
def parse_forecast_series(
    attributes, value_key: str | None = None
) -> tuple[list[datetime], list[float]]:
    """Extract ``(times, values)`` from a generic forecast attribute.

    The list is read from the first attribute in :data:`SERIES_ATTRIBUTES`
    that yields points. Per item the time key is the first present of
    :data:`TIME_KEYS`; the value key is ``value_key`` or, when not given, the
    first numeric key that is not a time key (``watts`` for PVnode,
    ``pv_estimate`` for Solcast). Items that cannot be parsed are skipped.
    Past points are kept: they are valid interpolation anchors.
    """
    for attr in SERIES_ATTRIBUTES:
        series = attributes.get(attr) if attributes is not None else None
        if not isinstance(series, (list, tuple)):
            continue
        times: list[datetime] = []
        values: list[float] = []
        for item in series:
            if not isinstance(item, dict):
                continue
            when = None
            for tkey in TIME_KEYS:
                if tkey in item:
                    when = _to_datetime(item[tkey])
                    break
            if when is None:
                continue
            if value_key is not None:
                value = _to_float(item.get(value_key))
            else:
                value = None
                for key, raw in item.items():
                    if key in TIME_KEYS:
                        continue
                    value = _to_float(raw)
                    if value is not None:
                        break
            if value is None:
                continue
            times.append(when)
            values.append(value)
        if times:
            return times, values
    return [], []


def interp_hold_zero(
    times: Sequence[datetime], values: Sequence[float], grid: Sequence[datetime]
) -> np.ndarray:
    """Linear interpolation onto ``grid``; 0 outside the covered time span.

    Solar power is 0 at night, so holding 0 before/after the series is the
    right extrapolation (unlike prices/temperatures, which hold the edge value).
    """
    if not times or not grid:
        return np.zeros(len(grid), dtype=float)
    base = grid[0]
    xs = np.array([(t - base).total_seconds() for t in times], dtype=float)
    ys = np.array(values, dtype=float)
    order = np.argsort(xs)
    gx = np.array([(t - base).total_seconds() for t in grid], dtype=float)
    return np.interp(gx, xs[order], ys[order], left=0.0, right=0.0).astype(float)


def solar_forecast_ex(
    states: Iterable,
    grid: Sequence[datetime],
    scale: float,
    value_key: str | None = None,
) -> tuple[np.ndarray | None, bool]:
    """Sum of every entity's forecast series on ``grid``, divided by ``scale``.

    Returns ``(series, clipped)``. ``series`` is ``None`` when no entity
    provides any parsable series (the caller then falls back to the weather
    proxy). If at least one does, entities or time ranges without data
    contribute 0 -- the series ends at night. ``clipped`` is True when the
    unclipped value exceeded :data:`SOL_MAX` anywhere on the grid, which means
    ``scale`` is too small for the installation.
    """
    total = np.zeros(len(grid), dtype=float)
    found = False
    for state in states:
        if state is None:
            continue
        times, values = parse_forecast_series(state.attributes, value_key)
        if not times:
            continue
        found = True
        total += interp_hold_zero(times, values, grid)
    if not found:
        return None, False
    raw = total / _safe_scale(scale)
    return np.clip(raw, SOL_MIN, SOL_MAX), bool(len(raw) and raw.max() > SOL_MAX)


def solar_forecast(
    states: Iterable,
    grid: Sequence[datetime],
    scale: float,
    value_key: str | None = None,
) -> np.ndarray | None:
    """:func:`solar_forecast_ex` without the clipping flag."""
    return solar_forecast_ex(states, grid, scale, value_key)[0]


def _safe_scale(scale) -> float:
    value = _to_float(scale)
    return value if value and value > 0 else DEFAULT_SOLAR_SCALE_W


def _series_value_at(state, when: datetime, value_key: str | None) -> float | None:
    """One entity's own forecast series evaluated at ``when``.

    ``None`` when the entity has no series or ``when`` lies outside it.
    """
    times, values = parse_forecast_series(state.attributes, value_key)
    if not times or when < min(times) or when > max(times):
        return None
    return float(interp_hold_zero(times, values, [when])[0])


def state_tracks_series(
    state, now: datetime | None = None, value_key: str | None = None
) -> bool:
    """True when the entity's state is its own series value at ``now``.

    PVnode / forecast.solar style sensors publish the current forecast power as
    their state, so their recorded state history is a valid solar history even
    though the series attribute itself is not recorded. Solcast publishes a
    daily energy total as state, which does not match the series and must not
    be used. Relative tolerance 15 % (no absolute floor, so kW-scale sensors
    are judged correctly; at night both are ~0).
    """
    now = now or dt_util.now()
    current = _to_float(state.state)
    if current is None:
        return False
    # PVnode's state is the value of the current or the next 15-min slot, so
    # compare against the series around now, not only at the exact instant.
    for offset in (0, -15, 15):
        series = _series_value_at(state, now + timedelta(minutes=offset), value_key)
        if series is not None and abs(current - series) <= 0.15 * abs(series) + 1e-6:
            return True
    return False


def solar_value_at(state, when: datetime, value_key: str | None = None) -> float | None:
    """One entity's raw solar value at ``when``: its series, else its state."""
    value = _series_value_at(state, when, value_key)
    return _to_float(state.state) if value is None else value


def solar_now_ex(
    states: Iterable,
    scale: float,
    now: datetime | None = None,
    value_key: str | None = None,
) -> tuple[float | None, bool]:
    """Current solar input ``(value, clipped)``; value is None unless every entity reads.

    Each entity contributes its own forecast series interpolated at ``now`` --
    the same source and time base as the forecast, so learning and prediction
    agree. Only an entity without a usable series falls back to its numeric
    state. If any configured entity can be read neither way the whole reading is
    ``None``: a partial sum would drop part of the roof out of the learning
    sample (the caller skips the sample).
    """
    now = now or dt_util.now()
    total = 0.0
    count = 0
    for state in states:
        count += 1
        if state is None:
            return None, False
        value = _series_value_at(state, now, value_key)
        if value is None:
            value = _to_float(state.state)
        if value is None:
            return None, False
        total += value
    if not count:
        return None, False
    raw = total / _safe_scale(scale)
    return float(np.clip(raw, SOL_MIN, SOL_MAX)), bool(raw > SOL_MAX)


def solar_now(
    states: Iterable, scale: float, now: datetime | None = None
) -> float | None:
    """:func:`solar_now_ex` without the clipping flag."""
    return solar_now_ex(states, scale, now)[0]


# ---------------------------------------------------------------- heat input
def normalise_duty(
    value, unit: str | None = None, divisor: float | None = None
) -> float | None:
    """Normalise a heating duty to 0..1.

    With a known ``divisor`` (100 for a 0..100 scale, 1 for a 0..1 scale) the
    value is divided by it, no guessing. Otherwise a ``%`` unit always means
    percent; without a unit, values above 1.0 are taken as percent (0..100)
    and values up to 1.0 as a ratio (ambiguous only for unit-less percent
    values in (0, 1], e.g. 0.5 %).
    """
    out = _to_float(value)
    if out is None:
        return None
    if divisor is not None:
        out /= divisor
    elif unit == "%" or out > 1.0:
        out /= 100.0
    return float(min(1.0, max(0.0, out)))


def read_duty(state, attribute: str | None = None) -> float | None:
    """Read the normalised duty from a sensor state or an entity attribute.

    Versatile Thermostat's attributes have a fixed scale each: ``power_percent``
    is 0..100 and ``on_percent`` is 0..1, so a value of 0.5 means 0.5 % resp.
    50 %. Other attributes fall back to the unit-less heuristic of
    :func:`normalise_duty`. A climate entity without an explicit attribute
    prefers ``power_percent`` (the applied value per the VT docs), then ``on_percent``.
    """
    if state is None:
        return None
    if attribute:
        return normalise_duty(
            state.attributes.get(attribute),
            divisor=DUTY_ATTRIBUTE_DIVISOR.get(attribute),
        )
    if state.entity_id.startswith("climate."):
        for attr in CLIMATE_DUTY_ATTRIBUTES:
            duty = normalise_duty(
                state.attributes.get(attr), divisor=DUTY_ATTRIBUTE_DIVISOR[attr]
            )
            if duty is not None:
                return duty
        return None
    return normalise_duty(state.state, state.attributes.get("unit_of_measurement"))


def heating_active(climate_state) -> bool | None:
    """Whether a climate entity is in heating operation (None = unknown).

    A thermostat in ``cool``/``off``/``dry``/``fan_only`` mode (e.g. Versatile
    Thermostat with ``ac_mode``) may still report a duty, but it is not heat
    input. ``auto``/``heat_cool`` count as heating unless ``hvac_action``
    reports otherwise.
    """
    if climate_state is None:
        return None
    mode = str(climate_state.state)
    if mode in ("unavailable", "unknown", "None", ""):
        return None
    action = climate_state.attributes.get("hvac_action")
    if action in ("cooling", "drying", "fan"):
        return False
    return mode in ("heat", "auto", "heat_cool")


def read_heat_duty(state, attribute: str | None, climate_state=None) -> float | None:
    """Duty (0..1) counted as heat input; 0 while the zone is not heating.

    The operating mode comes from the heat-input entity itself when it is a
    climate entity, else from the zone's climate entity (``climate_state``).
    """
    duty = read_duty(state, attribute)
    if duty is None:
        return None
    mode_state = state if state.entity_id.startswith("climate.") else climate_state
    if mode_state is None:
        return duty
    active = heating_active(mode_state)
    if active is None:
        return None
    return duty if active else 0.0


def effective_u(duty: float, flow: float | None, indoor: float, ref_delta: float) -> float:
    """Heat input scaled by the available flow-temperature lift (item C)."""
    if flow is None:
        return float(duty)
    return float(duty) * max(0.0, float(flow) - float(indoor)) / max(ref_delta, 1e-6)


# ------------------------------------------------------------ flow temperature
def fit_heating_curve(
    buffer: Sequence[Sequence],
    ref_delta: float,
    min_points: int = 24,
    min_duty: float = 0.2,
    min_t_out_range: float = 1.0,
) -> tuple[float, float, int] | None:
    """Least-squares heating curve ``T_flow = a + b * T_out``.

    Uses buffered rows (``[indoor, t_out, sol, u_eff, next, hour, vent, flow]``)
    where the recovered duty exceeds ``min_duty``; rows without a flow value
    (length 7, or ``None``) are ignored. Returns ``(a, b, n)`` or ``None`` when
    there are fewer than ``min_points`` points, the outdoor range is too small
    to fit a slope, or the slope is not negative.
    """
    xs: list[float] = []
    ys: list[float] = []
    for row in buffer:
        if len(row) < 8 or row[7] is None:
            continue
        indoor, t_out, u_eff, flow = row[0], row[1], row[3], row[7]
        lift = float(flow) - float(indoor)
        if lift < 1.0:
            continue
        duty = float(u_eff) * ref_delta / lift
        if duty <= min_duty:
            continue
        xs.append(float(t_out))
        ys.append(float(flow))
    if len(xs) < min_points:
        return None
    if float(np.ptp(xs)) < min_t_out_range:
        return None
    b, a = np.polyfit(xs, ys, 1)
    if not (math.isfinite(a) and math.isfinite(b)) or b >= 0.0:
        return None
    return float(a), float(b), len(xs)


def predict_flow(
    curve: tuple[float, float, int] | None,
    current_flow: float,
    t_out: np.ndarray,
) -> np.ndarray:
    """Forecast flow temperature: the fitted curve, else the current value."""
    t_out = np.asarray(t_out, dtype=float)
    if curve is None:
        return np.full(len(t_out), float(current_flow), dtype=float)
    a, b, _ = curve
    return np.clip(a + b * t_out, 0.0, 100.0)


def flow_u_max(
    flow_pred: np.ndarray,
    comfort_ref: float,
    ref_delta: float,
    floor: float = FLOW_U_MAX_FLOOR,
) -> np.ndarray:
    """Per-step upper bound of the effective input: lift above ``comfort_ref``.

    ``comfort_ref`` should be the highest room temperature the plan may ask for
    (``comfort_max``): a bound measured against the target would forbid the
    heat needed to reach it. ``floor`` keeps the bound away from zero so the
    solver never faces an all-zero (infeasible) input range just because the
    forecast flow temperature sits slightly low.
    """
    lift = np.maximum(0.0, np.asarray(flow_pred, dtype=float) - comfort_ref)
    return np.maximum(floor, lift / max(ref_delta, 1e-6))


# ------------------------------------------------------------------ setpoint
def lookahead_setpoint(
    plan_temperature: Sequence[float],
    step_minutes: float,
    lookahead_minutes: float,
    comfort_min: float,
    comfort_max: float,
    coasting: bool,
    fallback: float,
    *,
    heating: bool = True,
    comfort_target: float | None = None,
    quantum: float | None = None,
    saturated: bool = False,
) -> float:
    """Setpoint for a zone whose own PI loop tracks a reference.

    The reference is the *maximum* planned temperature over the next
    ``lookahead_minutes`` (the first ``round(lookahead/step)`` plan points).
    Taking the maximum instead of a single point keeps a price-driven pre-heat
    and slow floor heating from being flattened to a value right next to the
    current room temperature, where a PI controller stalls.

    ``heating`` says whether the plan heats now: then the value is rounded UP
    to ``quantum`` (the thermostat step) so the reference is never *below*
    what the plan needs; when idle it is rounded DOWN so an idle zone is not
    pushed to heat by rounding. If the plan reaches ``comfort_target``
    anywhere within the horizon, ``comfort_target`` is the floor while
    heating (the loop must be driven all the way, not just to the next
    quantised plan point). ``saturated`` (the plan runs at its input limit
    right now) floors the setpoint at ``comfort_target`` as well: a plan that
    cannot get there within its horizon must not park the room below target.
    The value is quantised first and then limited to the comfort band with a
    grid-aware clamp (never leaves the band, stays on the thermostat grid);
    coasting returns ``comfort_min``. ``fallback`` is used for an empty plan.
    """
    if coasting:
        return grid_clamp(comfort_min, comfort_min, comfort_max, quantum)
    n = len(plan_temperature)
    if n == 0:
        return grid_clamp(fallback, comfort_min, comfort_max, quantum)
    window = max(1, min(n, int(round(lookahead_minutes / step_minutes))))
    points = [float(v) for v in plan_temperature[:window]]
    value = max(points)
    if window > 1 and points.index(value) == 0 and points[-1] < value:
        # The plan falls from the current room temperature (e.g. above the
        # target): its first point only echoes the room state. Following it
        # would ratchet the setpoint at the room temperature, so use the end
        # of the window instead.
        value = points[-1]
    if heating:
        if comfort_target is not None:
            floor_n = max(window, int(round(FLOOR_MIN_HORIZON_MIN / step_minutes)))
            if saturated or max(plan_temperature[:floor_n]) >= comfort_target - 0.25:
                value = max(value, comfort_target)
        value = _round_to(value, quantum, up=True)
    else:
        value = _round_to(value, quantum, up=False)
    return grid_clamp(value, comfort_min, comfort_max, quantum)


def grid_clamp(
    value: float, lo: float, hi: float, quantum: float | None
) -> float:
    """Clamp ``value`` to [lo, hi] on the thermostat grid.

    With a ``quantum`` the limits move inwards to the nearest grid values (the
    largest grid value <= hi, the smallest >= lo), so a band like 19.2..22.8
    yields 19.5..22.5 and the written value stays quantised and in the band.
    A band narrower than one grid step falls back to the plain clamp.
    """
    if quantum and quantum > 0:
        hi_g = round(math.floor(hi / quantum + 1e-6) * quantum, 6)
        lo_g = round(math.ceil(lo / quantum - 1e-6) * quantum, 6)
        if lo_g <= hi_g:
            lo, hi = lo_g, hi_g
    return max(lo, min(hi, value))


ROUND_TOLERANCE_K = 0.1
HEATING_ON_FRACTION = 0.15
HEATING_OFF_FRACTION = 0.05
FLOOR_MIN_HORIZON_MIN = 180.0  # comfort-target floor looks at least this far ahead
SATURATED_FRACTION = 0.9  # u0 >= this share of u_max counts as saturated heating


def _round_to(value: float, quantum: float | None, up: bool) -> float:
    """Round to the thermostat grid; up/down with a small tolerance.

    Planned temperatures within ``ROUND_TOLERANCE_K`` above (up) or below
    (down) a grid point count as on it, so a plan that simply holds 21.05 does
    not write 21.5 and settle half a step above the target.
    """
    if not quantum or quantum <= 0:
        return value
    tol = min(ROUND_TOLERANCE_K, quantum / 2) / quantum + 1e-6
    ratio = value / quantum
    ratio = math.ceil(ratio - tol) if up else math.floor(ratio + tol)
    return round(ratio * quantum, 6)


def is_heating_plan(
    u0: float,
    u_max0: float,
    previous: bool | None = None,
    on: float = HEATING_ON_FRACTION,
    off: float = HEATING_OFF_FRACTION,
) -> bool:
    """Whether the first planned input counts as heating (with hysteresis).

    Switches on above ``on`` of the limit and off below ``off``; in between the
    ``previous`` state is kept (no previous state: on-threshold decides), so a
    plan hovering near the threshold does not flip the setpoint rounding.
    """
    if u_max0 <= 0:
        return False
    ratio = u0 / u_max0
    if previous:
        return ratio >= off
    return ratio > on


@dataclass
class SetpointHysteresis:
    """Hold a written setpoint against single-cycle jitter of the plan.

    A new candidate replaces the held value only if it differs by at least one
    ``step`` for two consecutive cycles (same candidate both times), or the
    heating/idle state of the plan flipped (then at once). The output is always
    clamped to the comfort band, and the state is dropped when the band changes.
    """

    value: float | None = None
    heating: bool | None = None
    pending: float | None = None
    band: tuple[float, float] | None = None
    target: float | None = None

    def update(
        self,
        candidate: float,
        heating: bool,
        step: float,
        comfort_min: float | None = None,
        comfort_max: float | None = None,
        comfort_target: float | None = None,
    ) -> float:
        step = step if step and step > 0 else 0.1
        eps = 1e-6
        band = (
            None if comfort_min is None or comfort_max is None
            else (float(comfort_min), float(comfort_max))
        )
        if band != self.band or comfort_target != self.target:
            self.value, self.heating, self.pending = None, None, None
            self.band = band
            self.target = comfort_target
        out = self._update(candidate, heating, step, eps)
        if band is not None:
            out = grid_clamp(out, band[0], band[1], step)
        return out

    def _update(self, candidate: float, heating: bool, step: float, eps: float) -> float:
        if self.value is None or self.heating is None or heating != self.heating:
            self.value, self.heating, self.pending = candidate, heating, None
            return candidate
        if abs(candidate - self.value) < step - eps:
            self.pending = None
            return self.value
        if self.pending is not None and abs(candidate - self.pending) < step / 2:
            self.value, self.pending = candidate, None
            return candidate
        self.pending = candidate
        return self.value


# ----------------------------------------------------------------- signature
def input_signature(
    u_source: str,
    solar_source: str,
    flow_on: bool,
    solar_scale: float | None = None,
    flow_ref_delta: float | None = None,
) -> str:
    """String identifying the semantics of the learned model's inputs."""
    scale = "-" if solar_scale is None else f"{float(solar_scale):g}"
    ref = "-" if (not flow_on or flow_ref_delta is None) else f"{float(flow_ref_delta):g}"
    return f"u={u_source};sol={solar_source};flow={int(flow_on)};scale={scale};ref={ref}"


def is_legacy_signature(signature: str) -> bool:
    """True when no rich input is in use (behaviour as before this feature)."""
    return signature.startswith("u=proxy;") and (
        f";sol={SOLAR_SOURCE_WEATHER};" in signature
        or f";sol={SOLAR_SOURCE_IRRADIANCE};" in signature
    ) and ";flow=0;" in signature


def signature_matches(stored: str | None, current: str) -> bool:
    """Whether stored learning data is compatible with ``current`` inputs.

    Data stored before signatures existed is compatible only with a legacy
    (no rich input) configuration. Two legacy signatures always match: the
    weather proxy and a plain irradiance sensor are the same class of input
    (a 0..1 solar proxy the model rescales through ``ks``), so toggling an
    irradiance sensor on a zone without rich inputs keeps its model.
    """
    if stored is None:
        return is_legacy_signature(current)
    if stored == current:
        return True
    return is_legacy_signature(stored) and is_legacy_signature(current)


# ------------------------------------------------------------ zone configuration
@dataclass(frozen=True)
class ZoneInputs:
    """Rich-input configuration of one zone (all optional)."""

    solar_entities: tuple[str, ...] = ()
    solar_scale: float = DEFAULT_SOLAR_SCALE_W
    irradiance_sensor: str | None = None
    heat_entity: str | None = None
    heat_attribute: str | None = None
    lookahead_minutes: float = 60.0
    flow_sensor: str | None = None
    flow_ref_delta: float = 10.0

    @property
    def measured(self) -> bool:
        return bool(self.heat_entity)

    @property
    def flow_on(self) -> bool:
        # Flow scaling only applies to zones with a measured heat input.
        return self.measured and bool(self.flow_sensor)

    @property
    def u_source(self) -> str:
        if not self.measured:
            return U_SOURCE_PROXY
        return U_SOURCE_MEASURED_FLOW if self.flow_on else U_SOURCE_MEASURED

    @property
    def solar_source(self) -> str:
        if self.solar_entities:
            return SOLAR_SOURCE_ENTITIES
        if self.irradiance_sensor:
            return SOLAR_SOURCE_IRRADIANCE
        return SOLAR_SOURCE_WEATHER

    @property
    def signature(self) -> str:
        if self.solar_entities:
            solar = f"{SOLAR_SOURCE_ENTITIES}:" + ",".join(sorted(self.solar_entities))
        else:
            solar = self.solar_source
        return input_signature(
            self.u_source,
            solar,
            self.flow_on,
            self.solar_scale if self.solar_entities else None,
            self.flow_ref_delta,
        )


# ------------------------------------------------------------ window contacts
WINDOW_OPEN_STATE = "on"
WINDOW_CLOSED_STATE = "off"


def window_sensor_ids(value) -> tuple[str, ...]:
    """Configured window/door contact entity ids of a zone, as a tuple."""
    if not value:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(e for e in value if e)


@dataclass
class WindowTracker:
    """Open/closed memory of a zone's window contacts.

    A contact that is ``unavailable``/``unknown`` (or missing) keeps its last
    known value, so a bridge that drops out does not look like a closed window.
    A contact that has never reported is *unknown*: learning is frozen (the
    window may be open), control is not.
    """

    known: dict[str, bool] = field(default_factory=dict)
    returned_at: dict[str, datetime] = field(default_factory=dict)
    open_before: dict[str, bool] = field(default_factory=dict)
    last_open: datetime | None = None
    checked_at: datetime | None = None

    def observe(self, entity_id: str, old, new, when: datetime) -> None:
        """Note a state change of a contact (called for every change).

        Kept are the value a contact had when it dropped out and the moment
        it came back: a cycle sees the current state alone and can tell
        neither that it follows a dropout nor what was true before it.
        """
        valid = (WINDOW_OPEN_STATE, WINDOW_CLOSED_STATE)
        if old in valid and new not in valid:
            self.open_before[entity_id] = old == WINDOW_OPEN_STATE
        if new in valid and old not in valid:
            self.returned_at[entity_id] = when

    def update(
        self, states: dict, now: datetime, recovery, settle=timedelta(0)
    ) -> tuple[bool, bool]:
        """Return ``(open, freeze)`` for this cycle.

        ``open``: a contact is, or was last known to be, open. A contact that
        was open and reads "closed" less than ``settle`` after coming back
        from a dropout (see :meth:`observe`) stays open: it may not have
        reported its real state yet. ``freeze``: no learning -- open, a contact
        is unknown, or the last one closed less than ``recovery`` ago. A
        contact found closed that changed state since the previous cycle counts
        as open until that change: this catches a short airing between two
        cycles (and a contact coming back from ``unavailable``, where what
        happened in between is not known).
        """
        is_open = False
        unknown = False
        for entity_id, state in states.items():
            value = getattr(state, "state", None)
            if value == WINDOW_OPEN_STATE:
                self.known[entity_id] = True
            elif value == WINDOW_CLOSED_STATE and self._settling(
                entity_id, now, settle
            ):
                # Open before the dropout: not believed yet.
                self.known[entity_id] = True
            elif value == WINDOW_CLOSED_STATE:
                changed = getattr(state, "last_changed", None)
                if changed is not None and changed > now:
                    changed = now
                changed_since = (
                    changed is not None
                    and self.checked_at is not None
                    and changed > self.checked_at
                )
                if self.known.get(entity_id) is True or changed_since:
                    stamp = changed if changed is not None else now
                    if self.last_open is None or stamp > self.last_open:
                        self.last_open = stamp
                self.known[entity_id] = False
            last = self.known.get(entity_id)
            if last is None:
                unknown = True
            elif last:
                is_open = True
        for gone in set(self.known) - set(states):
            del self.known[gone]
        for gone in set(self.returned_at) - set(states):
            del self.returned_at[gone]
        for gone in set(self.open_before) - set(states):
            del self.open_before[gone]
        if is_open:
            self.last_open = now
        self.checked_at = now
        recovering = self.last_open is not None and now - self.last_open < recovery
        return is_open, is_open or unknown or recovering

    def _settling(self, entity_id: str, now: datetime, settle) -> bool:
        returned = self.returned_at.get(entity_id)
        was_open = (
            self.known.get(entity_id) is True
            or self.open_before.get(entity_id) is True
        )
        return (
            was_open
            and returned is not None
            and timedelta(0) <= now - returned < settle
        )


def relax_tw(tw: float, indoor: float, k_wa: float, steps: float) -> float:
    """Slow-node temperature after ``steps`` model steps next to ``indoor``.

    Closed form of ``T_w += k_wa * (T_a - T_w)`` for a constant room
    temperature; ``steps`` may be fractional.
    """
    if steps <= 0:
        return tw
    k = min(1.0, max(0.0, float(k_wa)))
    alpha = 1.0 - (1.0 - k) ** float(steps)
    return float(tw) + alpha * (float(indoor) - float(tw))


def window_freeze_blocks(
    histories: list, start: datetime, end: datetime, recovery
) -> list[tuple[datetime, datetime]]:
    """Time spans of recorder history that must not be learned from.

    ``histories`` holds one list of states per contact. A span is frozen
    while a contact is open plus ``recovery`` afterwards, and from ``start``
    until its first open/closed reading (unknown). ``unavailable`` keeps the
    previous value, as in the live path.
    """
    blocks: list[tuple[datetime, datetime]] = []
    for states in histories:
        seen = False
        opened_at = None
        for state in sorted(states, key=lambda s: s.last_changed):
            value = state.state
            if value not in (WINDOW_OPEN_STATE, WINDOW_CLOSED_STATE):
                continue
            stamp = max(state.last_changed, start)
            if not seen:
                seen = True
                if stamp > start:
                    blocks.append((start, stamp))
            if value == WINDOW_OPEN_STATE:
                if opened_at is None:
                    opened_at = stamp
            elif opened_at is not None:
                blocks.append((opened_at, stamp + recovery))
                opened_at = None
        if not seen:
            blocks.append((start, end))
        elif opened_at is not None:
            blocks.append((opened_at, end + recovery))
    return blocks


def in_blocks(blocks: list, start: datetime, end: datetime) -> bool:
    """Whether ``[start, end]`` overlaps one of ``blocks``."""
    return any(b_start < end and b_end > start for b_start, b_end in blocks)
