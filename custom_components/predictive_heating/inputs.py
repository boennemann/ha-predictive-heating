"""Pure helpers for the optional "rich inputs" (solar forecast, measured heat
input, flow temperature).

Everything here is free of Home Assistant I/O so it can be unit tested: callers
pass state objects (anything with ``.state`` / ``.attributes``) and datetimes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np

from homeassistant.util import dt as dt_util

# Attribute names that commonly carry a timestamped forecast list.
SERIES_ATTRIBUTES = ("forecast", "detailedForecast")
# Keys that identify the time of one point, in order of preference.
TIME_KEYS = ("datetime", "period_start", "start", "time")
# Attributes a climate entity (e.g. Versatile Thermostat) may expose its duty in.
CLIMATE_DUTY_ATTRIBUTES = ("power_percent", "on_percent")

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


def solar_forecast(
    states: Iterable,
    grid: Sequence[datetime],
    scale: float,
    value_key: str | None = None,
) -> np.ndarray | None:
    """Sum of every entity's forecast series on ``grid``, divided by ``scale``.

    Returns ``None`` when no entity provides any parsable series (the caller
    then falls back to the weather proxy). If at least one does, entities or
    time ranges without data contribute 0 -- the series ends at night.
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
        return None
    return np.clip(total / _safe_scale(scale), SOL_MIN, SOL_MAX)


def _safe_scale(scale) -> float:
    value = _to_float(scale)
    return value if value and value > 0 else 1000.0


def solar_now(states: Iterable, scale: float) -> float | None:
    """Sum of the entities' current numeric states / ``scale`` (None if none)."""
    total = 0.0
    found = False
    for state in states:
        if state is None:
            continue
        value = _to_float(state.state)
        if value is None:
            continue
        total += value
        found = True
    if not found:
        return None
    return float(np.clip(total / _safe_scale(scale), SOL_MIN, SOL_MAX))


# ---------------------------------------------------------------- heat input
def normalise_duty(value, unit: str | None = None) -> float | None:
    """Normalise a heating duty to 0..1.

    A ``%`` unit always means percent. Without a unit, values above 1.0 are
    taken as percent (0..100) and values up to 1.0 as a ratio. Ambiguity only
    remains for unit-less percent values in (0, 1], e.g. 0.5 %.
    """
    out = _to_float(value)
    if out is None:
        return None
    if unit == "%" or out > 1.0:
        out /= 100.0
    return float(min(1.0, max(0.0, out)))


def read_duty(state, attribute: str | None = None) -> float | None:
    """Read the normalised duty from a sensor state or an entity attribute."""
    if state is None:
        return None
    if attribute:
        return normalise_duty(state.attributes.get(attribute))
    if state.entity_id.startswith("climate."):
        for attr in CLIMATE_DUTY_ATTRIBUTES:
            duty = normalise_duty(state.attributes.get(attr))
            if duty is not None:
                return duty
        return None
    return normalise_duty(state.state, state.attributes.get("unit_of_measurement"))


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
    flow_pred: np.ndarray, comfort_target: float, ref_delta: float
) -> np.ndarray:
    """Per-step upper bound of the effective input: lift above the target."""
    lift = np.maximum(0.0, np.asarray(flow_pred, dtype=float) - comfort_target)
    return lift / max(ref_delta, 1e-6)


# ------------------------------------------------------------------ setpoint
def lookahead_setpoint(
    plan_temperature: Sequence[float],
    step_minutes: float,
    lookahead_minutes: float,
    comfort_min: float,
    comfort_max: float,
    coasting: bool,
    fallback: float,
) -> float:
    """Setpoint for a zone whose own PI loop tracks a reference.

    Writes the MPC's planned temperature ``lookahead_minutes`` ahead
    (index ``round(lookahead/step) - 1`` of the trajectory, clamped to the
    horizon), limited to the comfort band. Coasting returns ``comfort_min``.
    ``fallback`` is used when the plan is empty.
    """
    if coasting:
        return comfort_min
    n = len(plan_temperature)
    if n == 0:
        return max(comfort_min, min(comfort_max, fallback))
    k = int(round(lookahead_minutes / step_minutes)) - 1
    k = max(0, min(n - 1, k))
    return max(comfort_min, min(comfort_max, float(plan_temperature[k])))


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
    (no rich input) configuration.
    """
    if stored is None:
        return is_legacy_signature(current)
    return stored == current


# ------------------------------------------------------------ zone configuration
@dataclass(frozen=True)
class ZoneInputs:
    """Rich-input configuration of one zone (all optional)."""

    solar_entities: tuple[str, ...] = ()
    solar_scale: float = 1000.0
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
