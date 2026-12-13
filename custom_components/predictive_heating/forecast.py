"""Forecast ingestion: weather (outdoor temp + solar proxy) and energy price.

All inputs are mapped onto the MPC horizon grid (``n`` steps of ``step_minutes``).
Everything stays inside Home Assistant -- the weather entity is location-bound and
already configured by the user, and the optional price entity is whatever the user
already runs (Nord Pool, Energi Data Service, Tibber, ...).
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging

import numpy as np

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .const import ANCHOR_HOURS

_LOGGER = logging.getLogger(__name__)


def solar_proxy(cloud_coverage, uv_index) -> float:
    """Map cloud cover (%) and UV index to a 0..1 solar-gain proxy.

    The RC model's ``b_sol`` learns the true scaling, so this only needs to be
    monotonic in real irradiance. UV index encodes sun angle + season; cloud cover
    attenuates it.
    """
    uv = 0.0 if uv_index is None else max(0.0, float(uv_index))
    cloud = 0.0 if cloud_coverage is None else max(0.0, min(100.0, float(cloud_coverage)))
    clear = min(1.0, uv / 8.0)
    return float(clear * (1.0 - 0.7 * cloud / 100.0))


def clear_sky_index(when: datetime, latitude: float, longitude: float) -> float:
    """Astronomical clear-sky solar proxy (0..1) from the sun's elevation.

    Pure geometry, no external service. Used to *reconstruct* a historical solar
    driver during bootstrap training: recorded cloud/UV history is not available,
    so without this the solar column is constant and ``ks`` cannot be identified
    (it would fall back to a prior and inject phantom daytime heat into the
    forecast). The amplitude is scaled to roughly match :func:`solar_proxy`
    (clear summer midday ~0.8); the RC model's ``ks`` learns the exact scaling.
    """
    import math

    doy = when.timetuple().tm_yday
    utc_hour = when.hour + when.minute / 60.0 + when.second / 3600.0
    solar_time = utc_hour + longitude / 15.0
    decl = math.radians(23.45) * math.sin(math.radians(360.0 * (284 + doy) / 365.0))
    ha = math.radians(15.0 * (solar_time - 12.0))
    latr = math.radians(latitude)
    sin_elev = (
        math.sin(latr) * math.sin(decl)
        + math.cos(latr) * math.cos(decl) * math.cos(ha)
    )
    return max(0.0, sin_elev)


def _grid(now: datetime, n: int, step_minutes: float) -> list[datetime]:
    return [now + timedelta(minutes=step_minutes * k) for k in range(n)]


def anchor_outdoor(
    t_out: np.ndarray, anchor_temp: float | None, step_minutes: float
) -> np.ndarray:
    """Start a forecast at a measured value, decaying back to its own shape.

    The offset is applied at step 0 and fades linearly to zero over
    ``ANCHOR_HOURS``. Without an anchor (or for an empty/short array) the
    forecast is returned unchanged.
    """
    values = np.asarray(t_out, dtype=float)
    if anchor_temp is None or len(values) == 0:
        return values
    try:
        anchor = float(anchor_temp)
    except (TypeError, ValueError):
        return values
    offset = anchor - float(values[0])
    steps = max(1, int(round(ANCHOR_HOURS * 60.0 / step_minutes)))
    decay = np.clip(1.0 - np.arange(len(values)) / steps, 0.0, 1.0)
    return values + offset * decay


def _interp_series(
    times: list[datetime],
    values: list[float],
    grid: list[datetime],
    fill: float,
) -> np.ndarray:
    """Piecewise-linear interpolation of a timestamped series onto ``grid``."""
    if not times or not values:
        return np.full(len(grid), fill, dtype=float)
    base = grid[0]
    xs = np.array([(t - base).total_seconds() for t in times], dtype=float)
    ys = np.array(values, dtype=float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    gx = np.array([(t - base).total_seconds() for t in grid], dtype=float)
    return np.interp(gx, xs, ys, left=ys[0], right=ys[-1]).astype(float)


def _interp_step(
    times: list[datetime],
    values: list[float],
    grid: list[datetime],
    fill: float,
) -> np.ndarray:
    """Piecewise-constant lookup: each grid point gets the previous price.

    A price point is valid from its timestamp until the next one, so the value
    must not be blended towards the next slot. Before the first point the first
    value holds; after the last one the last value holds.
    """
    if not times or not values:
        return np.full(len(grid), fill, dtype=float)
    base = grid[0]
    xs = np.array([(t - base).total_seconds() for t in times], dtype=float)
    ys = np.array(values, dtype=float)
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    gx = np.array([(t - base).total_seconds() for t in grid], dtype=float)
    idx = np.searchsorted(xs, gx, side="right") - 1
    return ys[np.clip(idx, 0, len(ys) - 1)].astype(float)


async def async_get_weather_forecast(
    hass: HomeAssistant,
    weather_entity: str,
    n: int,
    step_minutes: float,
    anchor_temp: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_out, sol)`` arrays of length ``n`` over the horizon.

    ``anchor_temp`` (an optional measured outdoor temperature) shifts the
    forecast so it starts at the measurement and decays back to the forecast
    shape over ``ANCHOR_HOURS``; without it the forecast is used unchanged.
    """
    now = dt_util.now()
    grid = _grid(now, n, step_minutes)
    cur = hass.states.get(weather_entity)
    fallback_temp = 10.0
    if cur is not None:
        try:
            fallback_temp = float(cur.attributes.get("temperature", fallback_temp))
        except (TypeError, ValueError):
            pass

    forecast: list[dict] = []
    try:
        response = await hass.services.async_call(
            "weather",
            "get_forecasts",
            {"entity_id": weather_entity, "type": "hourly"},
            blocking=True,
            return_response=True,
        )
        forecast = (response or {}).get(weather_entity, {}).get("forecast", []) or []
    except Exception as err:  # noqa: BLE001 - degrade gracefully
        _LOGGER.warning("Weather forecast unavailable for %s: %s", weather_entity, err)

    times: list[datetime] = []
    temps: list[float] = []
    sols: list[float] = []
    for point in forecast:
        ts = point.get("datetime")
        if ts is None:
            continue
        parsed = dt_util.parse_datetime(ts) if isinstance(ts, str) else ts
        if parsed is None:
            continue
        times.append(dt_util.as_local(parsed))
        temps.append(float(point.get("temperature", fallback_temp)))
        sols.append(
            solar_proxy(point.get("cloud_coverage"), point.get("uv_index"))
        )

    t_out = anchor_outdoor(
        _interp_series(times, temps, grid, fallback_temp), anchor_temp, step_minutes
    )
    sol = _interp_series(times, sols, grid, 0.0)
    return t_out, sol


def _extract_compact_rates(rates) -> tuple[list[datetime], list[float]]:
    """Parse the compact evcc shape ``{start_utc, deltas_in_minutes, values}``.

    Point ``i`` is at ``start_utc + sum(deltas[:i])`` minutes, i.e. ``deltas[i]``
    is the gap to the next point. ``deltas`` may be one shorter than ``values``
    (gaps only) or equally long (the last gap is then unused).
    """
    if not isinstance(rates, dict):
        return [], []
    start = rates.get("start_utc")
    deltas = rates.get("deltas_in_minutes")
    vals = rates.get("values")
    if start is None or not isinstance(deltas, (list, tuple)) or not isinstance(
        vals, (list, tuple)
    ):
        return [], []
    parsed = dt_util.parse_datetime(start) if isinstance(start, str) else start
    if parsed is None:
        return [], []
    if parsed.tzinfo is None:
        # The field is named start_utc: a value without offset is UTC, not
        # local time (as_local would assume the HA time zone).
        parsed = parsed.replace(tzinfo=dt_util.UTC)
    when = dt_util.as_local(parsed)
    times: list[datetime] = []
    values: list[float] = []
    for i, raw in enumerate(vals):
        try:
            values.append(float(raw))
            times.append(when)
        except (TypeError, ValueError):
            pass
        if i < len(deltas):
            try:
                when = when + timedelta(minutes=float(deltas[i]))
            except (TypeError, ValueError):
                break
    return times, values


def _last_slot_duration(state, times: list[datetime]) -> timedelta:
    """Duration of the last price slot (its value holds that long).

    Compact evcc rates: the last delta. List shapes: the gap between the last
    two points. A lone point is taken as one hour.
    """
    rates = state.attributes.get("rates") if state is not None else None
    if isinstance(rates, dict):
        deltas = rates.get("deltas_in_minutes")
        if isinstance(deltas, (list, tuple)) and deltas:
            try:
                return timedelta(minutes=float(deltas[-1]))
            except (TypeError, ValueError):
                pass
    ordered = sorted(times)
    if len(ordered) >= 2:
        return ordered[-1] - ordered[-2]
    return timedelta(hours=1)


def price_coverage_hours(state, now: datetime | None = None) -> float | None:
    """Hours from ``now`` until the last known price slot ends (0 if exhausted).

    Prices are piecewise constant, so the last point still prices its whole
    slot. None when no price entity/series is available. Beyond this horizon
    the forecast holds the last known value.
    """
    times, _ = _extract_price_points(state)
    if not times:
        return None
    now = now or dt_util.now()
    end = max(times) + _last_slot_duration(state, times)
    return round(max(0.0, (end - now).total_seconds() / 3600.0), 2)


def _extract_price_points(state) -> tuple[list[datetime], list[float]]:
    """Best-effort extraction of timestamped prices from common price integrations."""
    if state is None:
        return [], []
    attrs = state.attributes
    times: list[datetime] = []
    values: list[float] = []
    rate_times, rate_values = _extract_compact_rates(attrs.get("rates"))
    times.extend(rate_times)
    values.extend(rate_values)
    for key in ("raw_today", "raw_tomorrow", "forecast"):
        series = attrs.get(key)
        if not isinstance(series, list):
            continue
        for item in series:
            if not isinstance(item, dict):
                continue
            start = (
                item.get("start")
                or item.get("hour")
                or item.get("time")
                or item.get("datetime")
            )
            value = item.get("value")
            if value is None:
                value = item.get("price")
            if start is None or value is None:
                continue
            parsed = dt_util.parse_datetime(start) if isinstance(start, str) else start
            if parsed is None:
                continue
            times.append(dt_util.as_local(parsed))
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                times.pop()
    return times, values


async def async_get_co2_forecast(
    hass: HomeAssistant,
    co2_entity: str | None,
    n: int,
) -> np.ndarray:
    """Return a CO2 intensity forecast array of length ``n`` (g/kWh).

    Uses the current sensor reading as a flat forecast (CO2 intensity is slow-varying).
    Returns zeros if no CO2 entity is configured or unavailable.
    """
    if not co2_entity:
        return np.zeros(n, dtype=float)
    state = hass.states.get(co2_entity)
    if state is None:
        return np.zeros(n, dtype=float)
    try:
        val = float(state.state)
    except (TypeError, ValueError):
        return np.zeros(n, dtype=float)
    return np.full(n, max(0.0, val), dtype=float)


async def async_get_price_forecast(
    hass: HomeAssistant,
    price_entity: str | None,
    n: int,
    step_minutes: float,
) -> np.ndarray:
    """Return a price array of length ``n``. Flat 1.0 if no price entity configured."""
    grid = _grid(dt_util.now(), n, step_minutes)
    if not price_entity:
        return np.ones(n, dtype=float)
    state = hass.states.get(price_entity)
    flat = 1.0
    if state is not None:
        try:
            flat = float(state.state)
        except (TypeError, ValueError):
            flat = 1.0
    times, values = _extract_price_points(state)
    if not times:
        return np.full(n, flat, dtype=float)
    series = _interp_step(times, values, grid, flat)
    # Guard against zero/negative scaling collapsing the objective.
    return np.clip(series, 0.01, None)
