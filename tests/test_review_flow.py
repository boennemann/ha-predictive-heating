"""Review fixes: flow-based u_max and the flow-unavailable diagnostic."""

from unittest.mock import patch

import numpy as np
from homeassistant.core import HomeAssistant

from custom_components.predictive_heating import coordinator as coord_mod
from custom_components.predictive_heating.const import (
    CONF_FLOW_TEMP_REFERENCE_DELTA,
    CONF_FLOW_TEMP_SENSOR,
)

from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone


def _capture(calls):
    real = coord_mod.mpc.solve

    def spy(*args, **kwargs):
        calls.append(kwargs.get("u_max"))
        return real(*args, **kwargs)

    return spy


async def test_u_max_is_one_until_the_heating_curve_is_fitted(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    # Flow 20.5 is below the comfort target: the old code bounded u at 0.
    _set_states(hass, flow="20.5")
    calls: list = []
    with patch.object(coord_mod.mpc, "solve", _capture(calls)):
        coordinator = await _setup(
            hass,
            _entry(
                _zone(**RICH_ZONE),
                **{CONF_FLOW_TEMP_SENSOR: "sensor.flow", CONF_FLOW_TEMP_REFERENCE_DELTA: 10},
            ),
        )
    assert coordinator._zones["vt"].flow_curve is None
    assert calls and all(np.all(np.asarray(u) == 1.0) for u in calls)


async def test_fitted_curve_bounds_u_max_with_floor_against_comfort_max(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass, flow="20.5")
    coordinator = await _setup(
        hass,
        _entry(_zone(**RICH_ZONE), **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"}),
    )
    core = coordinator._zones["vt"]
    core.flow_curve = (24.0, -0.5, 40)  # predicted flow ~24 -> below comfort_max
    calls: list = []
    with patch.object(coord_mod.mpc, "solve", _capture(calls)):
        await coordinator.async_refresh()
    u_max = np.asarray(calls[-1])
    assert u_max.min() >= 0.25  # never all-zero
    assert u_max.max() <= 1.0 + 1e-9


async def test_missing_flow_skips_the_sample_and_is_reported(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(
        hass,
        _entry(_zone(**RICH_ZONE), **{CONF_FLOW_TEMP_SENSOR: "sensor.flow"}),
    )
    res = coordinator.data["vt"]
    assert res.u_now is not None and res.flow_unavailable_since is None

    hass.states.async_set("sensor.flow", "unavailable")
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.u_now is None  # no plain-duty fallback: that would mix units
    assert res.flow_unavailable_since is not None
    since = res.flow_unavailable_since
    rec = [s for s in hass.states.async_all("sensor") if "recommended" in s.entity_id]
    assert rec[0].attributes["flow_unavailable_since"] == since

    await coordinator.async_refresh()
    assert coordinator.data["vt"].flow_unavailable_since == since  # first loss kept

    hass.states.async_set("sensor.flow", "35")
    await coordinator.async_refresh()
    assert coordinator.data["vt"].flow_unavailable_since is None
