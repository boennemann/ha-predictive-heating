"""Review fixes: solar consistency between learning and forecast."""

from datetime import timedelta

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.predictive_heating.const import (
    CONF_SOLAR_FORECAST_ENTITIES,
    CONF_SOLAR_SCALE_W,
)
from custom_components.predictive_heating.inputs import ZoneInputs

from .test_rich_inputs import _entry, _set_states, _setup, _zone


def _series(watts, hours=24, start_back=3):
    start = dt_util.now() - timedelta(hours=start_back)
    return [
        {
            "datetime": (start + timedelta(minutes=15 * k)).isoformat(),
            "watts": watts,
        }
        for k in range(hours * 4)
    ]


async def test_each_entity_contributes_its_own_series_at_now(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    # States are nonsense (daily kWh style); only the series carries power.
    hass.states.async_set("sensor.pv_a", "12.5", {"forecast": _series(1000.0)})
    hass.states.async_set("sensor.pv_b", "7.1", {"forecast": _series(500.0)})
    zone = _zone(
        **{
            CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_a", "sensor.pv_b"],
            CONF_SOLAR_SCALE_W: 1000,
        }
    )
    coordinator = await _setup(hass, _entry(zone))
    res = coordinator.data["vt"]
    assert res.sol_now == 1.5
    assert abs(res.sol_forecast[0] - 1.5) < 1e-6
    assert not res.sol_clipped


async def test_unreadable_entity_skips_the_sample_but_not_the_forecast(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    hass.states.async_set("sensor.pv_b", "unavailable")
    zone = _zone(
        **{
            CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_se", "sensor.pv_b"],
            CONF_SOLAR_SCALE_W: 1000,
        }
    )
    coordinator = await _setup(hass, _entry(zone))
    core = coordinator._zones["vt"]
    res = coordinator.data["vt"]
    assert res.sol_now is None
    assert core.last_obs is None and not core.buffer
    # The forecast still uses the entity that is available.
    assert res.sol_forecast and abs(res.sol_forecast[0] - 0.5) < 1e-6


async def test_sol_clipped_is_exposed_and_default_scale_is_10kw(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    hass.states.async_set("sensor.pv_se", "9000", {"forecast": _series(9000.0)})
    small = _zone(
        **{CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_se"], CONF_SOLAR_SCALE_W: 1000}
    )
    coordinator = await _setup(hass, _entry(small))
    assert coordinator.data["vt"].sol_now == 2.0
    assert coordinator.data["vt"].sol_clipped
    rec = [s for s in hass.states.async_all("sensor") if "recommended" in s.entity_id]
    assert rec[0].attributes["sol_clipped"] is True

    default = {CONF_SOLAR_FORECAST_ENTITIES: ["sensor.pv_se"]}
    zi = coordinator.zone_inputs(_zone(**default))
    assert zi.solar_scale == 10000.0 == ZoneInputs().solar_scale


def test_bulky_diagnostics_are_not_recorded():
    from custom_components.predictive_heating.sensor import ZoneSensor

    assert "sol_forecast" in ZoneSensor._unrecorded_attributes
    assert "forecast" in ZoneSensor._unrecorded_attributes
    # Small scalar diagnostics stay in the history.
    assert "sol_clipped" not in ZoneSensor._unrecorded_attributes
