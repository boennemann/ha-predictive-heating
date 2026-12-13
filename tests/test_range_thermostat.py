"""Range-only thermostats (target_temp_low/high, no single temperature)."""

import asyncio
from types import SimpleNamespace

from custom_components.predictive_heating import climate_io
from custom_components.predictive_heating.climate_io import ZoneRuntime


class _Hass:
    def __init__(self, attrs):
        self._state = SimpleNamespace(state="heat", attributes=attrs)
        self.calls = []
        hass = self

        class _States:
            def get(self, entity_id):
                return hass._state

        class _Services:
            async def async_call(self, domain, service, data, blocking=True):
                hass.calls.append(data)
                if "target_temp_low" in data:
                    hass._state.attributes["target_temp_low"] = data["target_temp_low"]
                    hass._state.attributes["target_temp_high"] = data["target_temp_high"]

        self.states = _States()
        self.services = _Services()


BOSCH = {
    "current_temperature": 19.9,
    "target_temp_low": 20.5,
    "target_temp_high": 26.0,
    "min_temp": 5.0,
    "max_temp": 30.0,
    "target_temp_step": 0.5,
}


def test_read_setpoint_falls_back_to_low():
    hass = _Hass(dict(BOSCH))
    assert climate_io.read_setpoint(hass, "climate.x") == 20.5


def test_single_setpoint_wins_over_low():
    assert climate_io.setpoint_from_attributes({"temperature": 21.0, "target_temp_low": 18}) == 21.0


def test_write_moves_low_and_keeps_high():
    hass = _Hass(dict(BOSCH))
    rt = ZoneRuntime(zone_id="z", min_temp=5.0, max_temp=30.0, step=0.5)
    assert asyncio.run(climate_io.async_write_setpoint(hass, "climate.x", rt, 21.5))
    assert hass.calls[-1] == {
        "entity_id": "climate.x",
        "target_temp_low": 21.5,
        "target_temp_high": 26.0,
    }
    assert "temperature" not in hass.calls[-1]


def test_write_raises_high_when_below_target():
    attrs = dict(BOSCH, target_temp_high=21.0)
    hass = _Hass(attrs)
    rt = ZoneRuntime(zone_id="z", min_temp=5.0, max_temp=30.0, step=0.5)
    asyncio.run(climate_io.async_write_setpoint(hass, "climate.x", rt, 22.0))
    assert hass.calls[-1]["target_temp_high"] == 22.0
