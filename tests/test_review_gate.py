"""H1 defence in depth: zones with measured heat input default to advisory."""
from __future__ import annotations

import numpy as np
import pytest

from homeassistant.core import HomeAssistant

from custom_components.predictive_heating.const import (
    CONF_ALLOW_AUTONOMOUS_WRITES,
    CONF_ZONE_MODE,
    ZONE_MODE_ADVISORY,
    ZONE_MODE_AUTO,
)
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C

from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone


async def _advisory(hass, zone_extra: dict, kh: float, rmse: float = 0.2) -> bool:
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE, **zone_extra)))
    core = coordinator._zones["vt"]
    core.model = RCModel3R2C(
        params=np.array([0.02, 0.1, kh, 0.0, 0.05, 0.01, 0.0]),
        rmse=rmse, n_samples=500, step_minutes=30,
    )
    await coordinator.async_refresh()
    return coordinator.data["vt"].advisory


@pytest.mark.parametrize(
    "extra,kh,expected",
    [
        ({}, 0.25, True),  # no explicit mode
        ({CONF_ZONE_MODE: ZONE_MODE_ADVISORY}, 0.25, True),
        ({CONF_ZONE_MODE: ZONE_MODE_AUTO}, 0.25, True),  # no explicit opt-in
        ({CONF_ZONE_MODE: ZONE_MODE_AUTO, CONF_ALLOW_AUTONOMOUS_WRITES: True}, 0.01, True),
        ({CONF_ZONE_MODE: ZONE_MODE_ADVISORY, CONF_ALLOW_AUTONOMOUS_WRITES: True}, 0.25, True),
        ({CONF_ZONE_MODE: ZONE_MODE_AUTO, CONF_ALLOW_AUTONOMOUS_WRITES: True}, 0.25, False),
    ],
)
async def test_measured_zone_autonomy_gate(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, extra, kh, expected
):
    assert await _advisory(hass, extra, kh) is expected
