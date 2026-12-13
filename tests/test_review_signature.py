"""Review fixes: signature handling for legacy zones."""

from homeassistant.core import HomeAssistant

from custom_components.predictive_heating.const import CONF_IRRADIANCE_SENSOR
from custom_components.predictive_heating.inputs import ZoneInputs

from .test_rich_inputs import ROWS7, _entry, _set_states, _setup, _stored, _zone


async def test_irradiance_only_change_keeps_a_legacy_zone_model(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, hass_storage
):
    _set_states(hass)
    _stored(hass_storage, ZoneInputs().signature, ROWS7)  # learned on the weather proxy
    coordinator = await _setup(
        hass, _entry(_zone(**{CONF_IRRADIANCE_SENSOR: "sensor.irr"}))
    )
    core = coordinator._zones["vt"]
    assert core.model is not None
    assert len(core.buffer) == 60
    assert coordinator.store.get_signature("vt") == (
        ZoneInputs(irradiance_sensor="sensor.irr").signature
    )
