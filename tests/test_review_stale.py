"""Review fixes: stale observations after skipped samples."""

from datetime import timedelta

from homeassistant.core import HomeAssistant

from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone


async def test_skipped_sample_resets_both_observations(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    assert core.last_obs is not None and core.last_buffer_obs is not None

    # The solar entity drops out: the sample is skipped, nothing may survive.
    hass.states.async_set("sensor.pv_se", "unavailable")
    await coordinator.async_refresh()
    assert core.last_obs is None
    assert core.last_buffer_obs is None

    # It comes back: a fresh start, so no row can be built from the old one.
    from .test_rich_inputs import _set_states as reset_states

    reset_states(hass)
    await coordinator.async_refresh()
    assert not core.buffer
    assert core.last_obs is not None and core.last_buffer_obs is not None


async def test_stale_buffer_start_is_not_paired_with_the_current_sample(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    old_time = core.last_buffer_obs["time"] - timedelta(hours=3)
    core.last_buffer_obs["time"] = old_time
    await coordinator.async_refresh()
    assert not core.buffer  # a 3 h "step" is not a transition
    assert core.last_buffer_obs["time"] > old_time  # restarted from now


async def test_buffer_row_is_built_within_1_5_steps(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    core.last_buffer_obs["time"] -= timedelta(minutes=40)  # < 1.5 * 30 min
    await coordinator.async_refresh()
    assert len(core.buffer) == 1


async def test_stale_observation_is_not_used_for_the_residual(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
    core = coordinator._zones["vt"]
    # Pretend the previous observation was 3 h ago and the room was 3 K colder.
    core.last_obs["indoor"] = 17.0
    core.last_obs["time"] -= timedelta(hours=3)
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.prediction_error is None
    assert not res.disturbance

    # Recent previous observation: the residual is computed again.
    await coordinator.async_refresh()
    assert coordinator.data["vt"].prediction_error is not None
