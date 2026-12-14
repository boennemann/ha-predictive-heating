"""Window/door contacts: no learning and no setpoint writes while one is open."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from homeassistant.core import HomeAssistant, State, callback
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.util import dt as dt_util

from custom_components.predictive_heating import inputs, services
from custom_components.predictive_heating.const import (
    CONF_CLIMATE_ENTITY,
    CONF_WEATHER_ENTITY,
    CONF_WINDOW_SENSORS,
    CONF_ZONES,
    DOMAIN,
    WINDOW_RECOVERY_HOLD,
)
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C

from .test_rich_inputs import _entry, _set_states, _setup, _zone

WINDOW = "binary_sensor.win"
HOLD = timedelta(minutes=60)
SETTLE = timedelta(minutes=30)


def _st(state: str, changed):
    return SimpleNamespace(state=state, last_changed=changed)


# ------------------------------------------------------------- pure tracker
def test_tracker_open_close_and_recovery():
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    # First sight, closed for a long time: nothing to freeze.
    assert tracker.update({WINDOW: _st("off", t0 - timedelta(days=1))}, t0, HOLD) == (
        False,
        False,
    )
    t1 = t0 + timedelta(minutes=15)
    assert tracker.update({WINDOW: _st("on", t1)}, t1, HOLD, SETTLE) == (True, True)
    # Closed five minutes before this cycle: closed at once, still recovering.
    t2 = t1 + timedelta(minutes=15)
    closed_at = t2 - timedelta(minutes=5)
    closed = {WINDOW: _st("off", closed_at)}
    assert tracker.update(closed, t2, HOLD, SETTLE) == (False, True)
    assert tracker.last_open == closed_at
    # The recovery counts from the closing, not from the cycle that saw it.
    minute = timedelta(minutes=1)
    assert tracker.update(closed, closed_at + HOLD - minute, HOLD, SETTLE) == (False, True)
    assert tracker.update(closed, closed_at + HOLD, HOLD, SETTLE) == (False, False)


def test_tracker_does_not_believe_a_closed_right_after_a_dropout():
    """A bridge restarts with the window open and reports "off" for a while."""
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    assert tracker.update({WINDOW: _st("on", t0)}, t0, HOLD, SETTLE) == (True, True)
    # Between two cycles: unavailable, back as "on" for seconds, then "off".
    back = t0 + timedelta(minutes=5)
    tracker.observe(WINDOW, "on", "unavailable", back - timedelta(minutes=2))
    tracker.observe(WINDOW, "unavailable", "on", back)
    tracker.observe(WINDOW, "on", "off", back + timedelta(seconds=15))
    false_off = {WINDOW: _st("off", back + timedelta(seconds=15))}
    t1 = t0 + timedelta(minutes=15)
    assert tracker.update(false_off, t1, HOLD, SETTLE) == (True, True)
    # The contact's next telegram corrects it; a later real closing counts at once.
    t2 = t1 + timedelta(minutes=15)
    tracker.observe(WINDOW, "off", "on", t2)
    assert tracker.update({WINDOW: _st("on", t2)}, t2, HOLD, SETTLE) == (True, True)
    t3 = t2 + timedelta(hours=4)
    assert tracker.update({WINDOW: _st("off", t3)}, t3, HOLD, SETTLE) == (False, True)


def test_tracker_distrusts_a_closed_after_a_dropout_when_opened_between_cycles():
    """The last cycle saw it closed; it was opened, then the bridge dropped out."""
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    tracker.update({WINDOW: _st("off", t0 - timedelta(days=1))}, t0, HOLD, SETTLE)
    tracker.observe(WINDOW, "off", "on", t0 + timedelta(minutes=3))
    tracker.observe(WINDOW, "on", "unavailable", t0 + timedelta(minutes=5))
    back = t0 + timedelta(minutes=7)
    tracker.observe(WINDOW, "unavailable", "on", back)
    tracker.observe(WINDOW, "on", "off", back + timedelta(seconds=15))
    false_off = {WINDOW: _st("off", back + timedelta(seconds=15))}
    assert tracker.update(false_off, t0 + timedelta(minutes=15), HOLD, SETTLE) == (
        True,
        True,
    )
    assert tracker.update(false_off, t0 + timedelta(minutes=30), HOLD, SETTLE) == (
        True,
        True,
    )


def test_tracker_believes_a_closed_that_outlasts_the_settling_time():
    """Closed during the dropout: believed once the contact has had time to report."""
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    tracker.update({WINDOW: _st("on", t0)}, t0, HOLD, SETTLE)
    tracker.observe(WINDOW, "unavailable", "off", t0 + timedelta(minutes=5))
    closed = {WINDOW: _st("off", t0 + timedelta(minutes=5))}
    assert tracker.update(closed, t0 + timedelta(minutes=30), HOLD, SETTLE) == (True, True)
    assert tracker.update(closed, t0 + timedelta(minutes=36), HOLD, SETTLE) == (False, True)
    # The recovery counts from the last cycle that still took it for open.
    assert tracker.update(closed, t0 + timedelta(minutes=89), HOLD, SETTLE) == (False, True)
    assert tracker.update(closed, t0 + timedelta(minutes=90), HOLD, SETTLE) == (False, False)


def test_tracker_closed_contact_returning_from_a_dropout_stays_closed():
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    tracker.update({WINDOW: _st("off", t0 - timedelta(days=1))}, t0, HOLD, SETTLE)
    back = t0 + timedelta(minutes=5)
    tracker.observe(WINDOW, "unavailable", "off", back)
    # Not open for control; learning pauses, as what happened in between is unknown.
    assert tracker.update(
        {WINDOW: _st("off", back)}, t0 + timedelta(minutes=15), HOLD, SETTLE
    ) == (False, True)


@pytest.mark.parametrize("gone", ["unavailable", "unknown", None])
def test_tracker_keeps_last_known_value_while_unavailable(gone):
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    tracker.update({WINDOW: _st("on", t0)}, t0, HOLD)
    t1 = t0 + timedelta(minutes=15)
    state = None if gone is None else _st(gone, t1)
    assert tracker.update({WINDOW: state}, t1, HOLD) == (True, True)


def test_tracker_never_seen_freezes_learning_but_is_not_open():
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    assert tracker.update({WINDOW: _st("unavailable", t0)}, t0, HOLD) == (False, True)
    assert tracker.update({WINDOW: None}, t0 + timedelta(hours=5), HOLD) == (False, True)


def test_tracker_catches_an_airing_between_two_cycles():
    t0 = dt_util.utcnow()
    tracker = inputs.WindowTracker()
    tracker.update({WINDOW: _st("off", t0 - timedelta(days=1))}, t0, HOLD)
    # Opened and closed again before the next cycle: only last_changed moved.
    t1 = t0 + timedelta(minutes=15)
    assert tracker.update(
        {WINDOW: _st("off", t1 - timedelta(minutes=3))}, t1, HOLD
    ) == (False, True)


def test_tracker_any_open_contact_counts_and_removed_ones_are_forgotten():
    t0 = dt_util.utcnow()
    old = t0 - timedelta(days=1)
    tracker = inputs.WindowTracker()
    states = {WINDOW: _st("off", old), "binary_sensor.door": _st("on", old)}
    assert tracker.update(states, t0, HOLD) == (True, True)
    t1 = t0 + timedelta(hours=3)
    assert tracker.update({WINDOW: _st("off", old)}, t1, HOLD) == (False, False)
    assert set(tracker.known) == {WINDOW}


def test_window_sensor_ids_accepts_string_list_and_empty():
    assert inputs.window_sensor_ids(None) == ()
    assert inputs.window_sensor_ids([]) == ()
    assert inputs.window_sensor_ids(WINDOW) == (WINDOW,)
    assert inputs.window_sensor_ids([WINDOW, ""]) == (WINDOW,)


def test_relax_tw_matches_the_model_step_and_composes():
    model = RCModel3R2C(params=np.array([0.02, 0.1, 0.2, 0.0, 0.05, 0.1, 0.0]), tw=25.0)
    model.step(20.0, 5.0, 0.0, 0.0)
    assert inputs.relax_tw(25.0, 20.0, 0.1, 1.0) == pytest.approx(model.tw)
    half = inputs.relax_tw(inputs.relax_tw(25.0, 20.0, 0.1, 0.5), 20.0, 0.1, 0.5)
    assert half == pytest.approx(model.tw)
    assert inputs.relax_tw(25.0, 20.0, 0.1, 0.0) == 25.0


def test_freeze_blocks_from_history():
    start = dt_util.utcnow() - timedelta(days=1)
    end = start + timedelta(days=1)

    def at(hours):
        return start + timedelta(hours=hours)

    def st(state, hours):
        return State(WINDOW, state, last_changed=at(hours), last_updated=at(hours))

    # Closed at the start, open 2 h..5 h with a dropout in between, open again
    # from 20 h to the end.
    history = [st("off", -1), st("on", 2), st("unavailable", 3), st("on", 3.1),
               st("off", 5), st("on", 20)]
    blocks = inputs.window_freeze_blocks([history], start, end, HOLD)
    assert blocks == [(at(2), at(6)), (at(20), end + HOLD)]
    assert inputs.in_blocks(blocks, at(1.5), at(2.5))
    assert inputs.in_blocks(blocks, at(5.5), at(6.5))
    assert not inputs.in_blocks(blocks, at(6), at(6.5))
    assert not inputs.in_blocks(blocks, at(1), at(2))

    # Unknown until the first reading; no reading at all freezes everything.
    late = inputs.window_freeze_blocks([[st("off", 4)]], start, end, HOLD)
    assert late == [(start, at(4))]
    assert inputs.window_freeze_blocks([[]], start, end, HOLD) == [(start, end)]
    assert inputs.window_freeze_blocks(
        [[st("unavailable", 1)]], start, end, HOLD
    ) == [(start, end)]


# ------------------------------------------------------------- coordinator
def _model(k_wa: float = 0.01) -> RCModel3R2C:
    return RCModel3R2C(
        params=np.array([0.02, 0.1, 0.2, 0.0, 0.05, k_wa, 0.0]),
        rmse=0.2, n_samples=500, step_minutes=30,
    )


async def _window_zone(hass: HomeAssistant, window_state: str | None = "off"):
    _set_states(hass)
    writes: list[dict] = []

    @callback
    def _record(call):
        writes.append(dict(call.data))

    hass.services.async_register("climate", "set_temperature", _record)
    if window_state is not None:
        hass.states.async_set(WINDOW, window_state)
    coordinator = await _setup(
        hass, _entry(_zone(**{CONF_WINDOW_SENSORS: [WINDOW]}))
    )
    return coordinator, coordinator._zones["vt"], writes


async def test_zone_without_contacts_reports_no_window_state(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    _set_states(hass)
    coordinator = await _setup(hass, _entry(_zone()))
    res = coordinator.data["vt"]
    assert res.window_open is None
    assert not res.disturbance and res.disturbance_cause is None


async def test_open_window_freezes_learning_and_blocks_writes(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, writes = await _window_zone(hass)
    res = coordinator.data["vt"]
    assert res.window_open is False and not res.disturbance
    assert core.last_buffer_obs is not None

    core.model = _model()
    # A full step has passed: without the window this cycle would add a row.
    core.last_buffer_obs["time"] -= timedelta(minutes=30)
    hass.states.async_set(WINDOW, "on")
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert not core.buffer
    assert res.window_open is True
    assert res.disturbance and res.disturbance_cause == "window"
    assert not res.advisory  # the zone would write, were the window closed
    assert not res.applied and writes == []
    assert res.recommended_setpoint == 21.0  # what the thermostat already has
    assert core.last_buffer_obs is None
    assert core.disturbance_until is None

    await coordinator.async_refresh()
    assert not core.buffer and core.last_buffer_obs is None and writes == []

    sensor = next(
        s for s in hass.states.async_all("binary_sensor") if "disturbance" in s.entity_id
    )
    assert sensor.state == "on"
    assert sensor.attributes["cause"] == "window"
    assert sensor.attributes["window_open"] is True


async def test_no_write_when_started_with_the_window_open(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    """After a restart there is no held setpoint: the plan must still not go out."""
    coordinator, core, writes = await _window_zone(hass, "on")
    assert core.hold_setpoint is None
    core.model = _model()
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.window_open is True and not res.advisory
    assert writes == [] and not res.applied


async def test_control_resumes_at_close_and_learning_after_the_recovery(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, writes = await _window_zone(hass, "on")
    core.model = _model()
    await coordinator.async_refresh()
    assert writes == []

    hass.states.async_set(WINDOW, "off")
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.window_open is False
    # Control is back at once, with a fresh plan (no stale held setpoint) ...
    assert res.applied and len(writes) == 1
    # ... while the room recovers and nothing is learned yet.
    assert res.disturbance and res.disturbance_cause == "window"
    assert core.last_buffer_obs is None

    core.windows.last_open -= WINDOW_RECOVERY_HOLD
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert not res.disturbance and res.disturbance_cause is None
    assert core.last_buffer_obs is not None


async def test_unavailable_contact_keeps_the_window_open(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, writes = await _window_zone(hass, "on")
    core.model = _model()
    hass.states.async_set(WINDOW, "unavailable")
    await coordinator.async_refresh()
    assert coordinator.data["vt"].window_open is True
    assert writes == []


async def test_false_closed_after_a_dropout_does_not_write(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, writes = await _window_zone(hass, "on")
    core.model = _model()
    for state in ("unavailable", "on", "off", "off", "on"):
        hass.states.async_set(WINDOW, state)
        await hass.async_block_till_done()
        await coordinator.async_refresh()
        assert coordinator.data["vt"].window_open is True
    assert writes == []

    # Still closed when the settling time is over: believed, control is back.
    hass.states.async_set(WINDOW, "off")
    await hass.async_block_till_done()
    core.windows.returned_at[WINDOW] -= timedelta(minutes=30)
    await coordinator.async_refresh()
    assert coordinator.data["vt"].window_open is False and len(writes) == 1


async def test_missing_contact_pauses_learning_and_warns_once(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, caplog
):
    coordinator, core, _writes = await _window_zone(hass, None)
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.window_open is False
    assert res.disturbance and res.disturbance_cause == "window"
    assert core.last_buffer_obs is None
    assert caplog.text.count(f"window contact {WINDOW} has no state") == 1


def _set_thermostat(hass, setpoint):
    state = hass.states.get("climate.vt")
    hass.states.async_set(
        "climate.vt", state.state, {**state.attributes, "temperature": setpoint}
    )


async def test_frost_setpoint_of_the_window_mode_is_not_a_manual_override(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    """An automation puts the thermostat into its window-open mode: it reports 8."""
    coordinator, core, writes = await _window_zone(hass)
    core.model = _model()
    await coordinator.async_refresh()
    before = coordinator.data["vt"].recommended_setpoint
    assert len(writes) == 1
    _set_thermostat(hass, before)  # the thermostat took the write
    await coordinator.async_refresh()
    core.runtime.last_written_at -= timedelta(hours=1)  # and it has long settled

    hass.states.async_set(WINDOW, "on")
    _set_thermostat(hass, 8.0)
    for _ in range(2):
        await coordinator.async_refresh()
        res = coordinator.data["vt"]
        assert res.window_open is True and not res.manual_override
        assert res.recommended_setpoint == before
        assert res.applied_setpoint == 8.0

    # Window closed, the thermostat is back on its old setpoint: no hold.
    hass.states.async_set(WINDOW, "off")
    _set_thermostat(hass, before)
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.window_open is False and not res.manual_override
    assert core.runtime.override_until is None


async def test_cycle_right_after_closing_does_not_take_the_frost_setpoint_for_the_user(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    """The contact reads closed, the thermostat has not left its window mode yet."""
    coordinator, core, writes = await _window_zone(hass)
    core.model = _model()
    await coordinator.async_refresh()
    before = coordinator.data["vt"].recommended_setpoint
    _set_thermostat(hass, before)
    await coordinator.async_refresh()
    core.runtime.last_written_at -= timedelta(hours=1)

    hass.states.async_set(WINDOW, "on")
    _set_thermostat(hass, 8.0)
    await coordinator.async_refresh()

    hass.states.async_set(WINDOW, "off")
    await coordinator.async_refresh()  # still reports 8
    res = coordinator.data["vt"]
    assert res.window_open is False and not res.manual_override
    assert core.runtime.override_until is None
    assert core.closed_setpoint != 8.0

    _set_thermostat(hass, before)
    core.windows.last_open -= timedelta(minutes=15)
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert not res.manual_override and core.runtime.override_until is None


async def test_setpoint_changed_with_an_open_window_counts_once_it_is_closed(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, writes = await _window_zone(hass)
    core.model = _model()
    await coordinator.async_refresh()
    _set_thermostat(hass, coordinator.data["vt"].recommended_setpoint)
    await coordinator.async_refresh()
    written = len(writes)

    core.runtime.last_written_at -= timedelta(hours=1)  # our write has long settled
    hass.states.async_set(WINDOW, "on")
    _set_thermostat(hass, 17.0)
    await coordinator.async_refresh()
    assert not coordinator.data["vt"].manual_override

    hass.states.async_set(WINDOW, "off")
    await coordinator.async_refresh()
    core.windows.last_open -= timedelta(minutes=10)  # closed a while ago
    await coordinator.async_refresh()
    res = coordinator.data["vt"]
    assert res.window_open is False and res.manual_override
    assert res.advisory and len(writes) == written


async def test_slow_node_follows_the_room_during_a_window_freeze(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, _writes = await _window_zone(hass, "on")
    core.model = _model(k_wa=0.1)
    core.tw = 25.0
    await coordinator.async_refresh()
    core.tw = 25.0
    core.freeze_tw_at -= timedelta(minutes=30)
    await coordinator.async_refresh()
    # One 30 min step next to a 20 C room: 25 + 0.1 * (20 - 25).
    assert core.tw == pytest.approx(24.5, abs=0.02)

    # Closed and recovered: rows step the slow node again, the marker is gone.
    hass.states.async_set(WINDOW, "off")
    await coordinator.async_refresh()
    core.windows.last_open -= WINDOW_RECOVERY_HOLD
    await coordinator.async_refresh()
    assert core.freeze_tw_at is None


# --------------------------------------------------------------- bootstrap
def _history(start, window_states):
    def mk(entity, state, attrs, hours):
        ts = start + timedelta(hours=hours)
        return State(entity, state, attrs, last_changed=ts, last_updated=ts)

    return {
        "climate.vt": [
            mk(
                "climate.vt",
                "heat",
                {"current_temperature": 20.0 + 0.5 * np.sin(h / 4.0), "temperature": 21.0},
                h,
            )
            for h in range(48)
        ],
        WINDOW: [mk(WINDOW, state, {}, hours) for state, hours in window_states],
    }


async def _bootstrap(hass, coordinator, raw):
    class _Instance:
        async def async_add_executor_job(self, fn, *args):
            assert WINDOW in args[3]  # the contact's history is requested
            return raw

    with patch(
        "homeassistant.components.recorder.get_instance", return_value=_Instance()
    ):
        await services._bootstrap_zone(
            hass, coordinator, coordinator._zone_configs()[0], 2
        )


async def test_bootstrap_skips_rows_with_an_open_window(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    coordinator, core, _writes = await _window_zone(hass)
    start = dt_util.utcnow() - timedelta(days=2)
    # Open from 10:15 to 20:15 after the start: frozen until 21:15. Of the 95
    # half-hour rows, those starting at 10:00 .. 21:00 (23 rows) are dropped.
    raw = _history(start, [("off", 0), ("on", 10.25), ("off", 20.25)])
    await _bootstrap(hass, coordinator, raw)
    assert len(core.buffer) == 95 - 23


@pytest.mark.parametrize(
    "window_states", [[("on", 0)], [], [("unavailable", 0)]]
)
async def test_bootstrap_without_usable_rows_keeps_the_model(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant, window_states
):
    coordinator, core, _writes = await _window_zone(hass)
    model = _model()
    core.model = model
    core.buffer = [[20.0, 5.0, 0.0, 1.0, 20.1, 12, None]]
    start = dt_util.utcnow() - timedelta(days=2)
    await _bootstrap(hass, coordinator, _history(start, window_states))
    assert core.model is model
    assert len(core.buffer) == 1


# ------------------------------------------------------------ options flow
async def test_window_sensors_round_trip_through_the_options_flow(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    hass.states.async_set(
        "climate.vt",
        "off",
        {"current_temperature": 21.0, "temperature": 21.5, "min_temp": 5, "max_temp": 30,
         "target_temp_step": 0.5, "supported_features": 1},
    )
    hass.states.async_set("weather.home", "cloudy", {"temperature": 5.0})
    hass.states.async_set(WINDOW, "off")
    entry = MockConfigEntry(
        domain=DOMAIN, data={CONF_WEATHER_ENTITY: "weather.home"}, options={CONF_ZONES: []}
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    async def add_zone(user_input):
        result = await hass.config_entries.options.async_init(entry.entry_id)
        result = await hass.config_entries.options.async_configure(
            result["flow_id"], {"next_step_id": "add_zone"}
        )
        result = await hass.config_entries.options.async_configure(
            result["flow_id"], user_input
        )
        assert result["type"] == FlowResultType.CREATE_ENTRY, result
        await hass.async_block_till_done()
        return result["data"][CONF_ZONES][0]

    zone = await add_zone(
        {CONF_CLIMATE_ENTITY: "climate.vt", CONF_WINDOW_SENSORS: [WINDOW]}
    )
    assert zone[CONF_WINDOW_SENSORS] == [WINDOW]
    # Submitted empty: the contacts are removed again.
    zone = await add_zone({CONF_CLIMATE_ENTITY: "climate.vt", CONF_WINDOW_SENSORS: []})
    assert CONF_WINDOW_SENSORS not in zone
