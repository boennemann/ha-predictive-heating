"""State-vs-series detection used to decide whether solar state history is usable."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from custom_components.predictive_heating import inputs

T0 = datetime(2026, 12, 13, 11, 0, tzinfo=timezone.utc)


def _series(values, key="watts"):
    return [
        {"datetime": (T0 + timedelta(minutes=15 * k)).isoformat(), key: v}
        for k, v in enumerate(values)
    ]


def test_pvnode_state_tracks_its_series():
    state = SimpleNamespace(state="1000", attributes={"forecast": _series([1000, 1200])})
    assert inputs.state_tracks_series(state, now=T0)


def test_solcast_daily_total_does_not_track_series():
    state = SimpleNamespace(
        state="12.4",
        attributes={
            "detailedForecast": [
                {"period_start": (T0 + timedelta(minutes=30 * k)).isoformat(), "pv_estimate": v}
                for k, v in enumerate([3.2, 3.5])
            ]
        },
    )
    assert not inputs.state_tracks_series(state, now=T0)


def test_night_zero_tracks():
    state = SimpleNamespace(state="0", attributes={"forecast": _series([0, 0])})
    assert inputs.state_tracks_series(state, now=T0)


def test_pvnode_state_is_next_slot_value():
    # Live PVnode: at 11:07 the state equals the 11:15 slot (775) while the 11:00 slot is 965.
    state = SimpleNamespace(state="775.44", attributes={"forecast": _series([964.87, 775.44, 500.0])})
    assert inputs.state_tracks_series(state, now=T0 + timedelta(minutes=7))


def test_no_series_or_bad_state_is_false():
    assert not inputs.state_tracks_series(SimpleNamespace(state="5", attributes={}), now=T0)
    assert not inputs.state_tracks_series(
        SimpleNamespace(state="unavailable", attributes={"forecast": _series([1, 2])}), now=T0
    )
