"""Round 3: saturated heating floor, grid-aware clamp, hysteresis reset."""
from __future__ import annotations

import numpy as np

from custom_components.predictive_heating import inputs
from custom_components.predictive_heating.models.identification import batch_fit_auto

from . import slab_plant as sp

LA = inputs.lookahead_setpoint


def test_saturated_plan_floors_the_setpoint_at_target():
    plan = [19.2, 19.4, 19.6, 19.8]  # cannot reach the target in the horizon
    assert LA(plan, 30, 60, 19.0, 23.0, False, 19.0, heating=True,
              comfort_target=21.0, quantum=0.5) == 19.5
    assert LA(plan, 30, 60, 19.0, 23.0, False, 19.0, heating=True,
              comfort_target=21.0, quantum=0.5, saturated=True) == 21.0
    # Still clamped to the band.
    assert LA(plan, 30, 60, 19.0, 20.5, False, 19.0, heating=True,
              comfort_target=21.0, quantum=0.5, saturated=True) == 20.5


def test_setback_trained_model_holds_the_target_in_closed_loop():
    lag = 0.15
    rows = sp.plant(0, 1500, lag, setback=True)
    model = batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    trace = sp.closed_loop(model, lag)
    last = trace[48:]
    assert np.all(np.abs(last - 21.0) <= 0.3), (last.min(), last.max())


def test_grid_clamp_stays_on_the_grid_inside_the_band():
    assert inputs.grid_clamp(23.0, 19.2, 22.8, 0.5) == 22.5
    assert inputs.grid_clamp(19.0, 19.2, 22.8, 0.5) == 19.5
    assert inputs.grid_clamp(21.5, 19.2, 22.8, 0.5) == 21.5
    assert inputs.grid_clamp(25.0, 19.0, 23.0, None) == 23.0
    # Band narrower than a step: plain clamp.
    assert inputs.grid_clamp(21.5, 21.1, 21.4, 0.5) == 21.4


def test_lookahead_output_is_quantised_then_clamped_in_band():
    out = LA([25.0, 25.0], 30, 60, 19.2, 22.8, False, 21.0, heating=True,
             comfort_target=21.0, quantum=0.5)
    assert out == 22.5
    out = LA([15.0, 15.0], 30, 60, 19.2, 22.8, False, 21.0, heating=False, quantum=0.5)
    assert out == 19.5
    assert LA([21.0], 30, 60, 19.2, 22.8, True, 21.0, quantum=0.5) == 19.5


def test_hysteresis_output_is_grid_clamped():
    h = inputs.SetpointHysteresis()
    assert h.update(23.0, True, 0.5, 19.2, 22.8) == 22.5
    assert h.update(19.0, False, 0.5, 19.2, 22.8) == 19.5


def test_hysteresis_resets_when_the_target_changes():
    h = inputs.SetpointHysteresis()
    assert h.update(21.0, True, 0.5, 19.0, 23.0, 21.0) == 21.0
    # Same heating state, candidate within one step: normally held at 21.0 ...
    assert h.update(21.0, True, 0.5, 19.0, 23.0, 21.0) == 21.0
    # ... but a changed target drops the held value, the new candidate wins.
    assert h.update(22.0, True, 0.5, 19.0, 23.0, 22.0) == 22.0
    assert h.update(21.5, True, 0.5, 19.0, 23.0, 21.5) == 21.5
