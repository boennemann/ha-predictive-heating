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


# ---------------------------------------------------- 4: true hold-out split
def test_holdout_fits_on_the_first_70_percent_and_scores_the_last_30(monkeypatch):
    from custom_components.predictive_heating.models import identification as ident

    rows = sp.plant(0, 1500, 0.15, setback=False, hold_target=21.0)
    seen = {}
    real = ident._holdout_improves

    def spy(samples, theta_fit, theta_prior, step, first=None):
        seen.update(first=first, n=len(samples), fit=theta_fit, prior=theta_prior)
        return real(samples, theta_fit, theta_prior, step, first=first)

    monkeypatch.setattr(ident, "_holdout_improves", spy)
    batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    assert seen["n"] == 1500 and seen["first"] == 1050
    train = batch_fit_auto(rows[:1050], 30.0, duty_input=True, _kh_mode="free").params
    assert np.allclose(seen["fit"], train)  # the candidate never saw rows 1050+
    assert seen["prior"][2] == 0.25  # DUTY_KH_PRIOR_K_PER_H * 30 / 60


def test_accepted_kh_is_capped_at_a_multiple_of_the_prior(monkeypatch):
    from custom_components.predictive_heating.models import identification as ident

    rows = sp.plant(0, 1500, 0.15, setback=False, hold_target=21.0)
    uncapped = batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    assert uncapped.params[2] <= 2.0 * 0.25 + 1e-9
    monkeypatch.setattr(ident, "DUTY_KH_MAX_FACTOR", 1.2)
    capped = batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    assert abs(capped.params[2] - 1.2 * 0.25) < 1e-9


def test_held_target_lag_data_keeps_kh_within_the_plausible_range():
    # Reviewer scenario: slab lag 0.15, room held at the target. The plain fit
    # inflates kh to ~0.47; it must stay within [0.3x, 2x] of the prior. (The
    # in-distribution hold-out genuinely prefers the inflated kh here, so the
    # 12 h open-loop error is NOT guaranteed to beat the prior: open question.)
    lag = 0.15
    rows = sp.plant(0, 1500, lag, setback=False, hold_target=21.0)
    m = batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    assert 0.3 * 0.25 <= m.params[2] <= 2.0 * 0.25 + 1e-9
