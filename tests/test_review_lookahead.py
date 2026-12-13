"""Review fixes: lookahead setpoint, hysteresis and a closed-loop check."""

import numpy as np
import pytest

from custom_components.predictive_heating import inputs
from custom_components.predictive_heating.control import mpc
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C

LA = inputs.lookahead_setpoint


# ------------------------------------------------------------ unit semantics
def test_heating_rounds_up_and_idle_rounds_down():
    plan = [20.1, 20.2, 20.3]
    assert LA(plan, 30, 60, 19, 23, False, 20.0, heating=True, quantum=0.5) == 20.5
    assert LA(plan, 30, 60, 19, 23, False, 20.0, heating=False, quantum=0.5) == 20.0
    # Already on the grid (float noise) stays put.
    assert LA([21.0000001], 30, 60, 19, 23, False, 20.0, heating=True, quantum=0.5) == 21.0
    assert LA([20.4999999], 30, 60, 19, 23, False, 20.0, heating=False, quantum=0.5) == 20.5
    # Down: 0.05 K below a grid point still counts as on it; 0.2 K does not.
    assert LA([20.45], 30, 60, 19, 23, False, 20.0, heating=False, quantum=0.5) == 20.5
    assert LA([20.3], 30, 60, 19, 23, False, 20.0, heating=False, quantum=0.5) == 20.0
    # Up: a plan holding 21.05 does not write 21.5.
    assert LA([21.05], 30, 60, 19, 23, False, 20.0, heating=True, quantum=0.5) == 21.0
    assert LA([21.2], 30, 60, 19, 23, False, 20.0, heating=True, quantum=0.5) == 21.5


def test_lookahead_is_the_max_over_the_window():
    # A pre-heat hump early in the window must not be dropped for the last point.
    plan = [20.0, 21.8, 21.0, 20.0, 20.0]
    assert LA(plan, 30, 90, 19, 23, False, 20.0, heating=True, quantum=0.5) == 22.0
    # Points beyond the window do not count.
    assert LA(plan, 30, 30, 19, 23, False, 20.0, heating=True, quantum=0.5) == 20.0


def test_heating_plan_that_reaches_the_target_writes_at_least_the_target():
    # A slow floor plan creeping up: the next hour is still far below target.
    plan = list(np.linspace(20.1, 21.0, 6)) + [21.0] * 18
    sp = LA(plan, 30, 60, 19, 23, False, 20.0, heating=True, comfort_target=21.0, quantum=0.5)
    assert sp == 21.0
    # A plan that never gets there (expensive hours) gets no such floor.
    low = [20.0, 20.3, 20.3, 20.3]
    sp = LA(low, 30, 60, 19, 23, False, 20.0, heating=True, comfort_target=21.0, quantum=0.5)
    assert sp == 20.5


def test_heating_flag_from_plan():
    assert inputs.is_heating_plan(0.5, 1.0)
    assert not inputs.is_heating_plan(0.05, 1.0)
    assert inputs.is_heating_plan(0.3, 0.8)
    assert not inputs.is_heating_plan(0.3, 0.0)


def test_hysteresis_needs_two_cycles_unless_state_flips():
    h = inputs.SetpointHysteresis()
    assert h.update(21.0, True, 0.5) == 21.0
    assert h.update(21.5, True, 0.5) == 21.0  # first sighting
    assert h.update(21.0, True, 0.5) == 21.0  # jitter back, pending dropped
    assert h.update(21.5, True, 0.5) == 21.0
    assert h.update(21.5, True, 0.5) == 21.5  # second consecutive cycle
    assert h.update(21.5, True, 0.5) == 21.5
    assert h.update(22.0, True, 0.5) == 21.5
    assert h.update(20.5, True, 0.5) == 21.5  # a different candidate restarts
    assert h.update(20.5, True, 0.5) == 20.5
    # Heating -> idle switches immediately.
    assert h.update(19.5, False, 0.5) == 19.5
    # Sub-step differences never change the value.
    assert h.update(19.7, False, 0.5) == 19.5


# --------------------------------------------------------------- closed loop
KA, KH, LAG = 0.04, 2.0, 0.35  # per 30 min; the slab lags the duty


def _simulate(price, hours, t0=19.5, target=21.0, step=0.5, w_energy=4.0):
    """MPC (duty u in 0..1) -> lookahead setpoint -> PI loop -> floor plant."""
    n = 24
    model = RCModel3R2C(params=np.array([KA, 0.0, KH, 0.0, 0.0, 0.0, 0.0]))
    hyst = inputs.SetpointHysteresis()
    temp, slab, integ = t0, 0.0, 0.0
    trace, setpoints = [], []
    for k in range(int(hours * 2)):
        p = np.resize(np.asarray(price[k:], dtype=float), n) if k < len(price) else np.full(n, price[-1])
        if len(price) - k >= n:
            p = np.asarray(price[k : k + n], dtype=float)
        else:
            p = np.concatenate([np.asarray(price[k:], dtype=float), np.full(n, price[-1])])[:n]
        plan = mpc.solve(
            model=model,
            t0=temp,
            t_out=np.zeros(n),
            sol=np.zeros(n),
            price=p,
            comfort_target=target,
            comfort_min=19.0,
            comfort_max=23.0,
            w_comfort=1.0,
            w_energy=w_energy,
            start_hour=0,
            u_max=1.0,
        )
        heating = inputs.is_heating_plan(float(plan.u0), 1.0)
        sp = LA(
            plan.temperature, 30, 60, 19.0, 23.0, False, temp,
            heating=heating, comfort_target=target, quantum=step,
        )
        sp = hyst.update(sp, heating, step)
        setpoints.append(sp)
        # PI controller of the thermostat, 6 inner 5 min cycles per step.
        for _ in range(6):
            err = sp - temp
            integ = float(np.clip(integ + 0.02 * err, 0.0, 1.0))
            u = float(np.clip(0.6 * err + integ, 0.0, 1.0))
            slab += LAG / 6 * (u - slab) * 2.0
            temp += (KA * (0.0 - temp) + KH * slab) / 6
        trace.append(temp)
    return np.array(trace), np.array(setpoints)


def test_closed_loop_reaches_the_target_band():
    trace, sps = _simulate(np.full(60, 0.3), hours=24)
    # After the start-up the room stays within the band around the target.
    assert np.all(np.abs(trace[16:] - 21.0) <= 0.5), trace[16:]
    # The written setpoint is on the 0.5 K grid.
    assert np.allclose(sps / 0.5, np.round(sps / 0.5))
    # ... and is not stuck next to the room temperature while it is cold.
    assert sps[0] >= 20.5


def test_price_driven_preheat_survives_quantisation():
    price = np.concatenate([np.full(8, 0.1), np.full(60, 0.9)])
    trace, sps = _simulate(price, hours=14, t0=21.0, w_energy=10.0)
    # The cheap window (first 4 h) is used to heat above the target ...
    assert trace[:10].max() >= 21.5, trace[:10]
    assert sps[:10].max() >= 21.5
    # ... and the room stays inside the comfort band afterwards.
    assert trace.min() >= 19.0 and trace.max() <= 23.0
