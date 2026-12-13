"""Slab-heating plant for identification / closed-loop tests (not a test module).

Air + wall node with a lag between the thermostat duty and the heat reaching
the room. ``plant`` produces buffer rows from a VT-like PI loop tracking a
(optionally setback) target; ``closed_loop`` drives the real
mpc -> lookahead -> hysteresis chain on the same plant.
"""
from __future__ import annotations

import numpy as np

from custom_components.predictive_heating import inputs
from custom_components.predictive_heating.control import mpc

KA, KH, KG, KAW, KWA = 0.01, 0.30, 0.03, 0.06, 0.015


def plant(seed, n, lag, setback, kp=0.6, ki=0.05, sensor_q=0.1, hold_target=None):
    """Rows (indoor, t_out, sol, u, indoor_next, hour, vent) of a closed-loop plant."""
    rng = np.random.default_rng(seed)
    ta, tw, integ, slab = 21.0, 21.0, 0.3, 0.5
    rows = []
    for k in range(n):
        hour = (k // 2) % 24
        t_out = 3.0 + 5.0 * np.sin(2 * np.pi * (k - 18) / 48.0) + rng.normal(0, 0.3)
        target = 21.0 - (2.0 if (setback and (hour >= 22 or hour < 6)) else 0.0)
        if hold_target is not None:
            target = hold_target
        meas = np.round((ta + rng.normal(0, 0.02)) / sensor_q) * sensor_q
        err = target - meas
        integ = float(np.clip(integ + ki * err, 0, 1))
        u = float(np.clip(kp * err + integ, 0, 1))
        slab += lag * (u - slab)
        ta_n = ta + KA * (t_out - ta) + KH * slab + KG + 0.02 * rng.normal() + KAW * (tw - ta)
        tw += KWA * (ta - tw)
        meas_n = np.round((ta_n + rng.normal(0, 0.02)) / sensor_q) * sensor_q
        rows.append((meas, t_out, 0.0, u, meas_n, hour, None))
        ta = ta_n
    return rows


def open_loop_err(model, lag):
    """RMSE of a 12 h open-loop rollout (duty 1 for 4 h, then 0) against the plant."""
    n = 24
    u = np.r_[np.ones(8), np.zeros(16)]
    t_out = np.full(n, 3.0)
    ta, tw, slab = 20.0, 20.0, 0.5
    true = []
    for k in range(n):
        slab += lag * (u[k] - slab)
        ta_n = ta + KA * (t_out[k] - ta) + KH * slab + KG + KAW * (tw - ta)
        tw += KWA * (ta - tw)
        ta = ta_n
        true.append(ta)
    pred = model.simulate(20.0, t_out, np.zeros(n), u, tw0=20.0)[1:]
    return float(np.sqrt(np.mean((np.array(true) - pred) ** 2)))


def closed_loop(model, lag, hours=48, t_out=0.0, target=21.0):
    """Drive the real planning chain on the plant; returns the room trace."""
    n = 48
    price = np.full(200, 0.3)
    hyst = inputs.SetpointHysteresis()
    ta = tw = 20.0
    slab = integ = 0.5
    trace = []
    w_e = max(model.params[2], 1e-3) / 0.20
    for k in range(int(hours * 2)):
        p = price[k : k + n]
        plan = mpc.solve(
            model=model, t0=ta, t_out=np.full(n, t_out), sol=np.zeros(n), price=p,
            comfort_target=target, comfort_min=19.0, comfort_max=23.0,
            w_comfort=3.0, w_energy=w_e, start_hour=(k // 2) % 24, u_max=1.0,
        )
        heating = inputs.is_heating_plan(float(plan.u0), 1.0, previous=hyst.heating)
        sp = inputs.lookahead_setpoint(
            plan.temperature, 30, 60, 19.0, 23.0, False, ta, heating=heating,
            comfort_target=target, quantum=0.5,
            saturated=float(plan.u0) >= inputs.SATURATED_FRACTION * 1.0,
        )
        sp = hyst.update(sp, heating, 0.5, 19.0, 23.0, target)
        for _ in range(6):  # 5-min PI cycles of the thermostat
            err = sp - ta
            integ = float(np.clip(integ + 0.02 * err, 0.0, 1.0))
            u = float(np.clip(0.6 * err + integ, 0.0, 1.0))
            slab += lag / 6 * (u - slab)
            ta_n = ta + (KA * (t_out - ta) + KH * slab + KG + KAW * (tw - ta)) / 6
            tw += KWA * (ta - tw) / 6
            ta = ta_n
        trace.append(ta)
    return np.array(trace)
