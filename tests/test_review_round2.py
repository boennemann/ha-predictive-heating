"""Round-2 review fixes: weights, floor horizon, hysteresis, advisory gate."""
from __future__ import annotations

import numpy as np
import pytest

from custom_components.predictive_heating import inputs
from custom_components.predictive_heating.const import (
    DUTY_KH_PRIOR_K_PER_H,
    KH_PRIOR_LEGACY,
    MODE_WEIGHTS,
    MODE_ECO,
    MODE_PRICE,
)
from custom_components.predictive_heating.control import mpc
from custom_components.predictive_heating.models.rc_model_3r2c import RCModel3R2C

LA = inputs.lookahead_setpoint


def _settle(kh: float, u_max: float, w_comfort: float, w_energy: float) -> float:
    """Receding-horizon steady-state room temperature, constant price."""
    model = RCModel3R2C(params=np.array([0.01, 0.0, kh, 0.0, 0.0, 0.0, 0.0]))
    temp, n = 20.0, 24
    for _ in range(40):
        plan = mpc.solve(
            model=model, t0=temp, t_out=np.full(n, 2.0), sol=np.zeros(n),
            price=np.full(n, 1.0), comfort_target=21.0, comfort_min=19.0,
            comfort_max=23.0, w_comfort=w_comfort, w_energy=w_energy,
            start_hour=0, u_max=u_max,
        )
        temp = float(plan.temperature[0])
    return temp


@pytest.mark.parametrize("mode", [MODE_ECO, MODE_PRICE])
def test_duty_zone_energy_weight_scales_with_kh(mode: str) -> None:
    """M1: equal energy cost per kelvin keeps duty and legacy zones aligned."""
    w_c, w_e = MODE_WEIGHTS[mode]
    kh_duty = DUTY_KH_PRIOR_K_PER_H * 0.5
    legacy = _settle(KH_PRIOR_LEGACY, 6.0, w_c, w_e)
    duty = _settle(kh_duty, 1.0, w_c, w_e * kh_duty / KH_PRIOR_LEGACY)
    assert abs(legacy - duty) < 0.15


def test_comfort_floor_ignores_cheap_hours_far_ahead() -> None:
    """M2: reaching the target only in 8 h must not lift the setpoint now."""
    plan = [20.2] * 16 + [21.0] * 8
    sp = LA(plan, 30, 60, 19, 23, False, 20.0, heating=True,
            comfort_target=21.0, quantum=0.5)
    assert sp == 20.5
    soon = [20.2, 20.5, 20.8, 21.0] + [21.0] * 20
    assert LA(soon, 30, 60, 19, 23, False, 20.0, heating=True,
              comfort_target=21.0, quantum=0.5) == 21.0


def test_hysteresis_output_is_clamped_to_the_comfort_band() -> None:
    """L1."""
    h = inputs.SetpointHysteresis()
    assert h.update(21.0, True, 0.5, 19.0, 23.0) == 21.0
    # Held value 21.0 is above a lowered comfort_max; band change resets it.
    assert h.update(21.0, True, 0.5, 19.0, 20.5) == 20.5
    assert h.update(18.0, False, 0.5, 19.0, 20.5) == 19.0


def test_heating_flag_has_hysteresis() -> None:
    """L2: on above 0.15, off below 0.05, held in between."""
    assert not inputs.is_heating_plan(0.10, 1.0, previous=False)
    assert inputs.is_heating_plan(0.20, 1.0, previous=False)
    assert inputs.is_heating_plan(0.10, 1.0, previous=True)
    assert not inputs.is_heating_plan(0.04, 1.0, previous=True)


# ------------------------------------------------------------------ M3 / L6
def test_solar_resample_evaluates_each_states_series_at_its_time() -> None:
    from datetime import datetime, timedelta, timezone

    from homeassistant.core import State

    from custom_components.predictive_heating.services import _solar_resample

    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    def series(offset_h: float) -> list[dict]:
        return [
            {"datetime": (t0 + timedelta(hours=offset_h + h)).isoformat(), "watts": 100.0 * h}
            for h in range(0, 6)
        ]

    # State recorded at t0 with a forecast ramp 0..500 W over 5 h; its state
    # string ("9999") is the *current* value and must not be used inside the series.
    st = State("sensor.pv", "9999", {"forecast": series(0)},
               last_changed=t0, last_updated=t0)
    grid = [t0 + timedelta(hours=h) for h in range(4)]
    out = _solar_resample([st], grid)
    assert out == pytest.approx([0.0, 100.0, 200.0, 300.0])
    # Before the first state there is no value.
    assert _solar_resample([st], [t0 - timedelta(hours=1)]) == [None]
    # No series: the state value is the fallback.
    plain = State("sensor.pv", "42", {}, last_changed=t0, last_updated=t0)
    assert _solar_resample([plain], grid[:1]) == [42.0]
