"""Round-2 review H1: duty-zone kh must not collapse under closed-loop data."""
from __future__ import annotations

import numpy as np
import pytest

from custom_components.predictive_heating.const import (
    DUTY_KH_MIN_FRACTION,
    DUTY_KH_PRIOR_K_PER_H,
)
from custom_components.predictive_heating.models.identification import (
    _rollout_rmse,
    batch_fit_auto,
)
from custom_components.predictive_heating.models.rc_model_3r2c import (
    DEFAULT_PARAMS_3R2C,
)

KA, KH, KG, KAW, KWA = 0.01, 0.30, 0.03, 0.06, 0.015


def _floor_pi_rows(seed: int, n: int = 1500) -> list[tuple]:
    """Floor heating under a PI loop with slab lag and night setback."""
    rng = np.random.default_rng(seed)
    ta, tw, integ, slab = 21.0, 21.0, 0.3, 0.3
    rows = []
    for k in range(n):
        hour = (k // 2) % 24
        t_out = 3.0 + 5.0 * np.sin(2 * np.pi * (k - 18) / 48.0) + rng.normal(0, 0.3)
        target = 21.0 - (2.0 if (hour >= 22 or hour < 6) else 0.0)
        meas = np.round((ta + rng.normal(0, 0.02)) / 0.1) * 0.1
        err = target - meas
        integ = float(np.clip(integ + 0.05 * err, 0, 1))
        u = float(np.clip(0.6 * err + integ, 0, 1))
        slab += 0.15 * (u - slab)
        kg = KG + 0.02 * rng.normal()
        ta_n = ta + KA * (t_out - ta) + KH * slab + kg + KAW * (tw - ta)
        tw = tw + KWA * (ta - tw)
        meas_n = np.round((ta_n + rng.normal(0, 0.02)) / 0.1) * 0.1
        rows.append((meas, t_out, 0.0, u, meas_n, hour, None))
        ta = ta_n
    return rows


@pytest.mark.parametrize("seed", [0, 1])
def test_kh_stays_usable_and_rollout_not_worse(seed: int) -> None:
    rows = _floor_pi_rows(seed)
    model = batch_fit_auto(rows, step_minutes=30.0, duty_input=True)
    kh_prior = DUTY_KH_PRIOR_K_PER_H * 0.5
    assert model.kh >= DUTY_KH_MIN_FRACTION * kh_prior

    prior_params = DEFAULT_PARAMS_3R2C.copy()
    prior_params[2] = kh_prior
    starts = list(range(0, len(rows) - 24, 12))
    fitted = _rollout_rmse(rows, model.params, 30.0, starts, 24)
    prior = _rollout_rmse(rows, prior_params, 30.0, starts, 24)
    assert fitted <= prior * 1.001
