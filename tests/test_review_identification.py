"""Review fixes: identification and weights for measured-duty zones (u in 0..1)."""

from unittest.mock import patch

import numpy as np
import pytest
from homeassistant.core import HomeAssistant

from custom_components.predictive_heating.const import (
    DUTY_KH_PRIOR_K_PER_H,
    DUTY_SCALE,
    KH_PRIOR_LEGACY,
)
from custom_components.predictive_heating.models.identification import (
    EXCITATION_U_STD,
    EXCITATION_U_STD_DUTY,
    batch_fit_auto,
)

KA, KH_TRUE, KG = 0.02, 0.4, 0.0


def _duty_samples(u_noise: float, n=300, seed=3, t_out_amp=6.0):
    """A room held near 21 degC by a PI loop: duty = equilibrium + noise."""
    rng = np.random.default_rng(seed)
    temp, rows = 21.0, []
    for k in range(n):
        t_out = 10.0 + t_out_amp * np.sin(2 * np.pi * k / 48.0)
        u_eq = KA * (21.0 - t_out) / KH_TRUE
        u = float(np.clip(u_eq + 0.5 * (21.0 - temp) + u_noise * rng.standard_normal(), 0.0, 1.0))
        nxt = temp + KA * (t_out - temp) + KH_TRUE * u + KG
        rows.append([temp, t_out, 0.0, u, nxt, k % 24, None])
        temp = nxt
    return [tuple(r) for r in rows]


def test_duty_threshold_is_the_legacy_one_rescaled():
    assert DUTY_SCALE == 6.0
    assert EXCITATION_U_STD_DUTY == pytest.approx(EXCITATION_U_STD / 6.0)


def test_duty_zone_kh_prior_is_in_per_step_units():
    # Constant duty -> no excitation -> kh stays at the prior: 0.5 K/h * 0.5 h.
    samples = [
        (20.0 + 0.01 * (k % 3), 5.0, 0.0, 0.5, 20.0, k % 24, None) for k in range(80)
    ]
    fit = batch_fit_auto(samples, step_minutes=30.0, duty_input=True)
    assert fit.kh == pytest.approx(DUTY_KH_PRIOR_K_PER_H * 0.5)
    fit_60 = batch_fit_auto(samples, step_minutes=60.0, duty_input=True)
    assert fit_60.kh == pytest.approx(DUTY_KH_PRIOR_K_PER_H)
    # Legacy zones keep the original prior.
    assert batch_fit_auto(samples, step_minutes=30.0).kh == pytest.approx(0.20)


def test_kh_is_fitted_from_duty_in_a_stable_regime():
    samples = _duty_samples(u_noise=0.15)
    indoor = np.array([s[0] for s in samples])
    assert np.ptp(indoor) < 2.0  # the room is held near its setpoint
    duty = batch_fit_auto(samples, duty_input=True)
    assert abs(duty.kh - KH_TRUE) < 0.1
    # Without the duty scaling the same data leaves kh at its legacy prior.
    assert batch_fit_auto(samples).kh == pytest.approx(0.20)


def test_small_duty_variation_counts_as_excitation_for_duty_zones():
    # std(u) ~ 0.05: below the legacy 0.15 but above 0.15 / 6.
    samples = _duty_samples(u_noise=0.05)
    u = np.array([s[3] for s in samples])
    assert EXCITATION_U_STD_DUTY < np.std(u) < 1.0
    assert batch_fit_auto(samples, duty_input=True).kh != pytest.approx(0.25)


async def test_energy_weight_is_scaled_for_duty_zones_only(
    recorder_mock, enable_custom_integrations, hass: HomeAssistant
):
    """u_max is 1 for duty zones (about 6 for the proxy): the price term is scaled."""
    from custom_components.predictive_heating import coordinator as coord_mod

    from .test_rich_inputs import RICH_ZONE, _entry, _set_states, _setup, _zone

    seen: dict[str, list] = {"duty": [], "kh": []}
    real = coord_mod.mpc.solve

    def spy(*args, **kwargs):
        seen["duty"].append(kwargs["w_energy"])
        seen["kh"].append(kwargs["model"].kh)
        return real(*args, **kwargs)

    _set_states(hass)
    with patch.object(coord_mod.mpc, "solve", spy):
        coordinator = await _setup(hass, _entry(_zone(**RICH_ZONE)))
        base = coordinator._weights()[1]
    assert seen["duty"] and seen["duty"][0] == pytest.approx(
        base * seen["kh"][0] / KH_PRIOR_LEGACY
    )