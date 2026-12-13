"""Parameter identification for the 3R2C thermal model (difference form).

The single entry point is :func:`batch_fit_auto`, which adaptively identifies
a two-node model using data-informed priors and excitation-aware column
selection. An optional ventilation supply temperature (sample field 7) adds a
``k_vent * (T_vent - T_indoor)`` disturbance term; it is only kept when the data
is excited and the term improves a held-out tail of the window.
"""

from __future__ import annotations

import numpy as np

from ..const import (
    DUTY_HOLDOUT_FRACTION,
    DUTY_HOLDOUT_HORIZON_H,
    DUTY_KH_MAX_FACTOR,
    DUTY_KH_MIN_FRACTION,
    DUTY_KH_PRIOR_K_PER_H,
    DUTY_SCALE,
    N_HOURS,
    N_PARAMS_3R2C,
    VENT_EXCITATION_STD,
    VENT_HOLDOUT_FRACTION,
    VENT_HOLDOUT_IMPROVEMENT,
    VENT_LOWER,
    VENT_MIN_SAMPLES,
    VENT_PRIOR,
    VENT_UPPER,
)
from .rc_model_3r2c import RCModel3R2C

# Below this standard deviation of the heating proxy ``u`` (deg C) we consider the
# data un-excited for heating and refuse to identify ``kh`` (hold it at the prior).
EXCITATION_U_STD = 0.15
# Same threshold for duty zones, where u is 0..1 instead of ~0..6 K.
EXCITATION_U_STD_DUTY = EXCITATION_U_STD / DUTY_SCALE

# Below this standard deviation of the solar proxy (0..1) the data carries no usable
# solar variation, so ``ks`` is not identifiable. In that case we hold ``ks`` at the
# **prior** (not zero), so the model still has a reasonable solar estimate on
# low-variance training windows (e.g. an overcast summer week).
EXCITATION_SOL_STD = 0.05

# Huber threshold (deg C) for robust IRLS residual weighting.
HUBER_DELTA = 0.4

# Phi columns 0..5 map onto parameter indices 0..4 and 6 (k_wa is derived, not
# fitted, so column 5 is the ventilation term and parameter 5 is skipped).
COL_TO_PARAM = (0, 1, 2, 3, 4, 6)


def _weighted_ridge(
    phi: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float, prior: np.ndarray
) -> np.ndarray:
    """Solve a weighted ridge regression that shrinks toward ``prior``."""
    wphi = phi * w[:, None]
    reg = ridge * np.eye(phi.shape[1])
    amat = phi.T @ wphi + reg
    bvec = phi.T @ (w * y) + ridge * prior
    try:
        return np.linalg.solve(amat, bvec)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(amat, bvec, rcond=None)
        return theta


# ---------------------------------------------------------------------------
# 3R2C (two-node) identification
# ---------------------------------------------------------------------------
# Bounds for the 7-parameter 3R2C model.
PARAM_LOWER_3R2C = np.array([0.005, 0.0, 0.0, -2.0, 0.001, 0.001, VENT_LOWER], dtype=float)
PARAM_UPPER_3R2C = np.array([0.50, 2.0, 1.0, 4.0, 0.50, 0.50, VENT_UPPER], dtype=float)

# Default wall-to-air heat-capacity ratio (C_w / C_a).  k_wa = k_aw / C_RATIO.
# Heavier slabs -> larger ratio; 4.0 is reasonable for a concrete floor.
C_RATIO_3R2C = 4.0


def vent_effects(samples: list[tuple]) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Return ``(T_vent - T_indoor, valid_mask)`` for samples with a vent value."""
    effects = np.zeros(len(samples), dtype=float)
    valid = np.zeros(len(samples), dtype=bool)
    for index, sample in enumerate(samples):
        if len(sample) <= 6 or sample[6] is None:
            continue
        try:
            value = float(sample[6])
        except (TypeError, ValueError):
            continue
        if -50.0 < value < 60.0:
            effects[index] = value - float(sample[0])
            valid[index] = True
    if not valid.any():
        return None, None
    return effects, valid


def _forward_filter_tw(
    samples: list[tuple], k_wa: float = 0.02
) -> np.ndarray:
    """Forward-filter an estimate of the wall temperature from data.

    Returns an array of T_w values aligned with the start of each sample
    transition.  T_w is updated as::

        T_w[k+1] = T_w[k] + k_wa * (T_a[k] - T_w[k])
    """
    n = len(samples)
    tw = np.empty(n + 1, dtype=float)
    if n == 0:
        return tw
    tw[0] = samples[0][0]
    for i in range(n):
        ta = samples[i][0]
        tw[i + 1] = tw[i] + k_wa * (ta - tw[i])
    return tw


def _rollout_rmse(
    samples: list[tuple], theta: np.ndarray, step_minutes: float, starts: list[int],
    horizon: int,
) -> float:
    """RMSE of multi-step open-loop rollouts started at ``starts``."""
    model = RCModel3R2C(params=theta, step_minutes=step_minutes)
    tw = _forward_filter_tw(samples, k_wa=float(theta[5]))
    n = len(samples)
    errs: list[float] = []
    for i in starts:
        j = min(n, i + horizon)
        if j - i < 2:
            continue
        seg = samples[i:j]
        sim = model.simulate(
            float(seg[0][0]),
            np.array([s[1] for s in seg], dtype=float),
            np.array([s[2] for s in seg], dtype=float),
            np.array([s[3] for s in seg], dtype=float),
            start_hour=int(seg[0][5]) if len(seg[0]) >= 6 else 0,
            tw0=float(tw[i]),
        )
        actual = np.array([s[0] for s in seg[1:]] + [seg[-1][4]], dtype=float)
        errs.extend((sim[1:] - actual).tolist())
    if not errs:
        return float("inf")
    return float(np.sqrt(np.mean(np.square(errs))))


def _holdout_improves(
    samples: list[tuple], theta_fit: np.ndarray, theta_prior: np.ndarray,
    step_minutes: float, first: int | None = None,
) -> bool:
    """True if ``theta_fit`` rolls out the held-out tail better than ``theta_prior``.

    ``first`` is the index where the held-out part starts (the fits must not
    have seen samples from there on); default: the last DUTY_HOLDOUT_FRACTION.
    """
    n = len(samples)
    horizon = max(4, int(round(DUTY_HOLDOUT_HORIZON_H * 60.0 / step_minutes)))
    if first is None:
        tail = max(horizon, int(n * DUTY_HOLDOUT_FRACTION))
        first = max(0, n - tail)
    stride = max(1, horizon // 4)
    starts = list(range(first, max(first + 1, n - 1), stride))
    fit = _rollout_rmse(samples, theta_fit, step_minutes, starts, horizon)
    prior = _rollout_rmse(samples, theta_prior, step_minutes, starts, horizon)
    return fit < prior


# ---------------------------------------------------------------------------
# Auto (adaptive) identification
# ---------------------------------------------------------------------------

def _compute_effective_ka(
    indoor: np.ndarray, t_out: np.ndarray, step_minutes: float = 30.0
) -> float:
    """Compute effective outdoor coupling ka from the data's attenuation ratio.

    For a first-order thermal system driven by diurnal outdoor temperature
    variation, the indoor temperature attenuates the outdoor signal by::

        A = indoor_std / outdoor_std

    where τ is the building time constant and T = 24 h is the diurnal period.
    Solving for τ gives::

        τ = T / (2π) * sqrt(1/A² - 1)   (hours)

    then ka = step_hours / τ.
    """
    indoor_std = float(np.std(indoor))
    t_out_std = float(np.std(t_out))

    if t_out_std < 0.1 or indoor_std < 0.01:
        return 0.02

    A = indoor_std / t_out_std
    if A >= 0.99:
        return 0.30

    T_hours = 24.0
    tau_hours = T_hours / (2.0 * np.pi) * np.sqrt(max(0.0, 1.0 / (A * A) - 1.0))
    ka = step_minutes / (60.0 * tau_hours)
    return float(np.clip(ka, 0.005, 0.50))


def _analyze_excitation(
    indoor: np.ndarray, t_out: np.ndarray, sol: np.ndarray, u: np.ndarray
) -> dict:
    """Analyse buffer data and return excitation metrics."""
    indoor_range = float(np.ptp(indoor))
    indoor_std = float(np.std(indoor))
    t_out_std = float(np.std(t_out))
    coupling_ratio = indoor_std / max(t_out_std, 0.1)
    return {
        "indoor_range": indoor_range,
        "indoor_std": indoor_std,
        "t_out_std": t_out_std,
        "coupling_ratio": coupling_ratio,
    }


_EXCITATION_INDOOR_RANGE_STABLE = 0.5
_EXCITATION_INDOOR_RANGE_MODERATE = 1.5
_EXCITATION_COUPLING_STABLE = 0.10
_EXCITATION_COUPLING_MODERATE = 0.25


def batch_fit_auto(
    samples: list[tuple],
    step_minutes: float = 30.0,
    ridge: float = 1e-2,
    irls_iters: int = 5,
    duty_input: bool = False,
    _kh_mode: str | None = None,
) -> RCModel3R2C:
    """Adaptive 3R2C identification with data-informed priors and column selection.

    The routine analyses the buffer data and picks an identification strategy
    that matches the room's excitation level:

    * **Stable** (indoor range < 0.5 °C or coupling ratio < 0.10):
      Only ``kg`` and the hourly bias are fitted.  ``ka``, ``k_aw`` and
      ``k_wa`` are set from the data-derived attenuation estimate.
    * **Moderate** (indoor range < 1.5 °C or coupling ratio < 0.25):
      ``ka`` and ``kg`` are fitted with data-informed priors.  Wall params
      (k_aw, k_wa) are held at priors derived from ka.
    * **Well-excited** (otherwise): Full fit with excitation guards
      for ks, kh.

    ``duty_input`` marks a measured heat input in 0..1 (instead of the ~0..6 K
    setpoint proxy): the ``kh`` prior and the excitation threshold are scaled
    accordingly, and ``kh`` is also fitted in the stable/moderate regimes when
    the duty varies enough -- a room under a PI-held setpoint barely moves, but
    the duty still carries the information.

    The optional ventilation term is added when the buffer carries it, has
    enough variation, and improves a held-out tail of the window.

    Returns an :class:`RCModel3R2C` with ``model_type="auto"``.
    """
    from .rc_model_3r2c import DEFAULT_PARAMS_3R2C

    prior = DEFAULT_PARAMS_3R2C.copy()
    if duty_input:
        prior[2] = DUTY_KH_PRIOR_K_PER_H * step_minutes / 60.0
    n_params = N_PARAMS_3R2C

    if len(samples) < n_params + 1:
        return RCModel3R2C(
            params=prior.copy(), rmse=None, n_samples=len(samples),
            step_minutes=step_minutes, model_type="auto",
        )

    # ---- Step 1: data analysis ----
    indoor = np.array([s[0] for s in samples], dtype=float)
    t_out = np.array([s[1] for s in samples], dtype=float)
    sol = np.array([s[2] for s in samples], dtype=float)
    u = np.array([s[3] for s in samples], dtype=float)
    y = np.array([samples[i][4] - indoor[i] for i in range(len(samples))], dtype=float)

    analysis = _analyze_excitation(indoor, t_out, sol, u)
    ka_eff = _compute_effective_ka(indoor, t_out, step_minutes)
    kg_eff = ka_eff * float(np.mean(indoor - t_out))
    kg_eff = float(np.clip(kg_eff, -2.0, 4.0))

    # Adaptive priors from data characteristics.
    adaptive_prior = np.array([
        ka_eff,              # ka: from attenuation
        0.15,                # ks: moderate solar gain
        prior[2],            # kh: heating effectiveness (rescaled for duty input)
        kg_eff,              # kg: steady-state offset
        ka_eff * 3.0,        # k_aw: wall coupling proportional to ka
        ka_eff * 0.75,       # k_wa: k_aw / C_ratio
        VENT_PRIOR,          # k_vent: no effect unless identified
    ], dtype=float)
    adaptive_prior = np.clip(adaptive_prior, PARAM_LOWER_3R2C, PARAM_UPPER_3R2C)

    # Optional ventilation regressor.
    vent_effect, vent_valid = vent_effects(samples)
    vent_available = False
    if vent_effect is not None and vent_valid is not None:
        valid_effect = vent_effect[vent_valid]
        vent_available = (
            len(valid_effect) >= VENT_MIN_SAMPLES
            and float(np.std(valid_effect)) >= VENT_EXCITATION_STD
        )

    # Determine excitation regime and select columns to fit.
    is_stable = (
        analysis["indoor_range"] < _EXCITATION_INDOOR_RANGE_STABLE
        or analysis["coupling_ratio"] < _EXCITATION_COUPLING_STABLE
    )
    is_moderate = not is_stable and (
        analysis["indoor_range"] < _EXCITATION_INDOOR_RANGE_MODERATE
        or analysis["coupling_ratio"] < _EXCITATION_COUPLING_MODERATE
    )

    u_std = float(np.std(u))
    u_threshold = EXCITATION_U_STD_DUTY if duty_input else EXCITATION_U_STD
    if is_stable:
        fit_cols = [3]
        ridge_actual = ridge * 10.0
        n_iterations = 1
    elif is_moderate:
        fit_cols = [0, 3]
        ridge_actual = ridge * 3.0
        n_iterations = 2
    else:
        fit_cols = [0, 3, 4]
        if float(np.std(sol)) >= EXCITATION_SOL_STD:
            fit_cols.append(1)
        if u_std >= u_threshold:
            fit_cols.append(2)
        ridge_actual = ridge
        n_iterations = 3
    if duty_input and u_std >= u_threshold:
        # A measured duty carries kh information even when the room is held
        # nearly constant by the thermostat's own loop. ka is fitted along in
        # the stable regime: the duty compensates the outdoor coupling, so kh
        # alone would be confounded with an unfitted ka.
        fit_cols.append(2)
        if is_stable:
            fit_cols.append(0)
    if vent_available:
        fit_cols.append(5)
    fit_cols = sorted(set(fit_cols))

    def _fit(cols: list[int]) -> np.ndarray:
        """Iterative two-step identification for the given regressor columns."""
        theta = adaptive_prior.copy()
        tw = _forward_filter_tw(samples, k_wa=theta[5])

        for iteration in range(n_iterations):
            phi = np.zeros((len(samples), 6), dtype=float)
            phi[:, 0] = t_out - indoor
            phi[:, 1] = sol
            phi[:, 2] = u
            phi[:, 3] = 1.0
            phi[:, 4] = tw[:len(samples)] - indoor
            if vent_available and vent_effect is not None:
                phi[:, 5] = vent_effect

            # Adjust target for params NOT being fitted (each column maps to a param).
            y_adj = y.copy()
            for col in range(phi.shape[1]):
                if col not in cols:
                    y_adj -= adaptive_prior[COL_TO_PARAM[col]] * phi[:, col]

            phi_sub = phi[:, cols]
            prior_sub = np.array(
                [adaptive_prior[COL_TO_PARAM[col]] for col in cols], dtype=float
            )

            w = np.ones(len(y_adj), dtype=float)
            theta_sub = prior_sub.copy()
            for _ in range(max(1, irls_iters)):
                theta_sub = _weighted_ridge(phi_sub, y_adj, w, ridge_actual, prior_sub)
                resid = y_adj - phi_sub @ theta_sub
                scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-6
                delta = max(HUBER_DELTA, scale)
                a = np.abs(resid)
                w = np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-9))

            for i, col in enumerate(cols):
                theta[COL_TO_PARAM[col]] = theta_sub[i]

            theta[5] = float(np.clip(theta[4] / C_RATIO_3R2C, 0.001, 0.50))

            if iteration < n_iterations - 1:
                tw = _forward_filter_tw(samples, k_wa=theta[5])

        return np.clip(theta, PARAM_LOWER_3R2C, PARAM_UPPER_3R2C)

    theta = _fit(fit_cols)

    # A fitted duty gain must be plausible AND help a rollout of data the fit
    # never saw (fit on the first 70 % by time, evaluate on the last 30 %);
    # otherwise refit without it so kh stays at the prior (closed-loop data can
    # make kh collapse to ~0 while kg soaks up the heating, or inflate it when
    # the actuator lags). An accepted kh is capped at DUTY_KH_MAX_FACTOR x prior.
    # ``_kh_mode`` is internal: "free" / "prior" skip the gate (used for the
    # train-only fits of the hold-out itself).
    if duty_input and 2 in fit_cols and _kh_mode != "free":
        kh_prior = float(adaptive_prior[2])
        ok = _kh_mode is None and theta[2] >= DUTY_KH_MIN_FRACTION * kh_prior
        if ok:
            split = int(len(samples) * (1.0 - DUTY_HOLDOUT_FRACTION))
            ok = split >= n_params + 1 and len(samples) - split >= 4
            if ok:
                train = samples[:split]
                th_free = batch_fit_auto(
                    train, step_minutes, ridge, irls_iters, True, _kh_mode="free"
                ).params
                th_prior = batch_fit_auto(
                    train, step_minutes, ridge, irls_iters, True, _kh_mode="prior"
                ).params
                ok = _holdout_improves(
                    samples, th_free, th_prior, step_minutes, first=split
                )
        if ok:
            kh_cap = DUTY_KH_MAX_FACTOR * kh_prior
            if theta[2] > kh_cap:
                # Refit the other terms around a kh pinned at the cap, so kg
                # does not keep compensating for the clipped heating gain.
                adaptive_prior[2] = kh_cap
                theta = _fit([c for c in fit_cols if c != 2])
                theta[2] = kh_cap
        else:
            theta = _fit([c for c in fit_cols if c != 2])
            theta[2] = kh_prior

    tw_final = _forward_filter_tw(samples, k_wa=theta[5])
    tw_last = float(tw_final[-1])

    phi_final = np.zeros((len(samples), 6), dtype=float)
    phi_final[:, 0] = t_out - indoor
    phi_final[:, 1] = sol
    phi_final[:, 2] = u
    phi_final[:, 3] = 1.0
    phi_final[:, 4] = tw_final[:len(samples)] - indoor
    if vent_available and vent_effect is not None:
        phi_final[:, 5] = vent_effect

    # Hold-out check: keep the ventilation term only if it helps out of sample.
    if vent_available and theta[6] != 0.0:
        holdout = int(len(samples) * VENT_HOLDOUT_FRACTION)
        if holdout >= 24:
            sl = slice(len(samples) - holdout, None)
            theta_cols = theta[list(COL_TO_PARAM)]
            with_vent = y[sl] - phi_final[sl] @ theta_cols
            without_vent = with_vent + theta[6] * phi_final[sl, 5]
            rmse_with = float(np.sqrt(np.mean(with_vent ** 2)))
            rmse_without = float(np.sqrt(np.mean(without_vent ** 2)))
            if rmse_with > rmse_without * (1.0 - VENT_HOLDOUT_IMPROVEMENT):
                theta[6] = 0.0

    theta_cols = theta[list(COL_TO_PARAM)]
    resids = y - phi_final @ theta_cols
    rmse = float(np.sqrt(np.mean(resids ** 2))) if len(resids) else None

    # Hourly bias from per-hour median residuals.
    hourly_residuals: list[list[float]] = [[] for _ in range(N_HOURS)]
    for i in range(len(samples)):
        hour = int(samples[i][5]) if len(samples[i]) >= 6 else 0
        if 0 <= hour < N_HOURS:
            hourly_residuals[hour].append(float(resids[i]))
    hourly_bias = np.zeros(N_HOURS, dtype=float)
    for h in range(N_HOURS):
        if hourly_residuals[h]:
            hourly_bias[h] = float(np.median(hourly_residuals[h]))

    return RCModel3R2C(
        params=theta,
        rmse=rmse,
        n_samples=len(samples),
        step_minutes=step_minutes,
        model_type="auto",
        hourly_bias=hourly_bias,
        tw=tw_last,
    )
