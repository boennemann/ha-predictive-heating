"""Constants for the Predictive Floor Heating integration."""

from __future__ import annotations

from datetime import timedelta

DOMAIN = "predictive_heating"
PLATFORMS = ["sensor", "binary_sensor", "switch", "number", "select", "button"]

# Limits
MAX_ZONES = 16

# Config keys -- global
CONF_WEATHER_ENTITY = "weather_entity"
CONF_UPDATE_INTERVAL = "update_interval_minutes"
CONF_HORIZON_HOURS = "horizon_hours"
CONF_STEP_MINUTES = "step_minutes"
CONF_MODE = "mode"
CONF_PRICE_ENTITY = "price_entity"
CONF_CO2_ENTITY = "co2_entity"
CONF_CO2_OPTIMIZE = "co2_optimize"
CONF_PRICE_OPTIMIZE = "price_optimize"
CONF_MODEL_TYPE = "model_type"
CONF_ZONES = "zones"

# Config keys -- per zone
CONF_ZONE_ID = "zone_id"
CONF_CLIMATE_ENTITY = "climate_entity"
CONF_TEMP_SENSOR = "temp_sensor"
CONF_OUTDOOR_SENSOR = "outdoor_sensor"
CONF_IRRADIANCE_SENSOR = "irradiance_sensor"
CONF_COMFORT_MIN = "comfort_min"
CONF_COMFORT_MAX = "comfort_max"
CONF_COMFORT_TARGET = "comfort_target"
CONF_ZONE_MODE = "zone_mode"
CONF_ZONE_ENABLED = "enabled"
# Explicit opt-in: a zone with a measured heat input may write setpoints on its own.
CONF_ALLOW_AUTONOMOUS_WRITES = "allow_autonomous_writes"
# Per-zone "rich inputs" (all optional).
CONF_SOLAR_FORECAST_ENTITIES = "solar_forecast_entities"
CONF_SOLAR_SCALE_W = "solar_scale_w"
CONF_HEAT_INPUT_ENTITY = "heat_input_entity"
CONF_HEAT_INPUT_ATTRIBUTE = "heat_input_attribute"
CONF_SETPOINT_LOOKAHEAD_MINUTES = "setpoint_lookahead_minutes"
# Optional global inputs (house-level, not per zone).
CONF_VENTILATION_SENSOR = "ventilation_sensor"
CONF_WINDOW_SENSORS = "window_sensors"
CONF_FLOW_TEMP_SENSOR = "flow_temp_sensor"
CONF_FLOW_TEMP_REFERENCE_DELTA = "flow_temp_reference_delta"

DEFAULT_SOLAR_SCALE_W = 10000.0
DEFAULT_SETPOINT_LOOKAHEAD_MINUTES = 60
DEFAULT_FLOW_TEMP_REFERENCE_DELTA = 10.0
# Upper bound of the heat input for zones with a measured duty (0..1).
DUTY_U_MAX = 1.0
# The legacy proxy u = setpoint - indoor spans roughly 0..6 K, a duty 0..1. The
# duty-zone excitation threshold and energy weight are scaled by this ratio so
# they stay comparable to the legacy values.
LEGACY_U_MAX = 6.0
DUTY_SCALE = LEGACY_U_MAX / DUTY_U_MAX
# kh prior for duty zones: room warming per hour at 100 % duty (K/h). An
# assumption (typical underfloor heating, well-insulated room); converted to
# per-step units with the step length. The batch fit corrects it from data.
DUTY_KH_PRIOR_K_PER_H = 0.5
# A fitted duty kh below this fraction of the prior is rejected (closed-loop data
# can drive it to ~0); it must also improve a held-out multi-step rollout.
DUTY_KH_MIN_FRACTION = 0.3
DUTY_HOLDOUT_FRACTION = 0.3
DUTY_KH_MAX_FACTOR = 2.0  # an accepted fitted kh is capped at this multiple of the prior
DUTY_HOLDOUT_HORIZON_H = 12.0
# kh of the legacy proxy model (per step); duty-zone energy weight is scaled by
# kh_model / KH_PRIOR_LEGACY so a kelvin costs the same in both zone kinds.
KH_PRIOR_LEGACY = 0.20
# Heating-curve fit (flow temperature vs outdoor temperature).
FLOW_CURVE_MIN_POINTS = 24
FLOW_CURVE_MIN_DUTY = 0.2
# Lower bound of the flow-based input limit and maximum age of a stored flow reading.
FLOW_U_MAX_FLOOR = 0.25
FLOW_MAX_AGE_MIN = 30
# Plausible flow temperature band (deg C).
FLOW_TEMP_MIN = 0.0
FLOW_TEMP_MAX = 95.0

# Modes (global optimization profile)
MODE_COMFORT = "comfort"
MODE_BALANCED = "balanced"
MODE_ECO = "eco"
MODE_PRICE = "price"
MODES = [MODE_COMFORT, MODE_BALANCED, MODE_ECO, MODE_PRICE]

# Per-zone control mode
ZONE_MODE_AUTO = "auto"
ZONE_MODE_ADVISORY = "advisory"
ZONE_MODES = [ZONE_MODE_AUTO, ZONE_MODE_ADVISORY]

# Defaults
DEFAULT_UPDATE_INTERVAL = 15  # minutes
DEFAULT_HORIZON_HOURS = 24
DEFAULT_STEP_MINUTES = 30
DEFAULT_MODE = MODE_BALANCED
DEFAULT_COMFORT_MIN = 19.0
DEFAULT_COMFORT_MAX = 23.0
DEFAULT_COMFORT_TARGET = 21.0
DEFAULT_PRICE_OPTIMIZE = False
DEFAULT_CO2_OPTIMIZE = False
MODEL_AUTO = "auto"

# Plausible indoor/setpoint temperature band (deg C). Readings outside this range
# are treated as sensor faults (e.g. the 327.67 C sentinel some ESPHome/Wavin
# sensors emit) and ignored so they never poison learning or control.
PLAUSIBLE_TEMP_MIN = -10.0
PLAUSIBLE_TEMP_MAX = 50.0

# Maximum change (deg C) between two consecutive accepted indoor readings. A
# larger one-step jump is treated as a sensor glitch (e.g. a sample reading 0)
# and ignored, so a single bad value can never enter learning or control.
MAX_SAMPLE_JUMP = 5.0

# Control behaviour
SETPOINT_DEADBAND = 0.2  # deg C; only write if change exceeds this
# Actuators may quantise a written setpoint more coarsely than their reported
# ``target_temp_step`` (the Wavin Sentio advertises 0.1 C but floors to 0.5 C).
# Before the coarse grid is learned, a write that lands on a coarser grid is
# still ours: the flooring error can be just under half a coarse step.
SETPOINT_COARSE_TOLERANCE = 0.55  # deg C
# Once the grid is learned our writes are exact, so only a real change is larger.
SETPOINT_READBACK_TOLERANCE = 0.1  # deg C
# A mismatch right after a write is treated as the device settling, not a user.
SETPOINT_SETTLE = timedelta(minutes=5)
MANUAL_OVERRIDE_HOLD = timedelta(hours=2)  # back off autonomous control after manual change
# Coasting: only drop the recommendation to comfort_min when the whole free-float
# horizon stays this far above the comfort maximum. Prevents churn between
# comfort_min and the target when the authority decision wobbles.
COAST_HYSTERESIS = 0.3  # deg C

# Objective weights per mode: (w_comfort, w_energy)
MODE_WEIGHTS = {
    MODE_COMFORT: (10.0, 0.1),
    MODE_BALANCED: (3.0, 1.0),
    MODE_ECO: (1.0, 3.0),
    MODE_PRICE: (1.0, 6.0),
}

# Model fit quality: RMSE (deg C) below which autonomous control is allowed
FIT_RMSE_AUTONOMY_THRESHOLD = 1.0

# Rolling buffer + periodic batch re-identification.
# We forecast and control from a STABLE, periodically re-fitted robust batch model
# rather than from the fast online RLS estimator. The online RLS minimises one-step
# error and -- being weakly regularised -- drifts into parameter combinations that
# are fine one-step but explode in the multi-step open-loop rollout the MPC depends
# on (validated on a year of data: 24 h open-loop RMSE ~17 C for online RLS vs
# ~1 C for periodic batch refit + offset-free bias). The buffer keeps the most
# recent few weeks of accepted transitions; we re-fit on a slow cadence. These are
# generic robustness/compute choices, not building-specific tuning -- the buffer
# length only needs to span enough seasons-worth of excitation, and validation
# showed accuracy is insensitive to it (10..60 days all work).
BUFFER_DAYS = 45
REFIT_INTERVAL_HOURS = 6
# Need at least this many accepted transitions before the first batch refit.
MIN_REFIT_SAMPLES = 48
# An observation older than this many cycle lengths (max of control step and
# update interval) is stale after skipped samples and is never paired with the
# current one (neither for buffer rows nor for residual checks).
STALE_OBS_FACTOR = 1.5

# CO2 optimisation: scale factor converting CO2 intensity to an equivalent
# price multiplier. At CO2_SCALE=1.0 and BASELINE=200 g/kWh, a reading of
# 200 g/kWh leaves the price unchanged; 400 g/kWh doubles the effective cost.
CO2_SCALE = 0.5
CO2_BASELINE = 200.0  # g/kWh

# Disturbance / outlier rejection (windows, doors, sporadic transients)
#
# Graduated innovation gating replaces the old binary accept/reject for the
# online RLS estimator. Three zones:
#   |residual| <= GRADUATED_THRESHOLD_LOW  -> full update
#   GRADUATED_THRESHOLD_LOW < |residual| <= GRADUATED_THRESHOLD_HIGH
#                                         -> discounted update (linear taper)
#   |residual| > GRADUATED_THRESHOLD_HIGH -> rejected UNLESS sustained
# A sustained error (GRADUATED_SUSTAINED_COUNT of last GRADUATED_WINDOW
# samples exceed GRADUATED_THRESHOLD_HIGH) indicates a genuine regime change
# (e.g. a seasonal outdoor shift) and is accepted (heavily discounted).
GRADUATED_THRESHOLD_LOW = 0.5  # deg C; above this, discount the RLS update
GRADUATED_THRESHOLD_HIGH = 1.5  # deg C; above this, require sustained evidence
GRADUATED_SUSTAINED_COUNT = 3  # how many samples in window must exceed HIGH
GRADUATED_WINDOW = 5  # rolling window length for sustained check
# Legacy binary-gate thresholds (kept for disturbance detection and reference).
OUTLIER_SIGMA = 4.0  # reject if |residual| > OUTLIER_SIGMA * robust scale
OUTLIER_ABS_CAP = 1.5  # deg C; also reject if |residual| exceeds this absolute cap
# A window/door disturbance is flagged when the measured temperature change falls
# far *below* what the model expected (room cooling abnormally fast).
DISTURBANCE_DROP_SIGMA = 4.0
DISTURBANCE_DROP_MIN = 0.5  # deg C; minimum drop-below-prediction to flag
# Once a disturbance is flagged we freeze learning and hold the last good setpoint
# for at least this long, or until the temperature recovers.
DISTURBANCE_HOLD = timedelta(minutes=60)
# Optional window/door contacts (per zone). While one is open the zone neither
# learns nor writes a setpoint; after the last one closes, learning stays frozen
# this long while the room air recovers from the surfaces (control resumes at
# once).
WINDOW_RECOVERY_HOLD = timedelta(minutes=60)
# A contact that was open before a dropout (unavailable/unknown) is not
# believed when it reads "closed" within this time of coming back. Contacts
# behind a bridge can report a false "closed" after the bridge restarts, until
# their next telegram; a setpoint written in that gap would stay on the
# thermostat for the rest of the night. A closing at any other time counts at
# once.
WINDOW_RETURN_SETTLE = timedelta(minutes=30)

# Number of parameters in the 3R2C two-node model.
# [ka, ks, kh, kg, k_aw, k_wa, k_vent]
N_PARAMS_3R2C = 7

# Optional ventilation input (supply/inlet air, e.g. after a Nilan heater).
# Airflow is unknown, so k_vent is an empirical disturbance gain, never an
# energy measurement; it is fitted only when the sensor is configured and the
# data is excited enough, and it is dropped when it does not improve a held-out
# tail of the training window.
VENT_EXCITATION_STD = 0.3  # deg C; std(T_vent - T_indoor) needed to fit it
VENT_MIN_SAMPLES = 48
VENT_PRIOR = 0.0
VENT_LOWER = -0.15
VENT_UPPER = 0.15
VENT_HOLDOUT_FRACTION = 0.2
VENT_HOLDOUT_IMPROVEMENT = 0.01  # relative RMSE gain required to keep the term

# Optional global outdoor sensor: how long the measured value anchors the weather
# forecast at t=0 before the forecast shape takes over again.
ANCHOR_HOURS = 3.0

# Hourly bias (time-varying internal gains schedule).
# Number of hours in a day for the per-hour bias array.
N_HOURS = 24
# EWMA learning rate for online per-hour bias updates. Each hour bucket gets
# ~2 updates/day at 30-min steps; alpha=0.1 gives ~10-update (~5 day) time constant.
HBIAS_ALPHA = 0.1

# Storage
STORAGE_VERSION = 1
STORAGE_KEY = "predictive_heating_models"

# Dispatcher signal
SIGNAL_UPDATE = "predictive_heating_update"
