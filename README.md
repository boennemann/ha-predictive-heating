# Predictive Floor Heating (HeatPilot)

A Home Assistant custom integration (HACS-compatible) that adds a **predictive
control layer** on top of your existing water/underfloor-heating thermostats
(e.g. Wavin Sentio via ESPHome). It learns each room's thermal behaviour and uses
**weather + (optional) energy-price forecasts** to adjust setpoints for a more
**stable and cheaper** heating performance — without you replacing anything.

It runs the learning and prediction **fully locally**. The only external input is
the weather forecast, which it reads from a Home Assistant weather entity (already
bound to your location). No cloud, no API keys.

## How it works

- **Grey-box RC thermal model** per zone — a physics-informed resistor/capacitor
  model of the room (cf. Bacher & Madsen 2011, *Identifying suitable models for the
  heat dynamics of buildings*). It is data-efficient and interpretable.
- **Online learning** with Recursive Least Squares, bootstrapped from your recorder
  history. The model keeps adapting over time.
- **Economic Model Predictive Control (MPC)** over a 12–24 h horizon. Each cycle it
  optimises the setpoint trajectory to keep the room inside your comfort band while
  exploiting free solar/outdoor heat and (optionally) shifting heating into cheaper /
  lower-CO₂ hours.
- **No-control-authority awareness**: when sun or mild weather already pushes the room
  above setpoint, it recognises it cannot cool the room and simply **coasts**, flagging
  this on a binary sensor instead of fighting physics.
- **Disturbance rejection**: sporadic events like an open window/door (the room cooling
  far faster than physics predicts) and sensor-fault spikes are detected and *excluded*
  from learning, so a transient never corrupts the model. While a disturbance is active
  the controller freezes learning and holds the last good setpoint until the room
  recovers (`binary_sensor.*_disturbance_detected`).

## Features

- Up to **16 zones/rooms**; unconfigured zones are ignored.
- Per zone you map: the **climate entity** (setpoint + temperature feedback), and
  optionally a separate temperature sensor, an outdoor-temperature sensor, and a solar
  irradiance sensor. **The irradiance sensor is optional** — provide one only if you
  have a real measurement in **W/m²** (device class `irradiance`, e.g. a weather
  station or Solcast; ~1000 W/m² ≈ full sun). If you leave it empty, the solar-gain
  term is estimated automatically from the weather entity's cloud cover and UV index,
  so most users do **not** need a separate sensor.
- **Autonomous with guardrails**: a master switch, per-zone comfort min/max, automatic
  back-off when you change a setpoint by hand, and an advisory mode that only
  *recommends* until the model has learned enough.
- Optional **price-aware** scheduling using any price sensor you already have
  (Nord Pool, Energi Data Service, Tibber, …).
- Optional **global inputs** in the main settings: a measured **outdoor
  temperature** sensor (used for learning and to anchor the weather forecast at
  the current reading) and a **ventilation supply/inlet temperature** sensor
  (e.g. from a Nilan after the heater). The ventilation term is a qualitative
  disturbance input: the airflow is unknown, so it is only fitted when the
  data is excited and it improves a held-out fit, and it is never used to
  compute energy.

## Entities

Per zone: `sensor.*_recommended_setpoint` (with `applied_setpoint`,
`setpoint_in_sync` and `override_remaining_min` attributes),
`sensor.*_predicted_temperature`, `sensor.*_estimated_heat_demand_reduction`,
diagnostic `sensor.*_model_fit_rmse` (with the learned `k_vent` attribute),
diagnostic `sensor.*_prediction_error` (actual minus predicted),
`binary_sensor.*_manual_override`, `binary_sensor.*_coasting_on_free_heat`,
`binary_sensor.*_disturbance_detected`, `binary_sensor.*_setpoint_in_sync`,
`switch.*_predictive_control`, `number.*_comfort_minimum/target/maximum`.

`estimated_heat_demand_reduction` is not the difference between the recommended
setpoint and your thermostat's setpoint. It estimates the reduction in **heat
demand** relative to a simple "hold the comfort target" baseline:

```
baseline = max(0, comfort_target - indoor)
saving   = max(0, baseline - planned_heat_demand)
```

It is therefore 0 whenever the room is at or above the target (the normal case in
a well-insulated house), even while the recommendation still moves. The
`baseline_heat_demand` and `planned_heat_demand` attributes show the calculation.
Existing installs keep the older `_estimated_setpoint_reduction` entity id; new
installs use `_estimated_heat_demand_reduction`.

The `predicted_temperature` sensor also exposes a `forecast` attribute with the full
predicted indoor-temperature trajectory over the horizon (for graphing with ApexCharts).

Global: `switch` master *Predictive control*, `select` *Optimization profile*
(comfort / balanced / eco / price), and `number` *All zones: comfort
minimum/target/maximum*. Changing a controller-wide comfort number pushes it to
every zone at once (like sync on a car aircon); you can still fine-tune an
individual zone afterwards with its own number entity. All comfort bounds,
per-zone enable, the optimization profile and the master switch are persisted
across Home Assistant restarts.

## Services

- `predictive_heating.train_now` — bootstrap/refresh the model from recorder history.
- `predictive_heating.reset_model` — discard a learned model.
- `predictive_heating.set_comfort_profile` — adjust a zone's comfort band at runtime.

## Rich inputs (optional)

Everything below is opt-in. With none of it configured the integration behaves exactly
as before. All options are in the options flow (zone fields on *Add zone*, flow
temperature under *Global settings*).

**Changing any of these inputs changes the meaning of the learned model's columns, so a
zone's learned model and buffer are cleared (logged at INFO) when its input signature
changes. Run `predictive_heating.train_now` afterwards to re-bootstrap from history.**

### Solar forecast entities (per zone)
`solar_forecast_entities` + `solar_scale_w`. Sensors whose state is the current solar
power and whose `forecast` (or `detailedForecast`) attribute is a list of timestamped
points, e.g. PVnode (`{"datetime", "watts"}`), Solcast (`{"period_start", "pv_estimate"}`),
forecast.solar. Time key: `datetime|period_start|start|time`; value: first numeric
non-time key. Several roofs are summed; `sol = sum / solar_scale_w`, clipped to 0..2
(default scale 10000 W; use `10` for kW sensors; the `sol_clipped` diagnostic turns true
when the clip bites, i.e. the scale is too small). Past points are used as interpolation
anchors. The *current* value of every entity is read from its own forecast series at
"now" (its state only if it has no series), so learning and forecast share one source.
**Use the `forecast` attribute only: Solcast's sensor state is a daily kWh total, not a
power.** If any configured entity cannot be read, that cycle's learning sample is skipped
(the forecast still uses the entities that are available).
**`train_now` / history bootstrap:** an entity that publishes a series live must also
have it in the recorder history. Solcast, for instance, keeps `detailedForecast` out of
the recorder; its history states then only carry the daily kWh total, which is not a
power. Bootstrap rows that need such an entity are skipped (and a warning names the
entity) rather than filled with that total; learning then continues live. Entities
without any series (plain power sensors) still use their numeric state.
Beyond the end of a series the forecast is 0 (night). If none of the entities has a
parsable series the weather proxy is used for the forecast.
Precedence: solar entities > irradiance sensor > weather proxy, for the current
observation, learning and `train_now` (recorder history of the entities). An irradiance
sensor has no forecast, so the weather proxy remains the forecast in that case. If
solar entities are configured but unreadable, that cycle's learning sample is skipped.

### Measured heat input (per zone)
`heat_input_entity` (sensor, or the climate entity itself) + optional
`heat_input_attribute` (e.g. `power_percent`). Values are normalised to a duty 0..1 with a
fixed scale per attribute: `power_percent` is 0..100, `on_percent` is 0..1 (so
`power_percent: 1.0` is 1 %, not 100 %). A sensor with unit `%` is percent; other
attributes/unit-less sensors are guessed (values above 1 are percent). Climate entities
without an attribute use `power_percent` (the applied value), then `on_percent`. The duty only counts while
the zone is heating (`hvac_mode` heat/auto/heat_cool and `hvac_action` not cooling; a
sensor takes the mode from the zone's climate entity), otherwise it is 0, so Versatile
Thermostat in `ac_mode` does not teach the model cooling as heating. The duty replaces
the `setpoint - indoor` proxy for learning,
disturbance residuals and `train_now`; the MPC bound becomes `u_max = 1`. Because the
duty is 0..1 instead of the ~0..6 K proxy, learning and planning are rescaled for these
zones: the `kh` prior is 0.5 K/h per full duty (an assumption, converted to per-step
units; the fit corrects it), the heating-excitation threshold is divided by 6, `kh` is
also fitted when the room is held steady but the duty varies, and the energy weight of
the mode is multiplied by 6 so prices keep their usual relative weight.

For such zones the thermostat (e.g. Versatile Thermostat with SmartPI) runs its own
control loop, so the recommended setpoint is the *maximum* planned room temperature over
the next `setpoint_lookahead_minutes` (default 60), clamped to the comfort band. While the
plan heats (first planned duty > 10 % of its limit) it is rounded **up** to the thermostat
step and, if the plan reaches the comfort target within the horizon, never below the
target; while idle it is rounded **down**. A plan that merely falls from an above-target
room temperature is not followed up (no ratcheting). A new value must differ by at least
one step for two consecutive cycles to be written, unless the plan switches between
heating and idle. Coasting still returns the comfort minimum. The "estimated heat-demand
reduction" sensor is not computed for these zones (a duty is not a temperature offset).

### Window contacts (per zone)
`window_sensors`: one or more contact sensors (binary sensors, `on` = open) of the
room's windows and doors to the outside. The built-in disturbance detection only sees a
sudden temperature drop; a window that is tilted for hours cools the room slowly, never
trips it, and its rows would be learned as the building's normal heat loss.

- **While a contact is open** the zone writes no setpoint (the recommendation is what the
  thermostat had with the windows closed; after a restart with an open window, what it
  reports now) and learns nothing. Setpoint changes are not
  read as manual in that time: a thermostat put into its own window-open mode reports a
  frost setpoint (a Bosch BTH-RM230Z: 8 °C) and its old one again afterwards. A setpoint
  that is still different once the windows are closed starts the manual-override hold then.
- **When the last one closes** control resumes at once with a fresh plan; learning stays
  paused for another 60 minutes while the room air recovers from the surfaces.
- **A "closed" right after a dropout is not believed.** A contact that was open before it
  went `unavailable`/`unknown` and reads closed within 30 minutes of coming back stays
  open for that time. Contacts behind a bridge can report a false "closed" after the
  bridge restarts, until their next telegram, and a setpoint written in that gap would
  stay on the thermostat for the rest of the night. (Not covered: Home Assistant itself
  restarting during such a false "closed"; what the contact read before is then unknown.)
- `binary_sensor.*_disturbance_detected` is on during both phases; its `cause`
  attribute is `window` (or `temperature_drop` for the built-in detection) and
  `window_open` shows the contacts' state.
- `unavailable`/`unknown` keeps a contact's last known value. A contact that has not
  reported since Home Assistant started pauses learning, not control; one that does not
  exist does so for good, with a warning in the log. A contact found closed whose state
  changed since the previous cycle counts as closed just then. That catches a short airing
  between two update cycles, and it also means every dropout of a closed contact pauses
  learning for 60 minutes (`train_now` does not apply this to dropouts in the history).
- The slow (wall/slab) node follows the measured room temperature during the pause, so
  the plan after a night with an open window starts from a cooled room, not from the
  evening before.
- `train_now` applies the same rule to the recorder history, and skips the time before
  a contact's first recorded reading. If that leaves no rows the current model is kept.
  **Run `train_now` after adding or changing contacts**: the existing buffer still holds
  the rows recorded with an open window. The input signature does not change, so nothing
  is cleared automatically.

HeatPilot does not stop the heating itself. Pair the contacts with whatever pauses your
thermostat (its own window mode, or switching it off). Whatever does that must put the
setpoint back when the window closes; one it leaves changed counts as a manual change. In a
room whose window is open every night, the night hours contribute no rows, so their
hourly bias stays near zero, and the batch fit chains the remaining rows without knowing
about the gaps.

### Flow temperature (global; affects zones with measured heat input)
`flow_temp_sensor` + `flow_temp_reference_delta` (K, default 10). The effective input is
`duty * max(0, T_flow - T_indoor) / ref`. A heating curve `T_flow = a + b * T_out` is fitted
from buffered samples with duty > 0.2 (needs >= 24 points and `b < 0`). Until a curve is
fitted the MPC bound stays `u_max = 1`; afterwards it is bounded per step:
`u_max_k = max(0.25, (T_flow_k - comfort_max) / ref)` (lift against the *maximum* comfort
temperature, floored so the bound never collapses to zero). A stored flow reading older
than 30 min is ignored. The fitted `flow_curve_a/b/n` are
attributes of the *Model fit RMSE* sensor.

**Enable the flow sensor only when it is live.** While it is configured but unavailable,
learning samples are skipped (falling back to the plain duty would mix two units in one
model); the *Recommended setpoint* sensor's `flow_unavailable_since` attribute shows since
when. If the sensor is often offline (e.g. heat pump in summer mode), leave it unconfigured.

### Price forecast shapes
Price entities may expose lists under `raw_today`/`raw_tomorrow`/`forecast` (time key
`start|hour|time|datetime`) or the compact evcc shape
`rates: {start_utc, deltas_in_minutes[], values[]}` (a `start_utc` without offset is read
as UTC). Prices are piecewise constant: a grid point gets the price of the slot it lies
in (no interpolation between slots). Beyond the last point the last value
is held; `price_coverage_hours` (recommended-setpoint sensor attribute) tells how far
real prices reach, including the duration of the last slot.

### Diagnostics
The *Recommended setpoint* sensor shows `u_source` (`proxy|measured|measured+flow`),
`solar_source` (`weather|irradiance|entities`), `sol_now`, `u_now`, the first 8
`sol_forecast` values and `price_coverage_hours`.

Example (Versatile Thermostat + PVnode + heat pump): heat input
`sensor.wohnbereich_thermostat_power_percent` (unit %), solar forecast entities the SE and NW
roof `..._leistungsprognose_aktuell` sensors, outdoor sensor the heat pump's own outdoor
temperature, flow sensor the mixing-circuit flow, price `sensor.evcc_forecast_planner`.

## Installation (HACS)

1. HACS → Integrations → ⋮ → **Custom repositories** → add this repo URL, category
   *Integration*.
2. Install **Predictive Floor Heating (HeatPilot)** and restart Home Assistant.
3. Settings → Devices & Services → **Add Integration** → *Predictive Floor Heating*.
4. Pick your weather entity and global settings, then add zones from the integration's
   **Configure** (options) screen.

## Recommended rollout

1. Add your zones in **advisory** mode and watch the *Recommended setpoint* sensors for
   a day.
2. Run `predictive_heating.train_now` to bootstrap from history.
3. Once `model_fit_rmse` is below ~1 °C, flip zones (and the master switch) to autonomous.

**Zones with a measured heat input** (a thermostat duty / `power_percent` entity) are
advisory unless you explicitly set the zone's control mode to autonomous **and** enable
*Allow autonomous writes* for that zone. Even then the integration only writes setpoints while
the fit passes the RMSE gate **and** the identified heating gain `kh` is at least 30 % of its
prior. A collapsed `kh` (which closed-loop thermostat data can produce) keeps the zone advisory.

**Known limitation:** on very slow floors, data recorded while the thermostat's own PI loop
holds the room at target cannot separate heating gain from slab lag, so `kh` may be
overestimated up to the 2× prior cap. Long-horizon predictions are then too optimistic. While
the heating is saturated the setpoint is floored at the comfort target, so comfort holds, but
price shifting is weaker than it could be. Watch the recommendations for a few weeks before
enabling autonomous writes.

## Development / testing

This repo follows the standard HA custom-integration workflow.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy homeassistant pytest-homeassistant-custom-component
pytest -q
```

To try it in a real instance without HACS, copy
`custom_components/predictive_heating` into your HA `config/custom_components/`
directory and restart Home Assistant. A `.devcontainer` is included for a one-command
dev instance (`Run Home Assistant` task), and CI runs `hassfest`, HACS validation and
the test suite.

## Disclaimer

This integration writes thermostat setpoints. Start in advisory mode, set sensible
comfort bounds, and keep the master switch handy. Use at your own risk.
