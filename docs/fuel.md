# Fuel flow

The calibrated fuel model gives the total fuel flow of all engines, in kg/s, for a clean jet aircraft. Inputs are scalars or NumPy arrays that broadcast.

```python
from aerox.models import build_fuel_model

fuel = build_fuel_model("A320")                      # mixed-fleet calibration
fuel = build_fuel_model("A320", engine="CFM56-5B4")  # one engine family

fuel.fuel_flow(0.78, 11000, 65000)                 # Mach 0.78
fuel.fuel_flow(speed=230, h=11000, mass=65000)    # TAS 230 m/s
fuel.fuel_flow(tas=230, h=11000, mass=65000)      # explicit TAS
fuel.fuel_flow(mach=0.78, h=11000, mass=65000)               # 0.683 kg/s, level flight, ISA
fuel.fuel_flow(mach=0.78, h=9000, mass=65000, vs=8, dT=10)   # 1.181 kg/s, climb at 8 m/s, ISA+10
fuel.fuel_flow_at_thrust(thrust=40000, mach=0.78, h=11000)   # 0.734 kg/s
```

| Input | Unit |
|---|---|
| `speed` | Mach below 2, true airspeed in m/s at or above 2 |
| `mach` | Explicit Mach number |
| `tas` | Explicit true airspeed in m/s |
| `h` | pressure altitude, m |
| `mass` | aircraft mass, kg |
| `vs` | vertical rate, m/s (default 0) |
| `acc` | acceleration along the flight path, m/s² (default 0) |
| `dT` | ISA temperature deviation, K (default 0) |
| `thrust` | total net thrust of all engines, N |

Supply exactly one of `speed`, `mach` and `tas` to `fuel_flow`.
The first positional argument is `speed`. The cutoff applies to each array
element. For Mach 2 or higher, use `mach=`. For true airspeed below 2 m/s,
use `tas=`. For optimization, use explicit units to avoid switching branches.

Use `fuel_flow_at_thrust` when a simulator or a planner gives its own thrust. The point-mass model, the economy cruise optimizer and the speed planner accept the fuel model as their fuel input.

The model has these attributes:

- `engine`: the engine name, or `None` for a mixed-fleet calibration.
- `calibration`: the engine family of the calibration, `"mixed"`, or `None` when you give your own values.
- `tsfc`: the effective cruise TSFC in kg/(N s) at Mach 0.8 and 10,668 m ISA.
- `idle_fuel_flow`: the idle fuel flow of one engine, in kg/s.
- `n_engines`: the number of engines, from the aircraft record.

## Aircraft and engines

There are 20 calibrations for 16 types. `available_fuel_models()` gives the list of (type, engine family) pairs.

| Type | Calibrations | Default |
|---|---|---|
| A20N | `mixed`, `leap_1a`, `pw1100g` | `mixed` |
| A320 | `mixed`, `cfm56_5b`, `v2500` | `mixed` |
| A319 | `cfm56_5b` | CFM56-5B7 |
| A21N | `pw1100g` | PW1133G-JM |
| A359 | `trent_xwb` | Trent XWB-84 |
| B737, B738, B739 | `cfm56_7b` | CFM56-7B26 |
| B77W | `ge90_115b` | GE90-115B |
| A321, A332, A333, B744, B772, B789, B78X | `mixed` | `mixed` |

Without `engine`, the model uses the mixed-fleet calibration of the type. If the type has no mixed-fleet calibration, the model uses the default engine of the aircraft record. With `engine`, give a name from the engine options of the aircraft record. The model then uses the calibration of that engine family. If that family has no calibration, the model uses the mixed-fleet calibration of the type. If the type has no mixed-fleet calibration either, `build_fuel_model` raises an error. For example, the A319 with V2500 engines has no calibration.

Each calibration has an effective cruise TSFC, fitted to measured cruise fuel burn. The TSFC also absorbs the error of the drag model, so it is not the TSFC of the engine alone. The idle fuel flow and the reference cruise thrust come from the engine data.

For a type or engine without a calibration, give your own TSFC. The idle fuel flow and the cruise thrust then come from the engine table. You can also replace the calibrated values. The result then has no calibration, and you must validate it yourself.

```python
fuel = build_fuel_model("A388", tsfc=1.6e-5)
fuel = build_fuel_model("A320", engine="CFM56-5B4", tsfc=1.8e-5, idle_fuel_flow=0.1)
```

## Method and limits

Required thrust equals clean drag plus the mass times gravity times the sum of flight-path-angle sine and along-path acceleration in units of gravity. Drag uses the aircraft's geometry with wave drag, ISA Reynolds number, and lift equal to weight. At a supplied thrust, the engine model divides thrust by the ambient pressure ratio, then applies a smooth positive thrust floor of two percent of corrected cruise reference thrust. Powered fuel flow is the effective TSFC times the corrected thrust, times the Mach ratio to 0.8 to the power 0.47. A smooth fourth-power maximum with corrected engine idle flow bounds predicted fuel flow during descent. The pressure ratio and square root of the temperature ratio recover actual fuel flow.

This model is intended for clean flight. In particular, the cruise calibration gives limited information about idle and descent, speed brakes, and configuration changes. On ten-second blocks above 10,000 ft from two A320 CFM56-5B aircraft, the calibrated model had 1.98% climb, 2.13% cruise and 42.96% descent mean absolute percentage error. Other aircraft have different evidence and errors.

For optimization and automatic differentiation, `log_flow_parts(mach, ln_delta, ln_mass, sin_gamma, acc_g, ln_theta, xp=np)` returns the natural logs of the total, powered and idle flow, in kg/s. The pressure and temperature ratios are to sea-level ISA, and `acc_g` is in units of g. `xp` is an array backend with the drag-expression operations, `where` and `logaddexp`. `log_tsfc_factor` multiplies the TSFC by its exponential and can be a symbolic value.

## Differentiable fuel flow

For a trajectory optimizer with true airspeed in m/s, use the following
expression with NumPy, JAX or a symbolic array wrapper.

```python
flow = fuel.fuel_flow(tas=230.0, h=11000.0, mass=65000.0, vs=1.0, dT=5.0, smooth=True)
```

The result is total fuel flow in kg/s. Use pressure altitude in metres,
mass in kg, vertical speed in m/s, along-path acceleration `acc` in m/s²
and ISA deviation `dT` in K. The expression assumes valid inputs and
accepts the same `xp` operations as `log_flow_parts`.

By default, all three speed inputs use the calibrated ISA atmosphere.
With `smooth=True`, a quartic polynomial rounds the ISA lapse-rate
transition between 10,999 and 11,001 m. Its value, slope and curvature match the original branches at
both ends. Mach conversion, pressure and the ISA Reynolds number used in
drag share that transition. Outside the band the expression uses the
standard calibrated model. If an optimizer computes true airspeed
from Mach, that conversion must also be differentiable.
