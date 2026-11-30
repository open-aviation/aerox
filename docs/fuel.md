# Fuel flow

Build the fuel model of a clean jet aircraft by ICAO designator or aircraft record. The result is total fuel flow across all engines in **kg/s**. Scalars and broadcastable NumPy arrays use the same interface.

```python
from aerox.models import build_fuel_model

fuel = build_fuel_model("A320", engine_family="cfm56_5b")
flow = fuel.fuel_flow_kg_s(
    mach=0.78, pressure_altitude_m=11000, mass_kg=65000,
    static_temperature_k=222.65, sin_gamma=0.0, acceleration_mps2=0.0,
)  # 0.69288 kg/s
```

Pressure altitude is in metres. Static temperature defaults to ISA at that altitude. Use the sine of the air-relative climb angle and along-path acceleration in m/s². When a simulator or planner supplies its own total net thrust in newtons, call `fuel.from_thrust(thrust, mach=..., pressure_altitude_m=..., static_temperature_k=...)`. The point-mass plant, economy cruise optimizer and spatial speed planner accept this model as their fuel input.

## Aircraft and engines

The catalogue includes 20 calibrated configurations across 16 types. `available_fuel_models()` lists the exact type and engine-family identifiers. Omitting the family selects the pooled fit for A320 and A20N or the sole fit for other types. Each configuration carries a reference engine count, idle flow, cruise thrust, cruise Mach, altitude and cruise TSFC. All 20 levels are the NeuralFuel correction-factor benchmarks fitted to measured burn on training-aircraft cruise intervals.

For another engine or aircraft, supply `FuelParameters`. The general builder requires a geometry drag model with wave drag. Named engine data come from the packaged ICAO databank and cruise table; missing cruise constants can be supplied explicitly. A custom configuration has its own calibration and validation requirements.

```python
from aerox.models import FuelParameters, build_fuel_model

engine = FuelParameters.from_engine("CFM56-5B4", n_engines=2, level=0.0)
model = build_fuel_model("A320", parameters=engine)
```

## Comparing with NeuralFuel

The AeroX catalogue reproduces the cruise-calibrated correction-factor baseline. NeuralFuel’s shared ACARS network learns climb and cruise jointly from interval burn and fits its descent response in a second stage. On the A320, select `cfm56_5b` explicitly in both libraries to compare that engine family. The NeuralFuel selector is `load("a320", tier="osint", engine="cfm56_5b")`. [NeuralFuel model catalogue](https://github.com/open-aviation/neuralfuel/blob/main/models/README.md) · [A320 comparison on the same recorder flights](https://github.com/open-aviation/neuralfuel/blob/main/models/a320/README.md#independent-a320-cfm56-5b-recorder-comparison)

| Quantity | AeroX `fuel_flow_kg_s` | NeuralFuel `fuel_flow` |
|---|---|---|
| Pressure altitude | `pressure_altitude_m`, metres | `alt_ft`, feet |
| Static air temperature | `static_temperature_k`, kelvin | `sat_k`, kelvin |
| Along-path acceleration in still air | `acceleration_mps2`, m/s² | `acc_in`, units of gravity |
| Total flow across all engines | kg/s | kg/h |

For example, the AeroX result of 0.69288 kg/s above is about 2,494 kg/h at the same state. To reconstruct an archived distilled teacher in AeroX, pass its stored engine constants and fitted coefficients as `FuelParameters` and convert its cruise altitude from feet to metres. NeuralFuel can run the archived neural weights directly.

## Method and limits

Required thrust equals scaled clean drag plus the mass times gravity times the sum of flight-path-angle sine and along-path acceleration in units of gravity. Drag uses the aircraft's geometry with wave drag, ISA Reynolds number, and lift equal to weight. At a supplied thrust, the engine model divides thrust by the ambient pressure ratio, then applies a smooth positive thrust floor of two percent of corrected cruise reference thrust. Powered fuel scales with corrected thrust, the Mach ratio, and the exponential of the calibrated level. A smooth fourth-power maximum with corrected engine idle flow bounds predicted fuel flow during descent. The pressure ratio and square root of the temperature ratio recover actual fuel flow.

This model is intended for clean flight. In particular, the cruise calibration gives limited information about idle and descent, speed brakes, and configuration changes. On ten-second blocks above 10,000 ft from two A320 CFM56-5B aircraft, the calibrated model had 1.98% climb, 2.13% cruise and 42.96% descent mean absolute percentage error. Other aircraft have different evidence and errors.

The lower-level `log_flow_parts(mach, ln_delta, ln_mass, sin_gamma, acc_in, ln_theta)` returns the natural logs of total, powered and idle flow, all in kg/s. Pressure and temperature ratios use sea-level ISA, mass is in kg, and `acc_in` is in units of gravity. Its optional `xp` accepts an array backend with the drag-expression operations, `where` and `logaddexp`; `coefficients=(level, mach_exp, thrust_exp, drag_scale)` permits differentiating these four quantities.
