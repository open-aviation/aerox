# aerox

aerox is an open aircraft performance toolbox. It provides detailed aircraft data and performance models, such as drag, fuel flow and kinematics, for **170+ aircraft types**. The models are physical models built from open data.

aerox complements [OpenAP](https://github.com/junzis/openap). It covers more aircraft types, with more parameters for each type. For example, aerox builds up the drag of each aircraft part from its geometry, instead of estimating the drag from flight data.

A selection of the aircraft, drawn from the aerox geometry data:

![Aircraft drawn in 3D from their aerox records](docs/figures/gallery.png)

## Install

```bash
pip install aerox
```

Or, from a copy of the repository:

```bash
pip install .
```

Add the `plot` extra (`pip install "aerox[plot]"`) to draw aircraft with Matplotlib.

## Quick start

### Aircraft

Load an aircraft:

```python
from aerox import load_aircraft, get_available_aircraft

ac = load_aircraft("A320")
print(ac.mtow, ac.wing.area, ac.wing.span)

print(get_available_aircraft())
```

### View an aircraft in 2D and 3D

The `aerox` command opens an aircraft viewer in the browser:

```bash
aerox view                 # all aircraft
aerox view A320 B789       # only these aircraft
aerox view --out a320.html A320   # write the page to a file instead
```

The viewer shows each aircraft in 3D and as a 2D three-view, with dimensions and a scale. Click a part to see its dimensions and where each value comes from. The **Data** view lists every field of the record with its status, source note, and source documents. The server runs on `http://127.0.0.1:8765` until you press Ctrl+C. Use `--port` to change the port and `--no-open` to keep the browser closed. The page loads three.js from a CDN, so the drawings need an internet connection. `python -m aerox view` does the same.

The same drawings are available in Python, with the `plot` extra:

```python
from aerox.plot import three_view, view_3d

three_view(ac).savefig("a320-three-view.png")
view_3d(ac)
```

The drawings are outline models. The sizes come from the record. The positions of the wing, tails, and engines along the fuselage follow simple rules, so they are approximate.

### Drag model

aerox gives drag in two forms. Both have a `cd()` method (an alias of `drag_coefficient()`) that returns the drag coefficient at a flight condition.

| | `build_drag_model(ac)` | `build_parabolic_polar(ac)` |
| --- | --- | --- |
| Returns | the full drag model | `CD = cd0 + k CL²` |
| Changes with Mach and Reynolds number | yes | no, fixed at the reference condition of the record |
| Wave drag | yes | no |
| Use it for | performance at a flight condition | quick estimates and closed-form analysis |

The full model, at a flight condition:

```python
from aerox.models.drag import build_drag_model

model = build_drag_model(ac)
print(model.cd(cl=0.55, mach=0.78, h=11_000))   # altitude in m, ISA
```

With the altitude `h`, the model computes the Reynolds number from the ISA atmosphere. Add `dT=` for a temperature offset from ISA, or pass `reynolds_per_m=` instead of `h` to give the Reynolds number yourself.

The parabolic polar, the same at every flight condition:

```python
from aerox.models.drag import build_parabolic_polar

polar = build_parabolic_polar(ac)
print(polar.cd0, polar.k)
print(polar.cd(cl=0.55))
```

Near the reference cruise condition of the record, and at cruise lift coefficients, the two agree within a few percent. Away from that condition, or at high lift coefficients where wave drag appears, use the full model. See [the drag docs](docs/drag.md) for details.

<img src="docs/figures/drag-polar.png" alt="A320 drag polar at three Mach numbers, with the parabolic polar" width="575">

<img src="docs/figures/drag-rise.png" alt="Drag rise with Mach number for the A320, B738, B789 and A388" width="580">

What each part of the aircraft contributes to the drag:

<img src="docs/figures/drag-breakdown.png" alt="Drag breakdown by aircraft part for five aircraft" width="773">

The maximum lift-to-drag ratio of every turbofan aircraft in the database:

<img src="docs/figures/fleet-lift-to-drag.png" alt="Maximum lift-to-drag ratio against wing aspect ratio for turbofan aircraft" width="572">

### Fuel flow

The calibrated fuel model combines the aircraft drag with an engine law calibrated on measured cruise fuel burn, for 16 aircraft types. It gives the total fuel flow in kg/s, with the altitude in m, the mass in kg and the vertical rate in m/s:

```python
from aerox.models import build_fuel_model

fuel = build_fuel_model("A320")                      # A320 fleet with mixed engines
fuel = build_fuel_model("A320", engine="CFM56-5B4")  # one engine from the record
fuel.fuel_flow(0.78, 11000, 65000)                 # Mach 0.78
fuel.fuel_flow(speed=230, h=11000, mass=65000)    # TAS 230 m/s
fuel.fuel_flow(tas=230, h=11000, mass=65000)      # explicit TAS
fuel.fuel_flow(mach=0.78, h=11000, mass=65000)               # 0.683 kg/s
fuel.fuel_flow(mach=0.78, h=9000, mass=65000, vs=8, dT=10)   # climb at 8 m/s, ISA+10
```

The first argument `speed` is interpreted as Mach below 2 and true airspeed in m/s from 2 upwards. Use `mach=` or `tas=` to specify the units explicitly.

[Fuel API and accuracy](docs/fuel.md)

### Available thrust

The thrust model gives the maximum thrust of all engines in N, from the type certificate ratings of the engine, with the altitude in m and the ISA deviation in K:

```python
from aerox.models import build_thrust_model

thrust = build_thrust_model("A320", engine="V2527-A5")
thrust.max_takeoff(mach=0.2, h=0, dT=15)   # 184 kN
thrust.max_climb(mach=0.6, h=6000)         # 91.0 kN
thrust.max_cruise(mach=0.78, h=11000)      # 45.7 kN
```

[Thrust model and accuracy](docs/thrust.md)

### Kinematics

Each record also has the typical speeds and vertical rates of each flight phase, from takeoff to landing:

```python
k = ac.kinematic
print(k.climb_to_fl150_ias)   # 290 kt
print(k.climb_to_fl150_vs)    # 2000 ft/min
print(k.cruise_mach)          # 0.79
print(k.cruise_range_nm)      # 2700 nm
```

The A320 values, phase by phase (see [the kinematics docs](docs/kinematics.md) for all fields):

<img src="docs/figures/kinematics.png" alt="The A320 kinematic data, phase by phase from takeoff to landing, under a schematic flight profile" width="820">

### Atmosphere and speeds

Atmosphere and speed conversions, in SI units:

```python
from aerox import aero

p, rho, T = aero.atmos(h=10_000)           # altitude in m
cas = aero.mach2cas(mach=0.78, h=10_000)   # m/s
```

## What is included

- **Aircraft data.** One YAML record per type with geometry, mass limits, and engine data. Each geometry and mass value has a source note under `src/aerox/data/aircraft/sources`.
- **Drag.** A geometry model with skin friction and form drag, induced and wave drag, and terms for deployed flaps, slats and landing gear.
- **Fuel flow.** A calibrated fuel model from the drag and an engine law fitted to measured cruise fuel burn, for 16 types (see [Fuel flow](docs/fuel.md)).
- **Available thrust.** Take-off, maximum continuous, maximum climb, maximum cruise and idle thrust from the type certificate ratings of 537 engine variants (see [Available thrust](docs/thrust.md)).
- **Math backends.** The drag model is also available as a closed-form expression for JAX and CasADi, for optimization and automatic differentiation (see [Math backends](docs/backends.md)).
- **Viewer and drawings.** `aerox view` and `aerox.plot`, 2D and 3D outline drawings of each aircraft and a table of its record values.
- **Kinematics.** Typical speeds and vertical rates of each flight phase, for every aircraft.
- **Atmosphere and speeds.** `aerox.aero`, ISA atmosphere and CAS/TAS/EAS/Mach conversions.
- **Flight management.** `aerox.fms`, route, altitude and speed intent, and guidance primitives (still under development).

## Current accuracy and limits

- At cruise, the drag model agrees with a reference performance model within 5 % for most jet transports. In climb and descent near Mach 0.6 it is 2 to 3 % above that model. At MMO it gives 0.98 of the measured flight-test drag on average for nine transport types, from 0.87 for the A320 to 1.15 for the 767-300 (see [Drag](docs/drag.md#drag-rise-above-the-cruise-mach-number)).
- Flap, slat and landing gear drag come from handbook methods: GASP for flaps and Torenbeek for slats and landing gear. Spoiler drag is not modelled.
- The fuel model is calibrated in cruise. For the A320 with CFM56-5B, its error is about 2 % in climb and cruise, but about 43 % in descent.
- Against published maximum cruise thrust at cruise altitude, the mean error of the thrust model is about 9 %. Below 10,000 ft its maximum climb thrust has no reference other than ANP, and it is 14 % above ANP. Idle thrust has no supporting data.
- The modules for lift, flight dynamics, and simulation, and the older thrust classes, are experimental. Their interfaces can change.

## Sources

- **Aircraft data.** Type certificate data sheets (EASA, FAA, Transport Canada, CAA New Zealand), manufacturer airport planning documents, and manufacturer CAD drawings (Airbus, Boeing), from which the wing and tail geometry is measured. Military types use NASA technical reports and USAF fact sheets. Every geometry and mass value in a record has a source note under `src/aerox/data/aircraft/sources`. The cited documents are listed in `sources/sources.yml`, and the drawings and measurement tables are in `sources/`. Values not yet traced to such a document are marked `legacy-unverified`. Most kinematic values have no source notes yet; the notes give the source of the checked cruise values.
- **Drag methods.** Component drag build-up after Raymer, Kroo, and Scholz, nacelle and pylon terms after FLOPS and SUAVE, wave drag from the Korn equation with Lock's fourth-power law and a drag-rise term fitted to flight-test drag curves in Obert (2009), flap drag after GASP, and slat and landing gear drag after Torenbeek.
- **Fuel flow.** Engine idle fuel flow from the ICAO Aircraft Engine Emissions Databank (issue 32). The effective cruise TSFC of each calibration is fitted to measured cruise fuel burn.
- **Thrust.** Take-off and maximum continuous ratings and flat-rating temperatures from EASA, UK CAA, JCAB and FAA engine type certificate data sheets, listed in `sources/sources.yml`. Bypass ratios from the ICAO Aircraft Engine Emissions Databank. Maximum cruise thrust points from manufacturer pages and published engine tables, in `src/aerox/data/engines/engine_max_cruise.csv`. The Mach-number shape of the lapse at altitude from NASA Aviary engine decks (Apache License 2.0), in `sources/engines/deck-thrust-shapes.tsv`.
- **Atmosphere.** `aerox.aero` is ported from `openap.aero` (OpenAP 2.6.0).

## Documentation

See [`docs/`](docs/README.md) for the aircraft data, the drag model, the fuel model, the thrust model, the kinematics, the atmosphere functions, and the roadmap.

## Development

```bash
uv sync --all-extras   # the tests need every extra
uv run pytest -q
uv run aerox view   # aircraft drawings and record values with their sources
uv run --extra research tools/make_readme_figures.py   # figures in docs/figures
```

## Licence

GNU Lesser General Public License v3 (LGPL v3). See `LICENSE`.
