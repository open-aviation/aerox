# Aircraft data

aerox has one YAML record per aircraft type, 170+ in total, grouped into
turbofan, turboprop, and piston aircraft.

## Load an aircraft

```python
from aerox import get_available_aircraft, load_aircraft

print(get_available_aircraft())   # ICAO type codes, for example "A320", "B738"

ac = load_aircraft("A320")
print(ac.aircraft)                # "Airbus A320-214"
print(ac.mtow, ac.oew)            # kg
print(ac.wing.area, ac.wing.span) # m², m
print(ac.engine.default)          # "CFM56-5B4"
```

`load_aircraft` takes the ICAO type code. It raises `FileNotFoundError` for an
unknown code. To load a record from your own folder, pass `data_dir`. To build
an aircraft from a dictionary, use `load_aircraft_from_dict`.

A field that has no value in the record is `None`. The source notes distinguish
certified limits from planning values and estimates. In particular,

- `C919` and `AJ27` (COMAC C909, formerly ARJ21-700) represent standard-range
  passenger aircraft. The drawings provide approximate tail control areas,
  aileron and spoiler dimensions, and wing areas served by flaps and slats.
  Flap and slat deflections remain unknown.
- `E75S` represents the original E175 wing. The existing `E75L` record still
  uses the short span, so comparisons of the two wingtip configurations
  should wait for updated long-wing geometry.
- `B778` and `B779` use preliminary 777X passenger planning data with the
  wingtips extended. Only the outer spoiler group is measured. The drawings
  leave the elevator area and slat extent unresolved. The GE9X engine
  ratings come from a separate certificate.
- The MD-80 series and MD-90 use representative Boeing planning weights.
  Their root and tip chords describe equivalent trapezoids derived from area,
  span and taper. The zero-flap setting with slats extended is distinct
  from clean flight. The records give slat state without an assumed angle.
- The Fokker 70 and 100 include 8°, 15°, 25° and 42° flap settings.
  The F70 uses the F100 schedule as a family estimate.

## Record content

The main groups of a record, with their units:

| Group | Content | Units |
| --- | --- | --- |
| Identification | `aircraft`, `icao`, `iata`, `subtypes` | |
| Certification | `certification`: authority, type certificate, issue | |
| Masses | `mtow`, `mlw`, `mzfw`, `oew`, `minimum_weight` | kg |
| Speed limits | `vmo` (knots, indicated), `mmo` (Mach) | kt, - |
| Ceiling | `ceiling` | ft |
| Wake category | `icao_wtc`, `eu_wtc`, `faa_wtc` | |
| Passengers | `pax`: `max`, `high`, `low` | seats |
| Fuselage | `fuselage`: `length`, `height`, `width` | m |
| Wing | `wing`: `area`, `span`, `mac`, `sweep`, `t/c`, chords, `taper_ratio`, `aspect_ratio`, `dihedral`, `airfoil_class` | m², m, deg; class name |
| Tails | `horizontal_tail`, `vertical_tail`: area, span or height, chords, sweep, arm, control-surface area ratio | m², m, deg |
| Flaps and slats | `flaps`: type, area, stations, area and chord ratios, named settings | m², deg |
| Ailerons | `aileron` (optional): `span_limits`, `chord_ratio` | - |
| Spoilers | `spoiler` (optional): `span_limits`, `chord_ratio` | - |
| Engines | `engine`: `type`, `mount`, `number`, `default`, `options` | |
| Drag | `drag`: the drag model and its reference condition, see [Drag](drag.md) | |
| Kinematics | `kinematic`: takeoff distance and V2, climb speeds and vertical rates | m, kt, ft/min |

The wing thickness ratio is stored as `t/c` in YAML and as `wing.t_c` in
Python.

### Flaps and slats

`flaps.type` accepts `plain`, `split`, `single-slotted`, `double-slotted`,
`triple-slotted`, `fowler`, `double-slotted-fowler` and
`mixed-single-double-slotted`. The last value describes aircraft with
separate single- and double-slotted surfaces.

`eta_inboard` and `eta_outboard` are station distances measured from the
aircraft centreline and divided by the wing semi-span. `flapped_area_ratio`
and `slatted_area_ratio` refer to the wing planform served by the surfaces,
divided by the full reference area. `chord_ratio` is the representative flap
chord divided by the local clean wing chord. `area` is the reported total
trailing-edge flap surface area on both sides. The source note states the
available definition of this area. The model uses the served wing area ratio
directly or derives it from the flap stations.

The old fields `bf/b`, `lambda_f`, `cf/c` and `Sf/S` are removed. For
custom records, replace them with sourced fields that match the definitions
above or give `null` to use the model defaults.

The optional `flaps.lever_positions` list gives the labels on the flap lever
in order. Quote numeric labels as strings. A label such as `"30"` does
not specify a surface deflection. The viewer lists these labels in the
flap details. Only documented angles can drive the drawing or drag inputs.
For example, the 777 and 787 extend the slats at position 1 while the
trailing-edge flaps remain retracted. When the only recorded setting has
zero flap angle and unknown slat angle, the viewer lists the state in the
surface details and hides the animation selector.

`settings` maps case-sensitive names to `flap_angle_deg` and optional
`slat_angle_deg`. Quote numeric names in YAML. Use `slats_extended` when a
source reports the slat state without an angle. When the source lists
different angles across the span, the records use a representative angle
and give the original values in the source note.

```python
flap, slat = load_aircraft("A320").flaps.angles_rad("FULL-V2500")
```

`angles_rad` returns the two angles in radians. The slat angle is `None`
when the record gives no value. A missing setting raises `KeyError`. See
[Drag](drag.md#flaps-slats-and-landing-gear) for class defaults and the
configuration inputs.

### Control surfaces

`horizontal_tail.elevator_area_ratio` and `vertical_tail.rudder_area_ratio`
are the elevator or rudder area divided by the gross area of the tail
surface. The gross area includes the control surface.

`aileron` is an optional group. A record contains it only when a source
gives at least one value. `span_limits` gives the inboard and outboard
stations of the outboard aileron as `[eta_inboard, eta_outboard]`, with the
same station definition as the flaps. `chord_ratio` is the aileron chord
divided by the local wing chord. Inboard ailerons and flaperons are not
recorded. The source note lists the drawing and the measurement method of
each value in its CONTROL SURFACES section.

`spoiler` is an optional group with the same fields. `span_limits` gives the
inboard end of the innermost spoiler panel and the outboard end of the
outermost panel, so the limits include the gap at the engine pylon. For
the 757 and 777 records the drawings show only the outboard panels, and the
limits cover that group; the source note says so.
`chord_ratio` is the spoiler panel chord divided by the local wing chord.
Most spoiler stations come from the ground clearance figures of the airport
planning documents, which mark the panel ends in a rear view. These stations
have an uncertainty of about 0.03. The `aileron` and `spoiler` groups are
drawing and reference data only. The drag models do not use them.

The measurement tables in `sources/geometry/` preserve the coordinates and
drawing references. For example, `md-control-surfaces.csv` gives the CAD
stations, hinge lines and projected tail polygons for the MD-80 and MD-90.
The tail ratios include tabs and approximate small cutouts. The MD spoiler
limits include the inboard ground spoiler and both flight spoilers.
The field notes identify which observations enter the model. In particular,
flap stations and the wing area served by each device can affect deployed
drag even when clean drag stays the same.

`src/aerox/data/engines/engines.csv` is a table of turbofan engines. Most
turbofan names in `engine.options` match the `name` column of this table, but
not all. The engine names of turboprop and piston aircraft are descriptions
only and have no entry in the table.

## Sources

Every record has a source note in `src/aerox/data/aircraft/sources/`. The note
lists the source of each value, except most kinematic values, which have no
source notes yet (see [Kinematics](kinematics.md)). The cited documents are listed in
`sources/sources.yml` at the root of the repository. The CAD drawings and the
measurement tables behind the geometry values are in the same `sources/`
folder. These files are in the repository only, not in the installed
package.

`src/aerox/data/aircraft/aircraft-parameter-availability.csv` shows which
parameters each record contains.

## View and edit records

The viewer shows every value of a record with its status, source, and
notes. Select **Data** in the page, or press `T`:

```bash
aerox view A320
```

The Data view is read-only. It shows the review date and certification
scope of the source note and a bar of the values by status. Filter the
fields by text, status, or source document. Select **Empty fields** to also
list the fields the record does not fill. Select a field to see its full
source note and to copy its path or value. The cited documents are listed
at the end with their titles, dates, and links. A link such as
`#A320/data` at the end of the page address opens an aircraft in a view.
The Data view also works without an internet connection or WebGL.

The 3D and 2D views draw the flaps, slats, ailerons, spoilers, elevators, and rudder
when the record gives at least one value for them, and the **Flaps** menu
turns the flaps and slats to the angles of a recorded setting. A dashed
outline marks a surface drawn partly with the drawing defaults in
`CONTROL_DEFAULTS` of `src/aerox/plot.py`; select the surface to see which
values come from the record. When the record gives no outboard flap
station, the drawn flaps end at the drawing default or at the inboard end of
the recorded aileron, whichever is nearer to the fuselage. The spoilers are
drawn as thin panels on the upper wing surface that end at the flap leading
edge.

To change a value, edit the record and its source note, then apply the
tools in `tools/` (`update_aircraft_geometry.py`,
`update_aircraft_drag_models.py`, and
`generate_aircraft_availability_matrix.py`). Run the tests after an edit:

```bash
uv run pytest -q
```
