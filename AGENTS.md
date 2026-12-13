# Developing aerox

aerox is a standalone Python library for aircraft data and performance models. Start with `README.md`, the relevant page in `docs/`, and the corresponding tests in `test/`. Use the current code and records for coverage counts. The roadmap describes past releases.

## Set up and check changes

Run from the repository root with Python 3.12 or newer. These commands mirror CI.

```sh
uv sync --extra plot --group dev
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Run focused tests while iterating. Report skipped checks, especially optional JAX and CasADi tests when changing expressions. Use `uv run --extra research tools/make_readme_figures.py` for the documentation figures. Keep research dependencies out of the core runtime.

## Aircraft records

1. Read `docs/aircraft-data.md` for units and definitions. Pair each compact `src/aerox/data/aircraft/yml/<category>/<icao>.yml` with `src/aerox/data/aircraft/sources/<category>/<icao>.txt`. Use lowercase filenames. Keep values in YAML and evidence in the text file.
2. Prefer the applicable type certificate, manufacturer manual or scaled drawing. Check variant, engine, revision and units. Register documents in `sources/sources.yml`. Save accessible originals under ignored `sources/documents/`. Keep useful measurements and derivations in `sources/geometry/`.
3. Match each changed field to its `FIELD … END FIELD` note. Record the value, unit, status, source ID, page or figure, applicability and uncertainty. Include inputs and formulas for derived values. The installed viewer relies on the notes for document details outside a checkout.
4. Leave unknowns as `null`. Label estimates and transfers from related variants explicitly. Drawing defaults belong in `plot.py`. Check the scale and wing tips before measuring stations. Divide distance from centreline by semi-span. Distinguish surface area from the wing area served, and a lever setting from a deflection in degrees.
5. For schema changes, update `src/aerox/aircraft.py`, the template and validation in `tools/migrate_aircraft_data.py`, tests and docs. Quote numeric setting names. Keep the compact field order.

Run the relevant checks after edits.

```sh
uv run tools/migrate_aircraft_data.py --check
uv run tools/update_aircraft_geometry.py --check
uv run tools/update_aircraft_drag_models.py --check
uv run tools/update_aircraft_subtypes.py --check
uv run tools/generate_aircraft_availability_matrix.py --check
```

Use `uv run tools/migrate_aircraft_data.py --icao A320 --write` for targeted normalization. Regenerate the availability CSV by omitting `--check` when field coverage changes. Inspect generated diffs. The subtype writer currently replaces everything from its section marker to the end of the note. Preserve any following sections.

## Model and viewer checks

- Compare before and after at the same flight conditions. State the aircraft, inputs, units and effect size. Separate comparisons against measurements from comparisons against another model. Explain changes to `test/data/clean_drag_baseline.tsv` before updating affected rows.
- Wing geometry and cruise Mach can change clean drag and calibrated fuel flow. Check affected engine families in `src/aerox/data/engines/fuel_calibrations.csv`. Distinguish scaling an existing calibration from refitting to observations. For flap changes, test deployed settings as well as clean flight.
- Keep scalar, NumPy and backend expressions consistent. Check `docs/backends.md` and `test/test_drag_expression.py`. Record angles use degrees, drag inputs use radians, and model altitude is in metres. Check downstream fuel and cruise optimization when drag changes.
- For thrust ratings, edit `sources/engines/engine-ratings.tsv` and regenerate with `uv run tools/generate_engine_ratings.py`. See `src/aerox/data/engines/SOURCES.txt` for engine identifiers. Use `--check` on the generator and the relevant fit scripts, `tools/fit_thrust_lapse.py` or `tools/fit_drag_rise_term.py`.
- `uv run aerox view A320 B738 --no-open` serves the read-only viewer. Restart after editing data. Inspect 2D, 3D, flap settings and Data source notes for affected types. The drawings load Three.js from a CDN. `plot.py` prepares geometry and `viewer.html` renders it.

## Public repository

Keep raw flight data and identifying details such as airline names, registrations and recorder IDs out of commits, examples, reports and screenshots. Root `data/`, `agent-modeling/`, `paper/`, `reports/` and `output/` are local. Bundled public data lives under `src/aerox/data/`.

Keep the README concise and use named arguments in examples. Document methods and limitations in `docs/`. Use “calibrated fuel model” for the cruise calibration.

Check `git status` before staging and keep unrelated edits separate. A local commit, push and release are distinct actions. For a requested release, align `pyproject.toml`, `uv.lock` and `docs/roadmap.md`. Pushing a matching `v<version>` tag triggers tests, package builds, PyPI publication and a GitHub release via `.github/workflows/build-publish.yml`.
