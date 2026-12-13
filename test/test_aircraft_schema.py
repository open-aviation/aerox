from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from aerox import Flaps, load_aircraft
from aerox.aircraft import _load_flaps, parse_source_notes
from tools.migrate_aircraft_data import (
    OPTIONAL_SECTIONS,
    SIMPLE_TEMPLATE,
    dump_document,
    high_lift_fields,
    normalize_bundle,
    validate_simple,
)
from tools.update_aircraft_geometry import (
    GEOMETRY_UNITS,
    _split_source_section,
    render_geometry_section,
    render_high_lift_section,
)

ROOT = Path("src/aerox/data/aircraft/yml")
SOURCE_ROOT = Path("src/aerox/data/aircraft/sources")
FILES = sorted(ROOT.glob("*/*.yml"))


@pytest.fixture(scope="module")
def records():
    return [(path, yaml.safe_load(path.read_text(encoding="utf-8"))) for path in FILES]


def test_aircraft_source_notes_use_the_simple_sources_folder():
    assert not Path("src/aerox/data/aircraft/provenance").exists()
    files = sorted(SOURCE_ROOT.glob("*/*.txt"))
    assert len(files) == len(FILES) > 150


def test_loader_keeps_legacy_custom_provenance_folder_compatibility(tmp_path: Path):
    yaml_root = tmp_path / "aircraft/yml"
    yaml_target = yaml_root / "turbofan/a320.yml"
    yaml_target.parent.mkdir(parents=True)
    yaml_target.write_text(
        (ROOT / "turbofan/a320.yml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    legacy_source = tmp_path / "aircraft/provenance/turbofan/a320.txt"
    legacy_source.parent.mkdir(parents=True)
    legacy_source.write_text(
        (SOURCE_ROOT / "turbofan/a320.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    aircraft = load_aircraft("A320", yaml_root)
    assert aircraft.certification.source_id == "easa_a064_issue_63"


def test_all_aircraft_use_the_original_compact_parameter_layout(records):
    assert len(records) > 150
    for path, document in records:
        assert not validate_simple(document), path
        assert list(document) == [
            key
            for key in SIMPLE_TEMPLATE
            if key not in OPTIONAL_SECTIONS or key in document
        ]
        assert "schema_version" not in document
        assert "flight_controls" not in document
        assert "data_quality" not in document


def test_only_compact_certification_and_geometry_extensions_were_added(records):
    original_sections = {
        "aircraft",
        "icao",
        "iata",
        "mtow",
        "mlw",
        "oew",
        "mfc",
        "vmo",
        "mmo",
        "ceiling",
        "icao_wtc",
        "eu_wtc",
        "faa_wtc",
        "parking_area_m2",
        "pax",
        "fuselage",
        "wing",
        "flaps",
        "engine",
        "drag",
        "kinematic",
    }
    additions = {
        "subtypes",
        "certification",
        "mzfw",
        "minimum_weight",
        "horizontal_tail",
        "vertical_tail",
    }
    for _, document in records:
        assert set(document) - OPTIONAL_SECTIONS == original_sections | additions
        assert list(document["certification"]) == [
            "model",
            "authority",
            "type_certificate",
            "issue",
            "issue_date",
        ]
        assert list(document["wing"]) == [
            "area",
            "span",
            "mac",
            "sweep",
            "t/c",
            "root_chord",
            "tip_chord",
            "taper_ratio",
            "aspect_ratio",
            "dihedral",
            "airfoil_class",
        ]
        assert list(document["horizontal_tail"]) == [
            "area",
            "span",
            "mac",
            "root_chord",
            "tip_chord",
            "taper_ratio",
            "sweep",
            "dihedral",
            "arm",
            "elevator_area_ratio",
        ]
        assert list(document["vertical_tail"]) == [
            "area",
            "height",
            "mac",
            "root_chord",
            "tip_chord",
            "taper_ratio",
            "sweep",
            "arm",
            "rudder_area_ratio",
        ]
        assert list(document["engine"]) == [
            "type",
            "mount",
            "number",
            "default",
            "options",
        ]
        assert list(document["drag"]) == [
            "model",
            "configuration",
            "geometry_tier",
            "confidence",
            "reference_altitude_ft",
            "reference_mach",
            "reference_reynolds_per_m",
            "span_efficiency_factor",
            "unresolved_fraction_of_resolved_drag",
            "roughness_excrescence_fraction",
            "wave_drag_model",
            "wave_drag_source_tier",
            "wave_drag_confidence",
            "wave_drag_technology_factor",
        ]


def test_subtypes_use_exact_uniform_structure_and_edb_codes(records):
    with Path("src/aerox/data/engines/engines.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        edb_engines = {row["name"] for row in csv.DictReader(stream)}
    mapped_aircraft = 0
    for path, document in records:
        mapping = document["subtypes"]
        assert mapping is None or mapping, path
        if mapping is None:
            continue
        mapped_aircraft += 1
        assert all(isinstance(item, dict) and len(item) == 1 for item in mapping)
        assert len({next(iter(item)) for item in mapping}) == len(mapping), path
        for item in mapping:
            subtype, engines = next(iter(item.items()))
            assert isinstance(subtype, str) and subtype.strip()
            engines = [engines] if isinstance(engines, str) else engines
            assert isinstance(engines, list) and engines
            assert len(set(engines)) == len(engines)
            assert all(isinstance(engine, str) and engine.strip() for engine in engines)
            assert set(engines) <= edb_engines

        notes = parse_source_notes(
            (SOURCE_ROOT / path.parent.name / f"{path.stem}.txt").read_text(
                encoding="utf-8"
            )
        )
        record = notes["fields"]["subtypes"]
        assert record["status"] == "certified-published"
        adopted_sources = [part.strip() for part in record["source"].split("|")]
        assert adopted_sources and adopted_sources != ["-"]
        assert "icao_eedb_issue_32" in adopted_sources
    assert mapped_aircraft >= 18


def test_airbus_subtypes_are_populated_and_boeing_subtypes_are_null(records):
    by_icao = {document["icao"]: document for _, document in records}
    airbus = {
        "A19N",
        "A20N",
        "A21N",
        "A306",
        "A310",
        "A318",
        "A319",
        "A320",
        "A321",
        "A332",
        "A333",
        "A338",
        "A339",
        "A342",
        "A343",
        "A345",
        "A346",
        "A359",
        "A35K",
        "A388",
        "BCS1",
        "BCS3",
    }
    assert all(by_icao[icao]["subtypes"] for icao in airbus)
    assert all(
        document["subtypes"] is None
        for icao, document in by_icao.items()
        if icao.startswith("B") and icao not in {"BCS1", "BCS3"}
    )


def test_every_aircraft_has_one_short_plain_text_source_note(records):
    sidecars = sorted(SOURCE_ROOT.glob("*/*.txt"))
    assert len(sidecars) == len(records)
    assert {(p.parent.name, p.stem) for p in sidecars} == {
        (p.parent.name, p.stem) for p, _ in records
    }
    for path in sidecars:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("AEROX AIRCRAFT SOURCE NOTES\n")
        assert '{"' not in text
        original_sections = render_high_lift_section({"flaps": {}}, text, {})
        # Optional per-field evidence grows with the number of published values.
        for section in ("INDICATIVE KINEMATICS", "CONTROL SURFACES"):
            before, after = _split_source_section(original_sections, section)
            original_sections = before + after
        assert len(original_sections.splitlines()) < 670


def test_indicative_kinematics_match_source_notes(records):
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    source_ids = {record["id"] for record in ledger}
    for path, document in records:
        text = (
            SOURCE_ROOT / path.parent.name / path.with_suffix(".txt").name
        ).read_text()
        if "INDICATIVE KINEMATICS\n" not in text:
            continue
        fields = parse_source_notes(text)["fields"]
        for key, value in document["kinematic"].items():
            if value is not None and key != "limitations":
                field = fields[f"kinematic.{key}"]
                assert float(field["value"]) == pytest.approx(value), path
                assert field["source"] in source_ids, path


def test_high_lift_fields_have_source_notes_and_registered_documents(records):
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    source_ids = {record["id"] for record in ledger}
    setting_count = 0
    for path, document in records:
        sidecar = SOURCE_ROOT / path.parent.name / f"{path.stem}.txt"
        note = parse_source_notes(sidecar.read_text())["fields"]
        fields = high_lift_fields(document["flaps"])
        assert {key for key in note if key.startswith("flaps.")} == fields.keys()
        for key, value in fields.items():
            assert note[key]["value"] == str(value), (path, key)
            assert note[key]["status"] in {
                "certified-published",
                "research-report",
                "secondary-compilation",
                "inferred-with-uncertainty",
            }
            assert set(note[key]["source"].split(" | ")) <= source_ids
        setting_count += len(document["flaps"]["settings"] or {})
    assert setting_count > 100


@pytest.mark.parametrize("section, minimum", [("aileron", 30), ("spoiler", 15)])
def test_control_surface_fields_have_source_notes_and_registered_documents(
    records, section, minimum
):
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    source_ids = {record["id"] for record in ledger}
    count = 0
    for path, document in records:
        sidecar = SOURCE_ROOT / path.parent.name / f"{path.stem}.txt"
        note = parse_source_notes(sidecar.read_text())["fields"]
        surface = document.get(section) or {}
        fields = {
            f"{section}.{key}": value
            for key, value in surface.items()
            if value is not None
        }
        assert {key for key in note if key.startswith(f"{section}.")} == fields.keys()
        for key, value in fields.items():
            assert note[key]["value"] == str(value), (path, key)
            assert note[key]["status"] == "inferred-with-uncertainty"
            assert set(note[key]["source"].split(" | ")) <= source_ids
        count += bool(fields)
    assert count >= minimum


def test_a320_control_surface_values():
    aircraft = load_aircraft("A320")
    assert aircraft.aileron.span_limits == [0.784, 0.954]
    assert aircraft.aileron.chord_ratio == pytest.approx(0.26)
    assert aircraft.spoiler.span_limits == [0.154, 0.797]
    assert aircraft.spoiler.chord_ratio == pytest.approx(0.23)
    assert load_aircraft("A333").aileron.span_limits == [0.662, 0.924]
    b738 = load_aircraft("B738").spoiler
    assert (b738.span_limits, b738.chord_ratio) == ([0.128, 0.609], None)
    assert load_aircraft("B788").spoiler is None


@pytest.mark.parametrize("section", ["aileron", "spoiler"])
@pytest.mark.parametrize(
    "surface",
    [
        {"span_limits": [0.9, 0.8], "chord_ratio": 0.2},
        {"span_limits": [0.8], "chord_ratio": 0.2},
        {"span_limits": None, "chord_ratio": 1.2},
    ],
)
def test_control_surface_section_rejects_invalid_values(section, surface):
    document = yaml.safe_load((ROOT / "turbofan/a320.yml").read_text())
    document[section] = surface
    assert any(issue.startswith(f"{section}.") for issue in validate_simple(document))


def test_high_lift_named_settings_preserve_variant_and_missing_angles():
    flaps = load_aircraft("A320").flaps
    assert flaps.type == "single-slotted"
    assert flaps.angles_rad("FULL") == pytest.approx((0.6108652382, 0.4712388980))
    assert flaps.angles_rad("FULL-V2500")[0] == pytest.approx(0.6981317008)
    with pytest.raises(KeyError):
        flaps.angles_rad("unknown")
    flaps = load_aircraft("F2TH").flaps
    assert flaps.angles_rad("slats + flaps 20")[1] is None
    assert flaps.settings["slats + flaps 20"].slats_extended is True


def test_high_lift_settings_distinguish_variants_and_lever_labels():
    assert load_aircraft("A333").flaps.settings["FULL"].flap_angle_deg == 32
    assert "FULL" not in load_aircraft("A339").flaps.settings
    assert load_aircraft("A388").flaps.settings["FULL"].slat_angle_deg == 23
    assert load_aircraft("AT45").flaps.settings["35"].flap_angle_deg == 35
    assert (
        load_aircraft("AT76").flaps.eta_outboard
        == load_aircraft("AT76").aileron.span_limits[0]
    )
    assert "17" in load_aircraft("B789").flaps.lever_positions
    assert "17" not in load_aircraft("B788").flaps.lever_positions
    assert load_aircraft("B772").flaps.angles_rad("1") == (0, None)
    with pytest.raises(KeyError):
        load_aircraft("B772").flaps.angles_rad("30")


@pytest.mark.parametrize("positions", [[], "UP", ["UP", 1], [" "], ["1", "1"]])
def test_flaps_reject_invalid_lever_positions(positions):
    with pytest.raises(ValueError, match="lever_positions"):
        Flaps(lever_positions=positions)


@pytest.mark.parametrize(
    "changes",
    [
        {"type": "multi"},
        {"eta_inboard": 0.5, "eta_outboard": 0.4},
        {"flapped_area_ratio": 1.01},
        {"chord_ratio": True},
    ],
)
def test_flaps_reject_invalid_geometry(changes):
    with pytest.raises(ValueError):
        Flaps(**changes)


def test_every_geometry_field_has_matching_plain_text_source_records(records):
    allowed_statuses = {
        "certified-published",
        "manufacturer-published",
        "manufacturer-published-planning",
        "calculated-from-published-inputs",
        "research-report",
        "secondary-compilation",
        "inferred-with-uncertainty",
        "legacy-unverified",
        "unresolved",
    }
    for path, document in records:
        notes = parse_source_notes(
            (SOURCE_ROOT / path.parent.name / f"{path.stem}.txt").read_text(
                encoding="utf-8"
            )
        )
        for field, unit in GEOMETRY_UNITS.items():
            record = notes["fields"][field]
            section, name = field.split(".", 1)
            value = document[section][name]
            assert record["unit"] == unit, (path, field)
            assert record["status"] in allowed_statuses, (path, field)
            if value is None:
                assert record["value"] == "null", (path, field)
                assert record["reason_unavailable"], (path, field)
            elif unit == "class":
                assert record["value"] == value, (path, field)
            else:
                assert float(record["value"]) == pytest.approx(value), (path, field)
                sources = [item.strip() for item in record["source"].split("|")]
                assert sources and sources != ["-"], (path, field)


def test_every_aircraft_loads_through_public_api(records):
    for path, document in records:
        aircraft = load_aircraft(path.stem)
        assert aircraft.icao == document["icao"] == path.stem.upper()
        assert aircraft.certified_mass_limits.mtow == document["mtow"]
        assert aircraft.certified_mass_limits.mzfw == document["mzfw"]
        assert document["certification"]["issue"] is None or isinstance(
            document["certification"]["issue"], str
        )
        assert document["certification"]["issue_date"] is None or isinstance(
            document["certification"]["issue_date"], str
        )
        assert (
            aircraft.certification.issue_date == document["certification"]["issue_date"]
        )


def test_compact_migration_is_idempotent(records):
    for path, document in records:
        sidecar_path = SOURCE_ROOT / path.parent.name / f"{path.stem}.txt"
        sidecar = sidecar_path.read_text(encoding="utf-8")
        normalized, normalized_sidecar = normalize_bundle(document, sidecar)
        assert normalized == document
        assert normalized_sidecar == sidecar
        assert dump_document(normalized) == path.read_text(encoding="utf-8")


def test_pc24_manufacturer_tail_span_has_exact_sources():
    pc24 = load_aircraft("PC24")
    assert pc24.horizontal_tail.span == pytest.approx(6.8)
    notes = parse_source_notes(
        (SOURCE_ROOT / "turbofan/pc24.txt").read_text(encoding="utf-8")
    )
    record = notes["fields"]["horizontal_tail.span"]
    assert record["status"] == "manufacturer-published-planning"
    assert record["source"] == "pilatus_pc24_gsg_02484_i2r4"
    assert "Figure 0-1-1" in record["page_or_section"]


def test_a350_common_tail_uses_published_area_and_consistent_derived_geometry():
    a359 = load_aircraft("A359")
    a35k = load_aircraft("A35K")
    for aircraft in (a359, a35k):
        tail = aircraft.horizontal_tail
        assert tail.area == pytest.approx(82.0)
        assert tail.span == pytest.approx(18.79)
        assert tail.root_chord == pytest.approx(6.262168)
        assert tail.tip_chord == pytest.approx(2.465879)
        assert tail.taper_ratio == pytest.approx(
            tail.tip_chord / tail.root_chord, rel=2e-6
        )
        assert tail.area == pytest.approx(
            tail.span * (tail.root_chord + tail.tip_chord) / 2,
            rel=2e-6,
        )
        assert aircraft.vertical_tail.height == pytest.approx(9.42)

    notes = parse_source_notes(
        (SOURCE_ROOT / "turbofan/a35k.txt").read_text(encoding="utf-8")
    )
    area = notes["fields"]["horizontal_tail.area"]
    assert area["status"] == "manufacturer-published"
    assert area["source"] == "airbus_a350_common_htp_2016_02"
    assert area["previous_value"] == "85.707556 m2"


def test_piecewise_a350_1000_vertical_tail_keeps_its_break_definition():
    tail = load_aircraft("A35K").vertical_tail
    root = 7.833290
    break_chord = 5.685628
    tip = 3.046001
    lower_height = 4.399900
    upper_height = 9.42 - lower_height
    area = (
        lower_height * (root + break_chord) / 2 + upper_height * (break_chord + tip) / 2
    )
    chord_squared_integral = (
        lower_height * (root**2 + root * break_chord + break_chord**2) / 3
        + upper_height * (break_chord**2 + break_chord * tip + tip**2) / 3
    )
    assert tail.area == pytest.approx(area, rel=1e-6)
    assert tail.mac == pytest.approx(chord_squared_integral / area, rel=1e-6)
    assert tail.sweep is None


def test_new_vertical_tail_and_dihedral_priors_are_scoped():
    a333 = load_aircraft("A333")
    assert a333.vertical_tail.area == pytest.approx(45.174072)
    assert a333.vertical_tail.rudder_area_ratio == pytest.approx(0.268905)

    for code in ("B37M", "B38M", "B39M", "B3XM"):
        aircraft = load_aircraft(code)
        assert aircraft.vertical_tail.height == pytest.approx(7.248011)
        assert aircraft.vertical_tail.area == pytest.approx(26.941558)
        assert aircraft.horizontal_tail.dihedral == pytest.approx(7.68776)
        assert aircraft.vertical_tail.rudder_area_ratio is None


def test_fighter_planforms_come_from_nasa_geometry_tables():
    f15 = load_aircraft("F15")
    assert f15.wing.span == 13.05
    assert f15.wing.area == 56.61
    # The fin area is the total of the two fins; the chords are per fin, so
    # the per-fin height is not stored.
    assert f15.vertical_tail.area == 11.63
    assert f15.vertical_tail.height is None

    f16 = load_aircraft("F16")
    # Theoretical span; the USAF fact sheet span includes the tip missiles.
    assert f16.wing.span == pytest.approx(9.144)
    assert f16.wing.area == pytest.approx(27.870912)
    assert f16.horizontal_tail.dihedral == -10.0

    notes = parse_source_notes(
        (SOURCE_ROOT / "turbofan/f15.txt").read_text(encoding="utf-8")
    )
    record = notes["fields"]["vertical_tail.area"]
    assert record["status"] == "inferred-with-uncertainty"
    assert record["source"] == "nasa_tm_72861_f15_precision_controllability_1979_05"
    assert "two fins" in record["notes"]


def test_a320_keeps_tcds_values_and_plain_text_sources():
    aircraft = load_aircraft("A320")
    assert aircraft.mtow == 78000
    assert aircraft.mzfw == 62500
    assert aircraft.minimum_weight == 37230
    assert aircraft.certification.type_certificate == "EASA.A.064"
    assert aircraft.certification.source_id == "easa_a064_issue_63"

    notes = parse_source_notes(
        (SOURCE_ROOT / "turbofan/a320.txt").read_text(encoding="utf-8")
    )
    assert notes["fields"]["mtow"]["source"] == "easa_a064_issue_63"
    assert notes["fields"]["mtow"]["status"] == "certified-published"


def test_landing_and_zero_fuel_masses_do_not_exceed_takeoff_mass(records):
    errors = []
    for path, document in records:
        mtow, mlw, mzfw = document["mtow"], document["mlw"], document["mzfw"]
        if mtow is not None and mlw is not None and mlw > mtow:
            errors.append((path.stem, "mlw"))
        if mtow is not None and mzfw is not None and mzfw > mtow:
            errors.append((path.stem, "mzfw"))
    assert errors == []


def test_derived_geometry_matches_documented_formulas(records):
    for path, document in records:
        notes = parse_source_notes(
            (SOURCE_ROOT / path.parent.name / f"{path.stem}.txt").read_text(
                encoding="utf-8"
            )
        )
        wing = document["wing"]
        if wing["aspect_ratio"] is not None:
            assert wing["area"] is not None, path
            assert wing["span"] is not None, path
            expected = wing["span"] ** 2 / wing["area"]
            assert wing["aspect_ratio"] == pytest.approx(expected, rel=1e-6), path

        for name in ("wing", "horizontal_tail", "vertical_tail"):
            section = document[name]
            if section["taper_ratio"] is not None:
                assert section["root_chord"] is not None, path
                assert section["tip_chord"] is not None, path
                expected = section["tip_chord"] / section["root_chord"]
                assert section["taper_ratio"] == pytest.approx(expected, rel=2e-6), path

            if name != "wing" and all(
                section[field] is not None
                for field in ("area", "root_chord", "tip_chord")
            ):
                dimension = section["span" if name == "horizontal_tail" else "height"]
                formula = notes["fields"][f"{name}.area"].get("formula", "")
                if dimension is not None and "piecewise" not in formula:
                    expected_area = (
                        dimension * (section["root_chord"] + section["tip_chord"]) / 2
                    )
                    assert section["area"] == pytest.approx(expected_area, rel=2e-4), (
                        path
                    )

            if name != "wing" and section["mac"] is not None:
                assert section["root_chord"] is not None, path
                assert section["taper_ratio"] is not None, path
                taper = section["taper_ratio"]
                formula = notes["fields"][f"{name}.mac"].get("formula", "")
                if "piecewise" in formula:
                    continue
                expected_mac = (
                    (2 / 3)
                    * section["root_chord"]
                    * (1 + taper + taper**2)
                    / (1 + taper)
                )
                assert section["mac"] == pytest.approx(expected_mac, rel=5e-5), path


def test_geometry_render_keeps_the_sections_after_the_geometry_section():
    path = ROOT / "turbofan/a310.yml"
    note = (SOURCE_ROOT / "turbofan/a310.txt").read_text(encoding="utf-8")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    rendered = render_geometry_section(document, note, {})
    for header in (
        "OTHER PARAMETERS",
        "DRAG MODEL",
        "END DRAG MODEL",
        "SUBTYPE AND ENGINE DATABANK APPLICABILITY",
        "LEGACY PARAMETERS",
    ):
        assert f"\n{header}\n" in rendered


def test_flap_fields_of_the_old_schema_are_rejected_with_a_clear_message():
    with pytest.raises(ValueError, match="old schema: bf/b, cf/c"):
        _load_flaps({"type": "single-slotted", "bf/b": 0.6, "cf/c": 0.15})
    with pytest.raises(TypeError):
        Flaps("single-slotted", 21.1)
