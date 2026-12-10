from pathlib import Path

import pytest

from aerox import Aircraft, get_available_aircraft, load_aircraft
from aerox.aircraft import (
    AircraftSubtype,
    Certification,
    CertifiedMassLimits,
    DragModelConfig,
    Engine,
    Fuselage,
    KinematicParameters,
    Pax,
    Tail,
    Wing,
    load_aircraft_from_dict,
)


def test_load_aircraft_from_dict_with_nested_sections():
    aircraft = load_aircraft_from_dict(
        {
            "aircraft": "ATR 72",
            "icao": "AT72",
            "mtow": 21500,
            "subtypes": [{"ATR 72-212A": "PW127M"}],
            "pax": {"max": 72},
            "fuselage": {"length": 27.2},
            "wing": {"span": 27.1, "t/c": 0.12},
            "horizontal_tail": {"span": 7.5, "area": 12.4},
            "vertical_tail": {"height": 3.2, "area": 8.1},
            "engine": {
                "type": "turboprop",
                "mount": "front wing leading mounted",
                "number": 2,
                "default": "PWC PW124B",
                "options": ["PWC PW124B"],
            },
            "drag": {
                "model": "aerox-geometry-drag-v2",
                "configuration": "clean",
                "geometry_tier": "D-class-scaled",
                "confidence": "low",
                "reference_altitude_ft": 20000.0,
                "reference_mach": 0.45,
                "reference_reynolds_per_m": 5.0e6,
                "span_efficiency_factor": 0.95,
                "unresolved_fraction_of_resolved_drag": 0.28,
                "wave_drag_model": None,
                "wave_drag_source_tier": "not-applicable",
                "wave_drag_confidence": "not-applicable",
                "wave_drag_technology_factor": None,
            },
            "kinematic": {"takeoff_distance_m": 1500, "cruise_range_nm": 1500},
        }
    )

    assert isinstance(aircraft, Aircraft)
    assert isinstance(aircraft.pax, Pax)
    assert isinstance(aircraft.fuselage, Fuselage)
    assert isinstance(aircraft.wing, Wing)
    assert isinstance(aircraft.horizontal_tail, Tail)
    assert isinstance(aircraft.vertical_tail, Tail)
    assert isinstance(aircraft.engine, Engine)
    assert isinstance(aircraft.subtypes[0], AircraftSubtype)
    assert aircraft.engines_for_subtype("ATR 72-212A") == ["PW127M"]
    assert aircraft.engines_for_subtype("ATR 72-600F") == []
    assert isinstance(aircraft.drag, DragModelConfig)
    assert aircraft.drag.model == "aerox-geometry-drag-v2"
    assert aircraft.drag.wave_drag_model is None
    assert isinstance(aircraft.kinematic, KinematicParameters)
    assert aircraft.icao == "AT72"
    assert aircraft.wing.t_c == 0.12
    assert aircraft.horizontal_tail.span == 7.5
    assert aircraft.vertical_tail.height == 3.2
    assert aircraft.kinematic.takeoff_distance_m == 1500


def test_get_available_aircraft_finds_nested_category_files():
    codes = get_available_aircraft()

    assert codes
    assert codes == sorted(codes)
    assert "AT72" in codes
    assert all(code == code.upper() for code in codes)


def test_aircraft_dictionary_without_drag_remains_compatible():
    aircraft = load_aircraft_from_dict({"aircraft": "Minimal", "icao": "MINI"})

    assert aircraft.drag is None


def test_load_aircraft_finds_turboprop_yaml_by_icao():
    aircraft = load_aircraft("at72")

    assert aircraft.aircraft == "ATR 72"
    assert aircraft.icao == "AT72"
    assert aircraft.mtow == 21500
    assert aircraft.engine is not None
    assert aircraft.engine.type == "turboprop"
    assert aircraft.kinematic is not None
    assert aircraft.kinematic.cruise_range_nm == 1500


def test_load_a320_certified_and_higher_order_data():
    aircraft = load_aircraft("A320")

    assert aircraft.aircraft == "Airbus A320-214"
    assert aircraft.mtow == 78000
    assert aircraft.wing is not None
    assert aircraft.wing.span == 34.10
    assert aircraft.wing.mac == 4.1935

    assert isinstance(aircraft.certification, Certification)
    assert aircraft.certification.model == "A320-214"
    assert aircraft.certification.type_certificate == "EASA.A.064"
    assert aircraft.certification.source_id == "easa_a064_issue_63"

    assert isinstance(aircraft.certified_mass_limits, CertifiedMassLimits)
    assert aircraft.certified_mass_limits.mzfw == 62500
    assert aircraft.certified_mass_limits.minimum_weight == 37230
    assert aircraft.geometry is None
    assert isinstance(aircraft.horizontal_tail, Tail)
    assert aircraft.horizontal_tail.area == pytest.approx(30.843428)
    assert aircraft.horizontal_tail.elevator_area_ratio == pytest.approx(0.31)
    assert isinstance(aircraft.vertical_tail, Tail)
    assert aircraft.vertical_tail.area == pytest.approx(21.514182)
    assert aircraft.vertical_tail.rudder_area_ratio == pytest.approx(0.299983)
    assert aircraft.aileron.span_limits == [0.784, 0.954]
    assert aircraft.rudder is None
    assert aircraft.mass_properties is None
    assert aircraft.engines_for_subtype("A320-214") == [
        "CFM56-5B4",
        "CFM56-5B4/2",
    ]
    assert aircraft.engine.default == "CFM56-5B4"
    assert aircraft.drag.wave_drag_model == "aerox-korn-lock-wave-v1"
    assert aircraft.drag.wave_drag_technology_factor == pytest.approx(0.95)
    assert aircraft.data_provenance["field_sources"]["mtow"] == ["easa_a064_issue_63"]


def test_load_aircraft_raises_for_unknown_icao():
    with pytest.raises(FileNotFoundError):
        load_aircraft("NOPE")


def test_custom_data_dir_can_use_flat_or_nested_layout(tmp_path: Path):
    flat_file = tmp_path / "test.yml"
    flat_file.write_text("aircraft: Test Aircraft\nicao: TEST\nmtow: 123\n")

    nested_dir = tmp_path / "turboprop"
    nested_dir.mkdir()
    nested_file = nested_dir / "nest.yml"
    nested_file.write_text("aircraft: Nested Aircraft\nicao: NEST\nmtow: 456\n")

    assert load_aircraft("TEST", data_dir=tmp_path).mtow == 123
    assert load_aircraft("NEST", data_dir=tmp_path).mtow == 456
    assert get_available_aircraft(data_dir=tmp_path) == ["NEST"]
