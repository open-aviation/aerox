import numpy as np
import pytest

from aerox import get_available_aircraft, load_aircraft
from aerox.plot import aircraft_geometry


def test_geometry_builds_for_every_aircraft():
    for code in get_available_aircraft():
        geometry = aircraft_geometry(load_aircraft(code))
        names = {part.name for part in geometry.parts}
        assert {"fuselage", "wing", "horizontal_tail", "vertical_tail"} <= names
        points = geometry.points()
        assert np.all(np.isfinite(points)), code


def test_geometry_matches_the_record_span_and_length():
    aircraft = load_aircraft("A320")
    points = aircraft_geometry(aircraft).points()
    assert np.ptp(points[:, 1]) == pytest.approx(aircraft.wing.span, rel=0.01)
    assert points[:, 0].max() == pytest.approx(aircraft.fuselage.length, rel=0.01)


def test_three_view_and_3d_view_draw():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aerox.plot import three_view, view_3d

    for code in ("A320", "AT72", "C172"):
        aircraft = load_aircraft(code)
        plt.close(three_view(aircraft))
        plt.close(view_3d(aircraft))


def test_write_viewer_embeds_the_selected_aircraft(tmp_path):
    from aerox.plot import write_viewer

    path = tmp_path / "viewer.html"
    write_viewer(path, [load_aircraft("A320"), load_aircraft("AT72")])
    html = path.read_text(encoding="utf-8")
    for key in (
        "__AIRCRAFT_DATA__",
        "__PART_COLORS__",
        "__RECORD_TEXT__",
        "__SOURCES__",
    ):
        assert key not in html
    assert '"A320":' in html and '"AT72":' in html
    assert "three@0.160.0" in html


def test_viewer_record_rows_carry_values_and_source_notes():
    from aerox.plot import _record_rows

    rows = {row[0]: row for row in _record_rows(load_aircraft("A320"))}
    assert rows["mtow"][1:5] == [
        78000,
        "kg",
        "certified-published",
        "easa_a064_issue_63",
    ]
    assert rows["wing.t/c"][1] > 0
    assert rows["flaps.settings.FULL.flap_angle_deg"][1] == 35
    assert rows["subtypes.A320-214"][1] == "CFM56-5B4, CFM56-5B4/2"
    assert rows["kinematic.cruise_mach"][3] == ""
    assert not any(path.startswith("data_provenance") for path in rows)
    assert not any(path.endswith(".source_id") for path in rows)
    # Details of the source note, and empty fields with their search record
    assert rows["wing.span"][5]["page_or_section"] == "A320 principal dimensions"
    assert rows["wing.tip_chord"][1] is None
    assert rows["wing.tip_chord"][3] == "unresolved"
    assert "reason_unavailable" in rows["wing.tip_chord"][5]
    assert rows["rudder.chord_ratio"][1:5] == [None, "", "", ""]


def test_viewer_header_and_source_documents():
    from aerox.plot import _record_header, _source_documents

    aircraft = load_aircraft("A320")
    header = _record_header(aircraft)
    assert header["reviewed"] == "2026-11-24"
    assert ["Type certificate", "EASA.A.064"] in header["scope"]
    documents = _source_documents([aircraft])
    title, _, url = documents["easa_a064_issue_63"]
    assert "EASA.A.064" in title and url.startswith("https://")


def test_write_viewer_keeps_each_note_text_once(tmp_path):
    import json
    import re

    from aerox.plot import write_viewer

    path = tmp_path / "viewer.html"
    write_viewer(path, [load_aircraft("A320"), load_aircraft("A321")])
    html = path.read_text(encoding="utf-8")
    text = json.loads(re.search(r"const TEXT = (.*);", html).group(1))
    assert len(text) == len(set(text))
    assert "page_or_section" in text


def test_control_surfaces_follow_the_record():
    geometry = aircraft_geometry(load_aircraft("A320"))
    controls = {c["name"]: c for c in geometry.controls}
    assert set(controls) == {"flap", "slat", "aileron", "spoiler", "elevator", "rudder"}
    # Flap stations, area and served area ratio are in the record.
    assert not controls["flap"]["approximate"]
    rows = {row[0]: row for row in geometry.details["flap"]["rows"]}
    assert rows["Chord ratio"][1] == pytest.approx(21.1 / (0.69 * 122.0), rel=0.03)
    assert rows["Chord ratio"][3] == "derived"
    # No slat chord or stations in the record: drawn with defaults.
    assert controls["slat"]["approximate"]
    # Aileron stations and chord ratio are in the record.
    assert not controls["aileron"]["approximate"]
    # Spoiler stations and chord ratio are in the record.
    assert not controls["spoiler"]["approximate"]
    rows = {row[0]: row for row in geometry.details["elevator"]["rows"]}
    assert rows["Chord ratio"][1] == pytest.approx(0.31)
    # A380 settings supply the slat angles, and stations bound the flaps.
    geometry = aircraft_geometry(load_aircraft("A388"))
    controls = {c["name"]: c for c in geometry.controls}
    assert set(controls) == {"flap", "slat", "aileron", "spoiler", "rudder"}
    # Spoiler stations from the record, chord ratio from the drawing rule.
    rows = {row[0]: row for row in geometry.details["spoiler"]["rows"]}
    assert rows["Span limits η"][3] == "record"
    assert rows["Chord ratio"][3] == "drawing rule"
    assert controls["spoiler"]["approximate"]
    # Without flap stations, the drawn flaps end at the recorded aileron.
    aircraft = load_aircraft("B738")
    aircraft.flaps.eta_outboard = None
    rows = {row[0]: row for row in aircraft_geometry(aircraft).details["flap"]["rows"]}
    assert rows["Outboard station η"][1] == pytest.approx(0.617)
    assert not aircraft_geometry(load_aircraft("SF34")).controls


def test_lever_positions_are_labels_without_implied_angles():
    from aerox.plot import viewer_data

    data = viewer_data([load_aircraft("B738"), load_aircraft("B788")])
    assert data["B738"]["settings"] == []
    rows = dict((r[0], r[1]) for r in data["B738"]["details"]["flap"]["rows"])
    assert rows["Lever positions"] == "UP, 1, 2, 5, 10, 15, 25, 30, 40"
    assert data["B788"]["settings"] == [["1", 0, None]]
    assert "slat" in data["B788"]["details"]


@pytest.mark.parametrize("code", ["BCS1", "BCS3"])
def test_a220_viewer_controls_and_settings(code):
    from aerox.plot import viewer_data

    aircraft = load_aircraft(code)
    assert aircraft.flaps.type == "fowler"
    data = viewer_data([aircraft])[code]
    controls = {c["name"] for c in data["controls"]}
    assert controls == {"flap", "slat", "aileron", "spoiler", "elevator", "rudder"}
    assert data["settings"] == [
        ["1", 0, 21],
        ["2", 10, 21],
        ["3", 15, 21],
        ["4", 25, 24],
        ["5", 37, 27],
    ]


def test_control_surfaces_lie_on_their_surfaces():
    host = {
        "flap": "wing",
        "slat": "wing",
        "aileron": "wing",
        "spoiler": "wing",
        "elevator": "horizontal_tail",
        "rudder": "vertical_tail",
    }
    for code in get_available_aircraft():
        geometry = aircraft_geometry(load_aircraft(code), coarse=True)
        parts = {part.name: part for part in geometry.parts}
        for control in geometry.controls:
            points = np.vstack(parts[host[control["name"]]].faces)
            lo, hi = points.min(0), points.max(0)
            tol = 0.02 * (hi - lo).max()
            for panel in control["panels"]:
                # Viewer axes (x aft, y up, z to the left) back to x, y, z.
                c = np.array(panel["c"])
                xyz = np.column_stack([c[:, 0], -c[:, 2], c[:, 1]])
                assert np.all(xyz >= lo - tol) and np.all(xyz <= hi + tol), code
                # Leading-edge corners ahead of the trailing-edge corners.
                assert np.all(c[[0, 1], 0] < c[[3, 2], 0]), code


@pytest.mark.parametrize(
    "code", ["C919", "AJ27", "MD81", "MD82", "MD83", "MD87", "MD88", "MD90"]
)
def test_control_geometry_does_not_imply_slat_angles(code):
    from aerox.plot import viewer_data

    aircraft = load_aircraft(code)
    data = viewer_data([aircraft])[code]
    assert {c["name"] for c in data["controls"]} == {
        "flap",
        "slat",
        "aileron",
        "spoiler",
        "elevator",
        "rudder",
    }
    if code in {"C919", "AJ27"}:
        assert data["settings"] == []
    else:
        assert aircraft.flaps.eta_outboard == aircraft.aileron.span_limits[0]
        assert [angle for _, angle, _ in data["settings"]] == [0, 11, 15, 28, 40]
        for name, _, slat in data["settings"]:
            assert aircraft.flaps.settings[name].slats_extended is True
            assert slat is None


@pytest.mark.parametrize("code", ["DH8B", "DH8C"])
def test_dash8_control_surface_hosts(code):
    geometry = aircraft_geometry(load_aircraft(code))
    rows = {r[0]: r[1] for r in geometry.details["wing"]["rows"]}
    assert rows["Position"] == "high wing"
    assert "T-tail" in geometry.details["horizontal_tail"]["title"]
    assert {"aileron", "spoiler", "rudder", "elevator"} <= {
        control["name"] for control in geometry.controls
    }
