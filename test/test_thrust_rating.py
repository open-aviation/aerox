"""Available-thrust model from certified engine ratings."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from aerox import get_available_aircraft, load_aircraft
from aerox.models import build_thrust_model
from aerox.models.thrust import rating as R

ENGINE_ROOT = Path("src/aerox/data/engines")
LBF = 4.4482216152605
FT = 0.3048

# Record engine names that use a type-certificate variant of another spelling.
RATING_PAIRS = {
    "AE3007A": "AE 3007A",
    "AE3007A1": "AE 3007A1",
    "AE3007A3": "AE 3007A3",
    "AE3007C": "AE 3007C",
    "CFM56-3-B1": "CFM56-3",
    "CFM56-3B-2": "CFM56-3B",
    "CFM56-3C-1": "CFM56-3C",
    "CFM56-5-A1": "CFM56-5-A1/F",
    "CFM56-5B3": "CFM56-5B3/P",
    "CFM56-5B8": "CFM56-5B8/P",
    "CFM56-5B9": "CFM56-5B9/P",
    "CFM56-5C3": "CFM56-5C3/P",
    "GEnx-1B75": "GEnx-1B75/P1",
    "TAY Mk611-8": "Tay 611-8",
    "TAY Mk620-15": "Tay 620-15",
    "TAY Mk650-15": "Tay 650-15",
    "TFE731-2-2B": "TFE731-2",
    "TFE731-2-3B": "TFE731-2",
    "HTF7000": "AS907-1-1A",
    "HTF7250G": "AS907-2-1G",
    "HTF7350": "AS907-2-1A",
    "Trent 553-61": "RB211 Trent 553-61",
    "Trent 556-61": "RB211 Trent 556-61",
    "Trent 768": "RB211-Trent 768-60",
    "Trent 772": "RB211-Trent 772-60",
    "Trent 875": "RB211 Trent 875-17",
    "Trent 877": "RB211 Trent 877-17",
    "Trent 884": "RB211 Trent 884-17",
    "Trent 892": "RB211 Trent 892-17",
    "Trent7000-72": "Trent 7000-72",
    "RB211-535E4": "RB211-535E4-37",
    "RB211-535E4B": "RB211-535E4-B-37",
    "FJ44-1AP-21": "FJ44-1AP",
    "F108-CF-100": "CFM56-2B",
}
# Record engine names that use an ICAO databank entry of another spelling.
ICAO_PAIRS = {
    "CFM56-5B3": "CFM56-5B3/P",
    "CFM56-5B5": "CFM56-5B5/P",
    "CFM56-5B6": "CFM56-5B6/P",
    "CFM56-5B7": "CFM56-5B7/P",
    "CFM56-5B8": "CFM56-5B8/P",
    "CFM56-5B9": "CFM56-5B9/P",
    "GEnx-1B75": "GEnx-1B75/P1",
}
# Record engine names without a type-certificate row and without an ICAO entry.
UNMATCHED = {
    "ATF3-6A-4C",
    "D-18T",
    "F100-PW-100",
    "F100-PW-200",
    "F405-RR-401",
    "GE90-75B",
    "GEnx-1B74",
    "J85-GE-5",
    "PW1919G-RC",
    "PW1921G-RC",
}


def _record_engines():
    names = set()
    for code in get_available_aircraft():
        engine = load_aircraft(code).engine
        if engine and str(engine.type).lower() == "turbofan":
            names |= {n for n in [engine.default, *engine.options] if n}
    return names


def _ratings():
    with (ENGINE_ROOT / "engine_ratings.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def _tcds_defaults():
    models = {}
    for code in get_available_aircraft():
        try:
            model = build_thrust_model(code)
        except ValueError:
            continue
        if model.rating_source == "tcds":
            models[code] = model
    return models


def test_engine_name_matching_is_explicit():
    names = _record_engines()
    rating = {n: R.rating_engine(n) for n in names}
    icao = {n: R.icao_engine(n) for n in names}
    assert {n: v for n, v in rating.items() if v and v != n} == RATING_PAIRS
    assert {n: v for n, v in icao.items() if v and v != n} == ICAO_PAIRS
    assert {n for n in names if not rating[n] and not icao[n]} == UNMATCHED
    # The record name was a typo for the type-certificate model.
    assert "LEAP-1B28BBJ1" in load_aircraft("B38M").engine.options
    assert R.match_engine("CFM56-5B4", ["CFM56-5B4/P", "CFM56-5B4"]) == "CFM56-5B4"
    assert R.match_engine("CFM56-5B4", ["CFM56-5B41"]) is None


def test_coverage_of_the_aircraft_records():
    sources = {"tcds": 0, "icao": 0, "error": 0}
    for code in get_available_aircraft():
        engine = load_aircraft(code).engine
        if not engine or str(engine.type).lower() != "turbofan":
            continue
        try:
            sources[build_thrust_model(code).rating_source] += 1
        except ValueError:
            sources["error"] += 1
    assert sources == {"tcds": 116, "icao": 1, "error": 5}


def test_static_thrust_equals_the_table_value():
    for code, model in _tcds_defaults().items():
        cold = model.flat_rating_temperatures["takeoff"] - 20
        total = model.max_takeoff(0.0, 0.0, cold)
        assert total == pytest.approx(model.n_engines * model.static_thrust, rel=1e-9)
        cold = model.flat_rating_temperatures["continuous"] - 20
        mct = model.max_continuous(0.0, 0.0, cold)
        assert mct == pytest.approx(model.n_engines * model.continuous_thrust, 1e-9)
    a320 = build_thrust_model("A320")
    assert a320.static_thrust == 120100.0
    assert a320.continuous_thrust == 108400.0
    assert a320.flat_rating_temperatures == {"takeoff": 30.0, "continuous": 10.0}


def test_flat_rating_and_monotonic_trends():
    model = build_thrust_model("B738")
    brk = model.flat_rating_temperatures["takeoff"]
    rated = model.max_takeoff(0.0, 0.0)
    cold = model.max_takeoff(0.0, 0.0, np.linspace(-40, brk - 10, 9))
    np.testing.assert_allclose(cold, rated, rtol=1e-6)
    assert model.max_takeoff(0.0, 0.0, brk) == pytest.approx(rated, rel=0.01)
    hot = model.max_takeoff(0.2, 0.0, brk + np.linspace(1, 40, 9))
    assert np.all(np.diff(hot) < 0)
    for mach, h in (
        (0.4, np.linspace(0, 13000, 27)),
        (0.78, np.linspace(6000, 13000, 15)),
    ):
        for rating in ("max_takeoff", "max_climb", "max_cruise", "max_continuous"):
            assert np.all(np.diff(getattr(model, rating)(mach, h)) < 0), rating
    for rating in ("max_takeoff", "max_climb", "max_cruise", "max_continuous"):
        warm = getattr(model, rating)(0.6, 9000.0, np.linspace(12, 40, 8))
        assert np.all(np.diff(warm) < 0), rating


def test_rating_order():
    mach = np.linspace(0.2, 0.85, 8)[:, None]
    h = np.linspace(0, 12500, 11)[None, :]
    for code, model in _tcds_defaults().items():
        to = model.max_takeoff(mach, h)
        continuous = model.max_continuous(mach, h)
        climb, cruise = model.max_climb(mach, h), model.max_cruise(mach, h)
        assert np.all(cruise < climb), code
        # Maximum continuous is never below maximum climb, and at sea level it
        # is the certified value.
        assert np.all(climb <= continuous * (1 + 1e-9)), code
        certified = model.continuous_thrust / model.static_thrust
        cold = model.max_continuous(mach[:, 0], 0.0, -30.0)
        cold_to = model.max_takeoff(mach[:, 0], 0.0, -30.0)
        assert cold == pytest.approx(certified * cold_to, rel=1e-9), code
        # A correction above 1 can lift maximum climb and maximum continuous
        # above the take-off rating evaluated at altitude.
        limit = to * max(model.correction, 1.0)
        assert np.all(continuous <= limit * (1 + 1e-9)), code
        assert np.all(model.idle(mach, h) < cruise), code


def test_correction_reproduces_the_published_point():
    model = build_thrust_model("A320")
    point = model.cruise_point
    assert point.engine == "CFM56-5B4" and point.thrust == pytest.approx(5020 * LBF)
    total = model.max_cruise(0.8, 35000 * FT)
    assert total == pytest.approx(2 * 5020 * LBF, rel=1e-9)
    assert 0.8 < model.correction < 0.9
    off = build_thrust_model("A320", correction=1.0)
    assert off.correction == 1.0
    # Only maximum climb and maximum cruise have the correction, and it fades to
    # 1 at sea level. Maximum continuous changes only where maximum climb
    # sets it.
    for rating in ("max_takeoff", "idle"):
        on, plain = getattr(model, rating), getattr(off, rating)
        assert on(0.8, 35000 * FT) == pytest.approx(plain(0.8, 35000 * FT), rel=1e-12)
    assert model.max_continuous(0.3, 0.0) == pytest.approx(off.max_continuous(0.3, 0.0))
    assert model.max_climb(0.3, 0.0) == pytest.approx(off.max_climb(0.3, 0.0))
    ratio = model.max_climb(0.8, 35000 * FT) / off.max_climb(0.8, 35000 * FT)
    assert ratio == pytest.approx(model.correction, rel=1e-12)
    # Points from sources that do not define a maximum cruise rating are not used.
    assert build_thrust_model("A333").cruise_point is None
    assert R.cruise_point_engine("CFM56-5A5") is None


def test_array_broadcasting():
    model = build_thrust_model("A20N")
    mach = np.array([0.3, 0.5, 0.78])
    h = np.array([[1000.0], [6000.0], [11000.0], [12000.0]])
    result = model.max_climb(mach, h, dT=np.array(5.0))
    assert result.shape == (4, 3)
    assert result[1, 2] == pytest.approx(model.max_climb(0.78, 6000.0, 5.0))


def test_jax_evaluation():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)
    model = build_thrust_model("A359")

    @jax.jit
    def climb(mach, h, dT):
        return model.thrust("max_climb", mach, h, dT, xp=jnp)

    args = (0.78, 10500.0, 12.0)
    assert float(climb(*args)) == pytest.approx(model.max_climb(*args), rel=1e-10)
    slope = float(jax.grad(climb, argnums=1)(*args))
    step = 1.0
    numeric = (
        model.max_climb(0.78, 10501.0, 12.0) - model.max_climb(0.78, 10499.0, 12.0)
    ) / (2 * step)
    assert slope == pytest.approx(numeric, rel=1e-4)
    assert np.isfinite(float(jax.grad(climb)(0.0 + 1e-9, 0.0, 0.0)))


def test_casadi_evaluation():
    casadi = pytest.importorskip("casadi")
    model = build_thrust_model("B738")
    mach, h, dT = casadi.SX.sym("mach"), casadi.SX.sym("h"), casadi.SX.sym("dT")
    for rating in R.RATINGS:
        f = casadi.Function(
            "f", [mach, h, dT], [model.thrust(rating, mach, h, dT, xp=casadi)]
        )
        for args in ((0.0, 0.0, 0.0), (0.78, 11500.0, 10.0), (0.4, 3000.0, 25.0)):
            expected = model.thrust(rating, *args)
            assert float(f(*args)) == pytest.approx(expected, rel=1e-10), rating


def test_engine_selection_and_errors():
    assert build_thrust_model("A320").engine == "CFM56-5B4"
    v2500 = build_thrust_model("a320", engine="v2527-a5")
    assert (v2500.engine, v2500.rating_source) == ("V2527-A5", "tcds")
    assert v2500.n_engines == 2 and build_thrust_model("B744").n_engines == 4
    assert v2500.bypass_ratio == pytest.approx(4.8)
    icao = build_thrust_model("B744", engine="RB211-524G")
    assert icao.rating_source == "icao" and "max_continuous_thrust" in icao.defaults
    rb211 = build_thrust_model("B752")
    assert (rb211.rating_source, rb211.document) == ("tcds", "EASA TCDS E.061 Issue 05")
    xwb = build_thrust_model("A359")
    assert "takeoff_flat_rating" in xwb.defaults
    assert xwb.thrust_definition == "net"
    with pytest.raises(ValueError, match="not an option"):
        build_thrust_model("A320", "GE90-115B")
    with pytest.raises(ValueError, match="no type-certificate rating"):
        build_thrust_model("A124")
    with pytest.raises(ValueError, match="rating must be"):
        xwb.thrust("max_go_around", 0.5, 0.0)
    with pytest.raises(ValueError, match="mach"):
        xwb.max_climb(-0.1, 0.0)


def test_overrides():
    base = build_thrust_model("A320", correction=1.0)
    model = build_thrust_model(
        "A320",
        static_thrust=100e3,
        bypass_ratio=6.0,
        flat_rating_temperatures={"takeoff": 20.0},
        correction=1.0,
    )
    assert model.static_thrust == 100e3
    assert model.continuous_thrust / 100e3 == pytest.approx(
        base.continuous_thrust / base.static_thrust
    )
    assert model.flat_rating_temperatures["takeoff"] == 20.0
    assert model.max_takeoff(0.0, 0.0, 5.0) == pytest.approx(2 * 100e3)
    user = build_thrust_model("A124", static_thrust=230e3, bypass_ratio=5.6)
    assert user.rating_source == "user"
    with pytest.raises(ValueError, match="flat_rating_temperatures"):
        build_thrust_model("A320", flat_rating_temperatures={"climb": 10.0})
    with pytest.raises(ValueError, match="correction"):
        build_thrust_model("A320", correction=-1.0)


def test_rating_table_is_generated_and_sourced():
    result = subprocess.run(
        [sys.executable, "tools/generate_engine_ratings.py", "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = _ratings()
    names = [row["engine"] for row in rows]
    assert len(names) == len(set(names)) == 537
    assert {row["takeoff_rating_type"] for row in rows} <= {"normal", "bump"}
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    documents = {str(s.get("document_number")) for s in ledger}
    assert {row["doc_id"] for row in rows} <= documents
    pw1130 = next(row for row in rows if row["engine"] == "PW1130G-JM")
    assert pw1130["mct_thrust_n"] == "135270"
    assert pw1130["doc_id"] == "EASA TCDS IM.E.093 Issue 14"


def test_max_cruise_points_are_sourced():
    with (ENGINE_ROOT / "engine_max_cruise.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    ids = {s["id"] for s in ledger}
    assert len(rows) == 127 and len({r["family"] for r in rows}) == 28
    assert {r["source"] for r in rows} <= ids
    assert {r["cross_check"] for r in rows if r["cross_check"]} <= ids
    assert len({r["engine"] for r in rows}) == len(rows)
    used = [r for r in rows if r["source"] in R.CORRECTION_SOURCES]
    assert len(used) == 25 and all(r["engine"].startswith("CFM56") for r in used)


def test_mach_trend_at_altitude_follows_the_engine_decks():
    # The open engine decks give 0.95 to 0.98 at Mach 0.6 and about 1.02 at
    # Mach 0.85, relative to Mach 0.8 at 30,000 to 39,000 ft.
    h = 35000 * FT
    for code in ("A320", "B738", "A359"):
        model = build_thrust_model(code, correction=1.0)
        climb = model.max_climb(np.array([0.6, 0.8, 0.85]), h)
        assert 0.93 < climb[0] / climb[1] < 0.99, code
        assert 1.0 < climb[2] / climb[1] < 1.04, code


def test_lapse_constants_match_the_fit():
    result = subprocess.run(
        [sys.executable, "tools/fit_thrust_lapse.py", "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with Path("sources/engines/deck-thrust-shapes.tsv").open(encoding="utf8") as f:
        rows = list(csv.DictReader((x for x in f if x[0] != "#"), delimiter="\t"))
    ledger = yaml.safe_load(Path("sources/sources.yml").read_text())["sources"]
    assert {r["source"] for r in rows} <= {s["id"] for s in ledger}
    assert {r["fit"] for r in rows} == {"yes", "no"}


def test_bypass_ratio_of_engine_outside_icao_databank():
    """The CFE738 has a type-certificate rating but no ICAO databank entry."""
    model = build_thrust_model("F2TH")
    assert model.rating_source == "tcds"
    assert model.bypass_ratio == pytest.approx(5.3)
    assert "bypass_ratio_of_literature" in model.defaults
    assert model.max_takeoff(0.0, 0.0) == pytest.approx(2 * 26325, rel=0.01)
    # A variant row has priority over a family row.
    assert build_thrust_model("C25C").bypass_ratio == pytest.approx(1.8)
    assert build_thrust_model("C525").bypass_ratio == pytest.approx(3.28)
    assert "bypass_ratio_estimate" in build_thrust_model("SF50").defaults


def test_new_airliner_default_ratings():
    assert build_thrust_model("C919").engine == "LEAP-1C28"
    assert build_thrust_model("AJ27").rating_source == "icao"
    md = build_thrust_model("MD83")
    assert md.static_thrust == round(21000 * LBF)
    assert md.apr_thrust == round(21700 * LBF)
    for code in ("B778", "B779"):
        model = build_thrust_model(code)
        assert model.engine == "GE9X-105B1A"
        assert model.static_thrust == round(110000 * LBF)
        assert model.bypass_ratio == 9.9
