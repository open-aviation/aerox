"""Calibrated fuel model and its catalogue."""

import numpy as np
import pytest
from aerox import aero, load_aircraft
from aerox.models import available_fuel_models, build_fuel_model


def test_every_calibration_builds_and_gives_positive_flow():
    variants = available_fuel_models()
    assert len(variants) == 36
    assert len({ty for ty, _ in variants}) == 28
    for ty, _ in variants:
        assert build_fuel_model(ty).fuel_flow(0.75, 9500.0, 80000.0) > 0


def test_steady_cruise_defaults():
    types = (
        "A319 A320 A321 B38M B39M B737 B738 B739 B744 B748 B752 B763 B764 "
        "B788 B789 B78X E170 E190 E195 E75L E75S"
    )
    for code in types.split():
        assert build_fuel_model(code).calibration == "mixed"
    assert build_fuel_model("A321").tsfc == pytest.approx(1.836899863534432e-5)
    assert build_fuel_model("B738").tsfc == pytest.approx(1.8916239624410463e-5)
    assert build_fuel_model("B772").tsfc == pytest.approx(1.5756368642448452e-5)
    for code in ("B37M", "B773"):
        with pytest.raises(ValueError, match="tsfc="):
            build_fuel_model(code)


def test_engine_selection():
    assert build_fuel_model("a320").calibration == "mixed"
    assert build_fuel_model("a320").engine is None
    cfm = build_fuel_model("A320", "cfm56-5b4")
    assert (cfm.engine, cfm.calibration) == ("CFM56-5B4", "cfm56_5b")
    assert build_fuel_model("A320", "V2527-A5").calibration == "v2500"
    assert build_fuel_model("A20N", "LEAP-1A26").calibration == "leap_1a"
    assert build_fuel_model("A21N").calibration == "pw1100g"
    b738 = build_fuel_model("B738", "CFM56-7B26")
    assert (b738.engine, b738.calibration) == ("CFM56-7B26", "cfm56_7b")
    # A mixed-fleet fit covers every engine option of the type.
    assert build_fuel_model("B772", "GE90-85B").calibration == "mixed"
    assert build_fuel_model("B744").n_engines == 4
    with pytest.raises(ValueError, match="not an option"):
        build_fuel_model("A320", "GE90-115B")
    assert build_fuel_model("A319", "V2522-A5").calibration == "mixed"
    assert build_fuel_model("A319", "CFM56-5B7").calibration == "cfm56_5b"
    with pytest.raises(ValueError, match="tsfc="):
        build_fuel_model("A388")


def test_recovers_the_archived_cfm56_calibration_across_phases():
    # Independent float64 outputs of the archived reference calibration.
    model = build_fuel_model(load_aircraft("A320"), "CFM56-5B4")
    altitude = np.array([11000.0, 9000.0, 4000.0])
    mach = np.array([0.78, 0.71, 0.52])
    dT = np.array([6.0, 8.0, -4.0])
    temperature = np.maximum(aero.T0 + aero.beta * altitude, 216.65) + dT
    tas = mach * np.sqrt(aero.gamma * aero.R * temperature)
    flow = model.fuel_flow(
        mach,
        altitude,
        65000.0,
        vs=tas * np.array([0.0, 0.045, -0.09]),
        acc=aero.g0 * np.array([0.0, 0.003, -0.005]),
        dT=dT,
    )
    np.testing.assert_allclose(
        flow, [0.692881789057909, 1.258437096696382, 0.12322194216404629], rtol=1e-10
    )


def test_thrust_interface_and_idle_floor():
    m = build_fuel_model("A320", "CFM56-5B4")
    drag = m.drag_n(0.78, 0.0, np.log(65000.0))
    tas = 0.78 * np.sqrt(aero.gamma * aero.R * aero.T0)
    flow = m.fuel_flow(0.78, 0.0, 65000.0, vs=0.02 * tas)
    thrust = drag + 65000 * aero.g0 * 0.02
    assert m.fuel_flow_at_thrust(thrust, 0.78, 0.0) == pytest.approx(flow)
    idle = m.n_engines * m.idle_fuel_flow
    assert m.fuel_flow_at_thrust(-5e6, 0.78, 0.0) == pytest.approx(idle)
    assert m.fuel_flow_at_thrust(-5e6, 0.78, 0.0, dT=300.0 - aero.T0) == (
        pytest.approx(idle * np.sqrt(300 / aero.T0))
    )


def test_overrides_and_input_checks():
    base = build_fuel_model("A320", "CFM56-5B4")
    model = build_fuel_model("A320", "CFM56-5B4", tsfc=2 * base.tsfc)
    assert model.calibration is None
    # The powered flow doubles; the smooth idle limit changes the total slightly.
    args = (0.78, np.log(0.22), np.log(65000.0), 0.0, 0.0, np.log(0.76))
    powered = model.log_flow_parts(*args)[1] - base.log_flow_parts(*args)[1]
    assert powered == pytest.approx(np.log(2.0))
    # An uncalibrated engine takes idle flow and cruise thrust from the engine table.
    custom = build_fuel_model("A319", "V2522-A5", tsfc=1.8e-5)
    assert custom.calibration is None and custom.idle_fuel_flow > 0
    assert custom.fuel_flow(0.78, 11000.0, 60000.0) > 0
    with pytest.raises(ValueError, match="mass"):
        base.fuel_flow(0.78, 9000.0, 0.0)
    with pytest.raises(ValueError, match="speed"):
        base.fuel_flow(0.0, 9000.0, 60000.0)
    with pytest.raises(ValueError, match="vs"):
        base.fuel_flow(0.5, 9000.0, 60000.0, vs=500.0)
    with pytest.raises(ValueError, match="tsfc"):
        build_fuel_model("A320", tsfc=-1.0)


def test_log_flow_parts_scales_with_the_tsfc_factor():
    m = build_fuel_model("B77W")
    args = (0.84, np.log(0.25), np.log(280e3), 0.0, 0.0, np.log(0.75))
    total, powered, _ = m.log_flow_parts(*args)
    _, scaled, _ = m.log_flow_parts(*args, log_tsfc_factor=0.1)
    assert scaled - powered == pytest.approx(0.1)
    assert total >= powered


def test_economy_planner_uses_the_actual_flight_condition():
    from aerox.fms import EconomyCruiseOptimizer
    from aerox.models import build_drag_model

    aircraft = load_aircraft("A320")
    model = build_fuel_model(aircraft, "CFM56-5B4")
    opt = EconomyCruiseOptimizer(build_drag_model(aircraft), model, aircraft.wing.area)
    point = opt.optimize(
        mass_kg=65000.0, pressure_altitude_m=10000.0, static_temperature_k=226.0
    )
    isa = aero.T0 + aero.beta * 10000.0
    assert point.fuel_flow_kg_s == pytest.approx(
        model.fuel_flow_at_thrust(
            point.total_drag_n, point.mach, 10000.0, dT=226.0 - isa
        )
    )


@pytest.mark.parametrize("dT", [-10.0, 0.0, 10.0])
def test_tas_flow_matches_calibration_outside_transition(dT):
    model = build_fuel_model("A320")
    h = np.array([0.0, 8000.0, 10999.0, 11001.0, 12000.0])
    tas = np.array([130.0, 200.0, 230.0, 230.0, 240.0])
    temperature = np.maximum(aero.T0 + aero.beta * h, 216.65) + dT
    mach = tas / np.sqrt(aero.gamma * aero.R * temperature)
    inputs = dict(vs=np.array([5.0, 1.0, 0.0, -1.0, -4.0]), acc=0.01, dT=dT)
    expected = model.fuel_flow(mach, h, 65000.0, **inputs)
    actual = model.fuel_flow(tas=tas, h=h, mass=65000.0, smooth=True, **inputs)
    np.testing.assert_allclose(actual, expected, rtol=2e-13)


@pytest.mark.parametrize("h", [10999.0, 11000.0, 11001.0])
def test_tas_flow_has_continuous_slope_and_curvature(h):
    model = build_fuel_model("A320")
    # Independent one-sided second-order stencils at the join and both edges.
    step = 0.01

    def derivatives(dx):
        a, b, c, d = model.fuel_flow(
            tas=230.0, h=h + dx * np.arange(4), mass=65000.0, vs=1.0, smooth=True
        )
        return (-3 * a + 4 * b - c) / (2 * dx), (2 * a - 5 * b + 4 * c - d) / dx**2

    left, right = derivatives(-step), derivatives(step)
    np.testing.assert_allclose(left, right, atol=2e-9, rtol=0)


def test_tas_transition_preserves_fuel_scale():
    model = build_fuel_model("A320")
    h = np.linspace(10999.0, 11001.0, 101)
    tas = 230.0
    mach = tas / np.sqrt(
        aero.gamma * aero.R * np.maximum(aero.T0 + aero.beta * h, 216.65)
    )
    sharp = model.fuel_flow(mach, h, 65000.0)
    smooth = model.fuel_flow(tas=tas, h=h, mass=65000.0, smooth=True)
    np.testing.assert_allclose(smooth, sharp, rtol=3e-6)


def test_speed_choice_and_required_inputs():
    fuel = build_fuel_model("A320")
    for inputs in (
        {},
        dict(mach=0.78, tas=230.0),
        dict(speed=230.0, tas=230.0),
        dict(speed=0.78, mach=0.78),
    ):
        with pytest.raises(ValueError, match="exactly one"):
            fuel.fuel_flow(h=11000.0, mass=65000.0, **inputs)
    for inputs in (dict(h=11000.0), dict(mass=65000.0)):
        with pytest.raises(TypeError, match="required"):
            fuel.fuel_flow(tas=230.0, **inputs)
    for tas in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="tas"):
            fuel.fuel_flow(tas=tas, h=11000.0, mass=65000.0)
    with pytest.raises(ValueError, match="vs"):
        fuel.fuel_flow(tas=200.0, h=9000.0, mass=65000.0, vs=201.0)


@pytest.mark.parametrize("smooth", [False, True])
def test_same_flow_from_mach_and_tas(smooth):
    fuel = build_fuel_model("A320")
    h = [9000.0, 11000.0, 12000.0]
    isa = np.array([aero.T0 + aero.beta * 9000.0, 216.65, 216.65])
    if smooth:
        isa[1] -= aero.beta * 0.1875
    tas = 0.78 * np.sqrt(aero.gamma * aero.R * (isa + 5.0))
    options = dict(vs=1.0, dT=5.0, smooth=smooth)
    expected = fuel.fuel_flow(mach=0.78, h=h, mass=65000.0, **options)
    actual = fuel.fuel_flow(tas=tas.tolist(), h=h, mass=65000.0, **options)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_speed_inference_per_element_and_explicit_units():
    flow = build_fuel_model("A320").fuel_flow
    args = dict(h=10000.0, mass=65000.0)
    assert flow(230.0, 10000.0, 65000.0) == pytest.approx(flow(tas=230.0, **args))
    assert flow(speed=0.78, **args) == pytest.approx(flow(mach=0.78, **args))
    speeds = [0.78, 230.0, 1.99, 2.0]
    expected = [
        flow(mach=0.78, **args),
        flow(tas=230.0, **args),
        flow(mach=1.99, **args),
        flow(tas=2.0, **args),
    ]
    np.testing.assert_allclose(flow(speed=speeds, **args), expected)
    assert flow(mach=2.0, **args) != pytest.approx(flow(speed=2.0, **args))
    assert flow(tas=1.99, **args) != pytest.approx(flow(speed=1.99, **args))


def test_aj27_variants_share_the_icao_fuel_row():
    aircraft = load_aircraft("AJ27")
    for engine in ("CF34-10A16", "CF34-10A16-C", "CF34-10A16-D"):
        model = build_fuel_model(aircraft, engine=engine, tsfc=1.6e-5)
        assert model.calibration is None
        assert model.fuel_flow(0.7, 9000, 35000) > 0
