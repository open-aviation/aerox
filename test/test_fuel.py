"""Calibrated fuel model and its catalogue."""

import numpy as np
import pytest
from aerox import aero, load_aircraft
from aerox.models import available_fuel_models, build_fuel_model


def test_every_calibration_builds_and_gives_positive_flow():
    variants = available_fuel_models()
    assert len(variants) == 20
    assert len({ty for ty, _ in variants}) == 16
    for ty, _ in variants:
        assert build_fuel_model(ty).fuel_flow(0.75, 9500.0, 80000.0) > 0


def test_engine_selection():
    assert build_fuel_model("a320").calibration == "mixed"
    assert build_fuel_model("a320").engine is None
    cfm = build_fuel_model("A320", "cfm56-5b4")
    assert (cfm.engine, cfm.calibration) == ("CFM56-5B4", "cfm56_5b")
    assert build_fuel_model("A320", "V2527-A5").calibration == "v2500"
    assert build_fuel_model("A20N", "LEAP-1A26").calibration == "leap_1a"
    # The default engine of the record when the type has no mixed-fleet fit.
    b738 = build_fuel_model("B738")
    assert (b738.engine, b738.calibration) == ("CFM56-7B26", "cfm56_7b")
    # A mixed-fleet fit covers every engine option of the type.
    assert build_fuel_model("B772", "GE90-85B").calibration == "mixed"
    assert build_fuel_model("B744").n_engines == 4
    with pytest.raises(ValueError, match="not an option"):
        build_fuel_model("A320", "GE90-115B")
    with pytest.raises(ValueError, match="tsfc="):
        build_fuel_model("A319", "V2522-A5")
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
    with pytest.raises(ValueError, match="mach"):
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
