"""Native fuel-flow equations and calibrated catalogue."""

from dataclasses import replace
import numpy as np
import pytest
from aerox import aero, load_aircraft
from aerox.models import FuelParameters, available_fuel_models, build_fuel_model


def test_calibrated_catalogue_and_engine_selection():
    variants = available_fuel_models()
    assert len(variants) == 20
    assert len({ty for ty, _ in variants}) == 16
    for ty, family in variants:
        model = build_fuel_model(ty, family)
        assert model.fuel_flow_kg_s(0.75, 9500.0, 80000.0) > 0
    assert (
        build_fuel_model("a320").parameters == build_fuel_model("A320", "").parameters
    )
    assert (
        build_fuel_model("b738").parameters
        == build_fuel_model("B738", "CFM56_7B").parameters
    )
    with pytest.raises(ValueError, match="available"):
        build_fuel_model("A320", "unknown")


def test_recovers_the_archived_cfm56_calibration_across_phases():
    # Independent float64 outputs of the original NeuralFuel teacher.
    model = build_fuel_model(load_aircraft("A320"), "cfm56_5b")
    altitude = np.array([11000.0, 9000.0, 4000.0])
    flow = model.fuel_flow_kg_s(
        [0.78, 0.71, 0.52],
        altitude,
        65000.0,
        static_temperature_k=np.maximum(aero.T0 + aero.beta * altitude, 216.65)
        + [6, 8, -4],
        sin_gamma=[0.0, 0.045, -0.09],
        acceleration_mps2=aero.g0 * np.array([0.0, 0.003, -0.005]),
    )
    np.testing.assert_allclose(
        flow, [0.692881789057909, 1.258437096696382, 0.12322194216404629], rtol=1e-10
    )


def test_thrust_interface_and_idle_floor():
    m = build_fuel_model("A320", "CFM56_5B")
    drag = m.drag_n(0.78, 0.0, np.log(65000.0))
    state = dict(mach=0.78, pressure_altitude_m=0.0)
    flow = m.fuel_flow_kg_s(**state, mass_kg=65000.0, sin_gamma=0.02)
    assert m.from_thrust(drag + 65000 * aero.g0 * 0.02, **state) == pytest.approx(flow)
    idle = m.parameters.n_engines * m.parameters.idle_ff_kgs
    assert m.from_thrust(-5e6, **state) == pytest.approx(idle)
    assert m.from_thrust(-5e6, static_temperature_k=300.0, **state) == pytest.approx(
        idle * np.sqrt(300 / aero.T0)
    )


def test_custom_engine_and_conditions():
    p = FuelParameters.from_engine("CFM56-5B4", 2, level=0.1, thrust_exp=0.2)
    model = build_fuel_model("A320", parameters=p)
    assert model.from_thrust(10000.0, mach=0.78, pressure_altitude_m=9000.0) > 0
    with pytest.raises(ValueError, match="mass_kg"):
        model.fuel_flow_kg_s(0.78, 9000.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        model.fuel_flow_kg_s(0.0, 9000.0, 60000.0)
    with pytest.raises(ValueError, match="engine"):
        build_fuel_model("A320", "v2500", parameters=p)
    with pytest.raises(ValueError, match="positive"):
        replace(p, n_engines=0)
    with pytest.raises(ValueError, match="Unknown engine"):
        FuelParameters.from_engine("?", 2)


def test_economy_planner_uses_the_actual_flight_condition():
    from aerox.fms import EconomyCruiseOptimizer
    from aerox.models import build_drag_model

    aircraft = load_aircraft("A320")
    model = build_fuel_model(aircraft, "cfm56_5b")
    opt = EconomyCruiseOptimizer(build_drag_model(aircraft), model, aircraft.wing.area)
    point = opt.optimize(
        mass_kg=65000.0, pressure_altitude_m=10000.0, static_temperature_k=226.0
    )
    assert point.fuel_flow_kg_s == pytest.approx(
        model.from_thrust(
            point.total_drag_n,
            mach=point.mach,
            pressure_altitude_m=10000.0,
            static_temperature_k=226.0,
        )
    )
