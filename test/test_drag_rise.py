"""Drag-rise term of the wave drag above the record cruise Mach."""

import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from aerox import get_available_aircraft, load_aircraft
from aerox.models.drag import (
    DragCondition,
    TransonicGeometryDragModel,
    build_drag_model,
)
from aerox.models.drag.polar import ParabolicDragPolar, ParabolicWaveDragModel
from aerox.models.drag.wave import (
    DRAG_RISE_COEFFICIENT,
    DRAG_RISE_ONSET_MARGIN,
    KornLockWaveDrag,
)
from aerox.models.fuel import build_fuel_model

K, G = DRAG_RISE_COEFFICIENT, DRAG_RISE_ONSET_MARGIN


def _wave_models():
    for code in get_available_aircraft():
        aircraft = load_aircraft(code)
        model = build_drag_model(aircraft)
        if isinstance(model, TransonicGeometryDragModel):
            yield code, aircraft, model


WAVE_MODELS = list(_wave_models())


def test_constants():
    assert (K, G) == (30.0, 0.075)


@pytest.mark.parametrize("code, aircraft, model", WAVE_MODELS, ids=lambda v: v)
def test_term_is_zero_up_to_the_cruise_mach_and_cubic_above(code, aircraft, model):
    cruise = float(aircraft.drag.reference_mach)
    onset = cruise if aircraft.mmo is None else max(cruise, aircraft.mmo - G)
    assert model.drag_rise_onset_mach == pytest.approx(onset, abs=1e-12)
    assert model.expression().drag_rise_onset_mach == model.drag_rise_onset_mach

    top = model.maximum_mach
    mach = np.r_[np.linspace(0.3, cruise, 12), np.linspace(cruise, top, 12)]
    cl = np.array([0.0, 0.5, 1.0])[:, None]
    b = model.breakdown(cl, mach[None, :], 6e6)
    expected = K * np.maximum(mach - onset, 0.0) ** 3
    np.testing.assert_allclose(b.drag_rise, np.broadcast_to(expected, b.wave.shape))
    assert np.all(b.drag_rise[:, mach <= cruise] == 0.0)
    lock = 20.0 * np.maximum(mach - b.critical_mach, 0.0) ** 4
    np.testing.assert_allclose(b.wave, lock + expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        model.expression().drag_rise(mach), expected, rtol=1e-12, atol=0.0
    )


def test_value_and_slope_are_continuous_at_the_onset():
    model = build_drag_model(load_aircraft("A320"))
    expression = model.expression()
    onset = model.drag_rise_onset_mach
    for step in (1e-3, 1e-4):
        above = float(expression.drag_rise(onset + step))
        assert above == pytest.approx(K * step**3, rel=1e-6)
        # Slope 3 K (M - onset)^2 tends to zero at the onset, as below it.
        assert above / step < 3 * K * step
        assert float(expression.drag_rise(onset - step)) == 0.0
    reynolds = 6e6
    h = 1e-5
    left = (model.cd(0.5, onset, reynolds) - model.cd(0.5, onset - h, reynolds)) / h
    right = (model.cd(0.5, onset + h, reynolds) - model.cd(0.5, onset, reynolds)) / h
    assert float(right) == pytest.approx(float(left), rel=1e-3)


def test_onset_limit_for_a_large_gap_and_without_mmo():
    aircraft = load_aircraft("B733")
    cruise, mmo = float(aircraft.drag.reference_mach), float(aircraft.mmo)
    assert mmo - cruise > G
    model = build_drag_model(aircraft)
    assert model.drag_rise_onset_mach == pytest.approx(mmo - G)
    b = model.breakdown(0.5, mmo, 6e6)
    assert float(b.drag_rise) == pytest.approx(K * G**3, rel=1e-12)

    without_mmo = build_drag_model(replace(aircraft, mmo=None))
    assert without_mmo.drag_rise_onset_mach == cruise
    mach = cruise + 0.05
    assert float(without_mmo.breakdown(0.5, mach, 6e6).drag_rise) == pytest.approx(
        K * 0.05**3
    )


def test_scalar_and_parabolic_paths_include_the_term():
    model = build_drag_model(load_aircraft("B744"))
    for mach in (0.8, 0.85, 0.9, 0.92):
        condition = DragCondition(mach, 5e6)
        assert model._drag_coefficient_scalar(0.5, condition) == pytest.approx(
            float(model.cd(0.5, condition=condition)), rel=1e-12
        )
    wave = KornLockWaveDrag(math.radians(25.0), 0.12, drag_rise_onset_mach=0.78)
    polar = ParabolicWaveDragModel(ParabolicDragPolar(0.02, 0.04), wave)
    condition = DragCondition(0.82, 5e6)
    vector = float(polar.cd(0.5, condition=condition))
    assert polar._drag_coefficient_scalar(0.5, condition) == pytest.approx(vector)
    no_rise = ParabolicWaveDragModel(
        ParabolicDragPolar(0.02, 0.04), replace(wave, drag_rise_onset_mach=None)
    )
    assert vector - float(no_rise.cd(0.5, condition=condition)) == pytest.approx(
        K * 0.04**3
    )
    with pytest.raises(ValueError, match="onset"):
        replace(wave, drag_rise_onset_mach=1.2)


def test_drag_above_the_cruise_mach_regression():
    # Mach 0.9 and Reynolds number 5e6 per metre: release 0.9 gave 0.033848,
    # the drag-rise term adds 30 (0.9 - 0.85)^3 = 0.00375.
    model = build_drag_model(load_aircraft("B744"))
    b = model.breakdown(0.5, 0.9, 5e6)
    assert float(b.drag_rise) == pytest.approx(K * (0.9 - 0.85) ** 3, rel=1e-12)
    assert float(b.total) == pytest.approx(0.037598017211616, rel=1e-9)


# Fuel flow in kg/s of release 0.9, before the drag-rise term, at 10,668 m
# ISA with 0.8 MTOW, and at 11,887 m ISA + 5 K with 0.7 MTOW.
FUEL_AT_CRUISE = {
    ("A320", 0.79): (0.6807512551501314, 0.6004061046068567),
    ("A320", 0.76): (0.6531286822799597, 0.5772121736475412),
    ("B738", 0.79): (0.706038544043125, 0.6227122553971963),
    # B77W and A359: values with the sourced wing chords and the matching
    # calibration.
    ("B77W", 0.84): (2.3143144977930574, 2.0668989791762717),
    ("A359", 0.85): (1.6943984225524928, 1.4909890543713689),
    ("B744", 0.85): (3.0873874815874798, 2.765959022828619),
    ("B744", 0.82): (2.9547372886217675, 2.6441767338279014),
}


@pytest.mark.parametrize("key", FUEL_AT_CRUISE, ids=str)
def test_fuel_flow_at_and_below_the_cruise_mach_is_unchanged(key):
    code, mach = key
    aircraft = load_aircraft(code)
    assert mach <= aircraft.drag.reference_mach
    model = build_fuel_model(code)
    expected = FUEL_AT_CRUISE[key]
    assert float(model.fuel_flow(mach, 10668.0, 0.8 * aircraft.mtow)) == (
        pytest.approx(expected[0], rel=1e-12)
    )
    assert float(model.fuel_flow(mach, 11887.0, 0.7 * aircraft.mtow, dT=5.0)) == (
        pytest.approx(expected[1], rel=1e-12)
    )


def test_fuel_flow_at_mmo_regression():
    aircraft = load_aircraft("A320")
    model = build_fuel_model("A320")
    # Release 0.9 gave 0.72762 kg/s; the term adds 8.1 drag counts at MMO.
    value = float(model.fuel_flow(0.82, 10668.0, 0.8 * aircraft.mtow))
    assert value == pytest.approx(0.7485569288077825, rel=1e-9)


def test_expression_drag_rise_runs_in_jax():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)
    expression = build_drag_model(load_aircraft("A320")).expression()

    @jax.jit
    def cd(mach):
        return expression.cd(0.5, mach, h=11_000.0, xp=jnp)

    for mach in (0.78, 0.81):
        expected = expression.cd(0.5, mach, h=11_000.0)
        assert float(cd(mach)) == pytest.approx(expected, rel=1e-12)
        step = 1e-6
        numeric = (
            expression.cd(0.5, mach + step, h=11_000.0)
            - expression.cd(0.5, mach - step, h=11_000.0)
        ) / (2 * step)
        assert float(jax.grad(cd)(mach)) == pytest.approx(numeric, rel=1e-6)


def test_expression_drag_rise_runs_in_casadi():
    casadi = pytest.importorskip("casadi")
    expression = build_drag_model(load_aircraft("A320")).expression()
    mach = casadi.SX.sym("mach")
    function = casadi.Function(
        "cd", [mach], [expression.cd(0.5, mach, h=11_000.0, xp=casadi)]
    )
    for value in (0.78, 0.81, 0.82):
        expected = expression.cd(0.5, value, h=11_000.0)
        assert float(function(value)) == pytest.approx(expected, rel=1e-12)
    assert float(expression.drag_rise(casadi.DM(0.81), xp=casadi)) == pytest.approx(
        float(expression.drag_rise(0.81)), rel=1e-12
    )


def test_drag_rise_constant_matches_the_fit():
    result = subprocess.run(
        [sys.executable, "tools/fit_drag_rise_term.py", "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
