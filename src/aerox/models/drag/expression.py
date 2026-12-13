"""The geometry drag model as a closed-form expression for any math backend.

A built drag model holds constants that depend only on the aircraft. At a
flight condition, the drag coefficient is a short formula of the lift
coefficient, the Mach number, and the Reynolds number per metre:

    Re_i  = Re_per_m * L_i
    Cf_i  = 0.455 / (log10(Re_i)^2.58 * (1 + 0.144 M^2)^0.65)    (turbulent)
    Cf_i  = f_i * 1.328 / sqrt(Re_i) + (1 - f_i) * Cf_i          (if laminar)
    CD0   = dCD0 + sum(w_i * Cf_i)
    CD    = CD0 + k_span * cl^2 + k_profile * CD0 * cl^2
          + 20 * max(M - (Mcrit0 + Mcrit_slope * cl), 0)^4       (wave drag)
          + 30 * max(M - Mon, 0)^3                               (drag rise)

The drag-rise term is part of the wave drag. Its onset Mach ``Mon`` is
``max(M_cruise, MMO - 0.075)`` of the record; see :mod:`aerox.models.drag.wave`.

The low-speed high-lift terms and the landing gear increment use the same
expressions as the numeric geometry model.

Instead of the Reynolds number, the altitude ``h`` (and the ISA temperature
offset ``dT``) can be given. The Reynolds number then comes from the ISA
atmosphere and Sutherland's law, the same as :func:`aerox.aero.reynolds_per_m`.

``DragExpression`` stores these constants and evaluates the formula with the
functions of a math module passed as ``xp``. NumPy is the default. ``xp`` can
be ``jax.numpy``, the ``casadi`` module, or any object with ``log``, ``sqrt``,
``exp``, ``sin``, ``where`` (or ``if_else``) and ``maximum`` (or ``fmax``), so the same drag model can be
used in symbolic and differentiable code.

The expression does not check its inputs. ``drag_coefficient()`` of the drag
model does, and should be used for NumPy evaluation where errors matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from ...aero import R, T0, beta, gamma, rho0
from .deployed import DeployedDrag
from .wave import DRAG_RISE_COEFFICIENT

_LN10 = math.log(10.0)


class _FmaxMath:
    """A math module whose maximum is called ``fmax``, such as CasADi."""

    def __init__(self, module: Any) -> None:
        self._module = module
        self.maximum = module.fmax

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


def _math(xp: Any) -> Any:
    if hasattr(xp, "maximum") or not hasattr(xp, "fmax"):
        return xp
    return _FmaxMath(xp)


def isa_reynolds_per_m(mach: Any, h: Any, dT: Any = 0.0, xp: Any = np) -> Any:
    """Reynolds number per metre in the ISA atmosphere, with any math module.

    ``h`` is the altitude in metres and ``dT`` the ISA temperature offset in K.
    The result equals :func:`aerox.aero.reynolds_per_m`.
    """

    xp = _math(xp)
    if isinstance(dT, Real):
        offset = min(max(float(dT), -25.0), 15.0)
    else:
        offset = xp.maximum(-xp.maximum(-dT, -15.0), -25.0)
    sea_level_temperature = T0 + offset
    temperature = xp.maximum(sea_level_temperature + beta * h, 216.65 + offset)
    return _reynolds_from_isa(
        mach, temperature, sea_level_temperature, xp.maximum(h - 11000.0, 0.0), xp
    )


def _reynolds_from_isa(mach, temperature, sea_level_temperature, above, xp):
    """Evaluate the same density and viscosity law for a supplied ISA profile."""
    density = (
        rho0
        * (temperature / sea_level_temperature) ** 4.256848030018761
        * xp.exp(-above / 6341.552161)
    )
    speed = mach * xp.sqrt(gamma * R * temperature)
    viscosity = 1.458e-6 * temperature**1.5 / (temperature + 110.4)
    return density * speed / viscosity


@dataclass(frozen=True)
class DragExpression:
    """Constants of a geometry drag model and its closed-form expression.

    One entry per wetted component in ``lengths_m``, ``weights``, and
    ``laminar_fractions``. ``weights`` already include the form factor, the
    interference factor, the wetted to reference area ratio, and the parasite
    scale. The critical Mach terms are ``None`` for models without wave drag.
    ``drag_rise_onset_mach`` is the onset of the drag-rise term of the wave
    drag, ``None`` for no drag-rise term.
    ``deployed`` holds the optional high-lift and gear constants. ``wing_index``
    identifies the component that supplies the clean wing profile drag.
    """

    lengths_m: tuple[float, ...]
    weights: tuple[float, ...]
    laminar_fractions: tuple[float, ...]
    parasite_increment: float
    span_induced_factor: float
    profile_factor: float
    critical_mach_zero_lift: float | None = None
    critical_mach_slope: float | None = None
    deployed: DeployedDrag | None = None
    wing_index: int | None = None
    drag_rise_onset_mach: float | None = None

    @property
    def has_wave_drag(self) -> bool:
        return self.critical_mach_zero_lift is not None

    def _parasite_terms(
        self, mach: Any, reynolds_per_m: Any, xp: Any
    ) -> tuple[Any, Any]:
        """Total and wing zero-lift drag coefficients."""

        xp = _math(xp)
        compressibility = (1.0 + 0.144 * mach**2) ** 0.65
        total = self.parasite_increment
        wing = 0.0
        for index, (length, weight, laminar) in enumerate(
            zip(self.lengths_m, self.weights, self.laminar_fractions)
        ):
            reynolds = reynolds_per_m * length
            log10_re = xp.log(reynolds) / _LN10
            friction = 0.455 / (log10_re**2.58 * compressibility)
            if laminar > 0.0:
                friction = (
                    laminar * 1.328 / xp.sqrt(reynolds) + (1.0 - laminar) * friction
                )
            component = weight * friction
            total = total + component
            if index == self.wing_index:
                wing = component
        return total, wing

    def parasite(self, mach: Any, reynolds_per_m: Any, xp: Any = np) -> Any:
        """Zero-lift drag coefficient CD0 at a Mach and Reynolds number."""

        return self._parasite_terms(mach, reynolds_per_m, xp)[0]

    def critical_mach(self, cl: Any) -> Any:
        """Critical Mach number at a lift coefficient (models with wave drag)."""

        if not self.has_wave_drag:
            raise ValueError("this drag model has no wave drag")
        return self.critical_mach_zero_lift + self.critical_mach_slope * cl

    def drag_rise(self, mach: Any, xp: Any = np) -> Any:
        """Drag-rise term of the wave drag; zero without wave drag or onset."""

        if not self.has_wave_drag or self.drag_rise_onset_mach is None:
            return 0.0 * mach
        excess = _math(xp).maximum(mach - self.drag_rise_onset_mach, 0.0)
        return DRAG_RISE_COEFFICIENT * excess**3

    def wave(self, cl: Any, mach: Any, xp: Any = np) -> Any:
        """Wave drag coefficient, with the drag-rise term; zero without wave drag."""

        if not self.has_wave_drag:
            return 0.0 * mach
        excess = _math(xp).maximum(mach - self.critical_mach(cl), 0.0)
        return 20.0 * excess**4 + self.drag_rise(mach, xp)

    def drag_coefficient(
        self,
        cl: Any,
        mach: Any,
        reynolds_per_m: Any = None,
        xp: Any = np,
        *,
        h: Any = None,
        dT: Any = 0.0,
        flap_angle_rad: Any = None,
        gear_extension_fraction: Any = None,
        slat_angle_rad: Any = None,
    ) -> Any:
        """Total drag coefficient, evaluated with the functions of ``xp``.

        Give either ``reynolds_per_m``, the Reynolds number per metre, or
        ``h``, the altitude in metres, with the optional ISA temperature
        offset ``dT`` in K. Flap and slat angles use radians,
        and ``gear_extension_fraction`` is 0 for the retracted and 1 for the
        extended landing gear. All default to the clean configuration.
        """

        xp = _math(xp)
        if h is not None:
            if reynolds_per_m is not None:
                raise TypeError("give either reynolds_per_m or h, not both")
            reynolds_per_m = isa_reynolds_per_m(mach, h, dT, xp)
        elif reynolds_per_m is None:
            raise TypeError("give reynolds_per_m or h")

        cd0, wing = self._parasite_terms(mach, reynolds_per_m, xp)
        lift_squared = cl**2
        induced = self.span_induced_factor * lift_squared
        deployed = self.deployed
        flap = 0.0
        if deployed is not None and flap_angle_rad is not None:
            induced = deployed.span_induced(
                cl, self.span_induced_factor, flap_angle_rad, xp
            )
            flap = deployed.flap_parasite(flap_angle_rad, xp)
        profile = self.profile_factor * cd0 * lift_squared
        total = cd0 + induced + profile + self.wave(cl, mach, xp) + flap
        if deployed is not None and slat_angle_rad is not None:
            total = total + deployed.slat_profile(cl, wing, slat_angle_rad, xp)
        if deployed is not None and gear_extension_fraction is not None:
            total = total + deployed.gear_parasite * gear_extension_fraction
        return total

    def cd(
        self,
        cl: Any,
        mach: Any,
        reynolds_per_m: Any = None,
        xp: Any = np,
        *,
        h: Any = None,
        dT: Any = 0.0,
        flap_angle_rad: Any = None,
        gear_extension_fraction: Any = None,
        slat_angle_rad: Any = None,
    ) -> Any:
        """Shorthand for ``drag_coefficient()``."""

        return self.drag_coefficient(
            cl,
            mach,
            reynolds_per_m,
            xp,
            h=h,
            dT=dT,
            flap_angle_rad=flap_angle_rad,
            gear_extension_fraction=gear_extension_fraction,
            slat_angle_rad=slat_angle_rad,
        )
