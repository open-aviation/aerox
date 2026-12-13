"""Calibrated clean-flight fuel model using geometry drag and corrected engine thrust.

Powered fuel flow is an effective cruise TSFC times the corrected thrust, with a
Mach correction. Each calibration gives one effective TSFC, fitted to measured
cruise fuel burn, so the value also absorbs the error of the drag model.
"""

from __future__ import annotations

import csv
from functools import cache
import math
from pathlib import Path

import numpy as np

from aerox import aero
from aerox.aircraft import Aircraft, load_aircraft
from .drag import DragExpression, build_drag_model
from .thrust.rating import ICAO_COMBINED
from .drag.expression import _reynolds_from_isa, isa_reynolds_per_m

_ENGINE_DATA = Path(__file__).resolve().parents[1] / "data" / "engines"
_TROP = 11_000.0
_TISA = aero.T0 + aero.beta * _TROP
_EXPONENT = -aero.g0 / (aero.beta * aero.R)
_DTROP = (_TISA / aero.T0) ** _EXPONENT

# The calibrations give the effective TSFC at this reference condition.
REFERENCE_MACH = 0.8
REFERENCE_ALTITUDE_M = 10_668.0
MACH_EXPONENT = 0.47
# Smooth lower limit of the corrected thrust, as a fraction of the reference.
_THRUST_FLOOR = 0.02

# Engine name prefix to calibration family.
_ENGINE_FAMILIES = {
    "LEAP-1A": "leap_1a",
    "PW11": "pw1100g",
    "CFM56-5B": "cfm56_5b",
    "V25": "v2500",
    "CFM56-7B": "cfm56_7b",
    "Trent XWB": "trent_xwb",
    "GE90-115B": "ge90_115b",
}
MIXED = "mixed"


def _isa_temperature(h):
    return np.maximum(aero.T0 + aero.beta * h, _TISA)


def _delta(h):
    h = np.asarray(h, dtype=float)
    below = (1 + aero.beta * np.minimum(h, _TROP) / aero.T0) ** _EXPONENT
    return np.where(
        h <= _TROP, below, _DTROP * np.exp(-aero.g0 * (h - _TROP) / (aero.R * _TISA))
    )


@cache
def _calibrations() -> dict[tuple[str, str], dict[str, float]]:
    with (_ENGINE_DATA / "fuel_calibrations.csv").open(
        newline="", encoding="utf8"
    ) as f:
        return {
            (row.pop("aircraft"), row.pop("engine_family")): {
                k: float(v) for k, v in row.items()
            }
            for row in csv.DictReader(f)
        }


@cache
def _engine_table() -> dict[str, dict[str, str]]:
    with (_ENGINE_DATA / "engines.csv").open(encoding="utf8", newline="") as f:
        table = {row["name"].upper(): row for row in csv.DictReader(f)}
        for combined, variants in ICAO_COMBINED.items():
            if combined.upper() in table:
                for variant in variants:
                    table.setdefault(variant.upper(), table[combined.upper()])
        return table


def _engine_family(engine: str) -> str | None:
    for prefix, family in _ENGINE_FAMILIES.items():
        if engine.upper().startswith(prefix.upper()):
            return family
    return None


def available_fuel_models() -> list[tuple[str, str]]:
    """Calibrated (ICAO type, engine family) pairs.

    The family ``"mixed"`` is a calibration on a fleet with mixed or unknown
    engines.
    """
    return sorted(_calibrations())


class FuelModel:
    """Clean-flight fuel flow of the whole aircraft, in kg/s.

    Build it with :func:`build_fuel_model`. ``tsfc`` is the effective cruise
    TSFC per unit of thrust in kg/(N s) at Mach 0.8 and 10,668 m ISA,
    ``idle_fuel_flow`` the idle flow of one engine in kg/s, and
    ``reference_thrust`` the cruise thrust of one engine in N.
    """

    def __init__(
        self,
        aircraft: Aircraft,
        *,
        tsfc: float,
        idle_fuel_flow: float,
        reference_thrust: float,
        engine: str | None = None,
        calibration: str | None = None,
    ):
        for name, value in (
            ("tsfc", tsfc),
            ("idle_fuel_flow", idle_fuel_flow),
            ("reference_thrust", reference_thrust),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        n_engines = aircraft.engine.number if aircraft.engine else None
        if not n_engines or n_engines < 1:
            raise ValueError(f"The {aircraft.icao} record has no engine count")
        self.drag: DragExpression = build_drag_model(aircraft).expression()
        if not self.drag.has_wave_drag:
            raise ValueError("The fuel model requires a drag model with wave drag")
        self.aircraft = aircraft
        self.engine = engine
        self.calibration = calibration
        self.tsfc = float(tsfc)
        self.idle_fuel_flow = float(idle_fuel_flow)
        self.reference_thrust = float(reference_thrust)
        self.n_engines = int(n_engines)
        self._area = aircraft.wing.area
        theta_ref = float(_isa_temperature(REFERENCE_ALTITUDE_M)) / aero.T0
        self._corrected_reference = (
            self.n_engines * self.reference_thrust / float(_delta(REFERENCE_ALTITUDE_M))
        )
        self._log_sfc = math.log(self.tsfc / math.sqrt(theta_ref))
        self._log_idle = math.log(self.n_engines * self.idle_fuel_flow)

    def __repr__(self) -> str:
        return (
            f"FuelModel({self.aircraft.icao}, engine={self.engine!r}, "
            f"calibration={self.calibration!r}, tsfc={self.tsfc:.4g})"
        )

    def fuel_flow(
        self,
        speed=None,
        h=None,
        mass=None,
        *,
        mach=None,
        tas=None,
        vs=0.0,
        acc=0.0,
        dT=0.0,
        smooth=False,
        xp=np,
    ):
        """Total fuel flow in kg/s from either Mach or true airspeed.

        Supply one speed input. For ``speed`` (the first positional argument),
        values below 2 are Mach and values of 2 or more are true airspeed in
        m/s, element by element. Use ``mach=`` or ``tas=`` to specify units
        explicitly. Pressure altitude ``h`` (m) and ``mass`` (kg) are required.
        Vertical speed ``vs`` is in m/s, acceleration ``acc`` in m/s² and
        ISA temperature deviation ``dT`` in K. NumPy inputs broadcast.

        For optimization, ``smooth=True`` rounds the ISA transition within
        1 m of 11 km. Other array namespaces must supply valid inputs
        and support the operations used by ``log_flow_parts``.
        """
        if sum(v is not None for v in (speed, mach, tas)) != 1:
            raise ValueError("Supply exactly one of speed, mach or tas")
        if mach is not None:
            speed = mach
        elif tas is not None:
            speed = tas
        if h is None or mass is None:
            raise TypeError("h and mass are required")
        if xp is np:
            h, mass, vs, acc, dT = (
                np.asarray(v, dtype=float) for v in (h, mass, vs, acc, dT)
            )
            if np.any(~np.isfinite(h)) or np.any(~np.isfinite(dT)):
                raise ValueError("h and dT must be finite")
            if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
                raise ValueError("mass must be finite and positive")
            if np.any(~np.isfinite(vs)) or np.any(~np.isfinite(acc)):
                raise ValueError("vs and acc must be finite")
            speed = np.asarray(speed, dtype=float)
            if np.any(~np.isfinite(speed)) or np.any(speed <= 0):
                name = (
                    "mach"
                    if mach is not None
                    else "tas"
                    if tas is not None
                    else "speed"
                )
                raise ValueError(f"{name} must be positive and finite")

        dh = h - _TROP
        if smooth:
            # C2 positive part matching both linear branches at ±1 m.
            t = xp.where(dh * dh < 1.0, 0.5 * (dh + 1.0), 0.0)
            above = xp.where(dh >= 1.0, dh, t**3 * (2.0 - t))
        else:
            above = xp.maximum(dh, 0.0)
        isa = aero.T0 + aero.beta * (h - above)
        ln_delta = _EXPONENT * xp.log(isa / aero.T0) - aero.g0 * above / (
            aero.R * _TISA
        )
        temperature = isa + dT
        if xp is np and np.any(temperature <= 0):
            raise ValueError("The static temperature must be positive")
        sound_speed = xp.sqrt(aero.gamma * aero.R * temperature)
        if mach is not None:
            mach, tas = speed, speed * sound_speed
        elif tas is not None:
            mach, tas = speed / sound_speed, speed
        else:
            is_mach = speed < 2.0
            mach = xp.where(is_mach, speed, speed / sound_speed)
            tas = xp.where(is_mach, speed * sound_speed, speed)
        if xp is np and np.any(np.abs(vs) > tas):
            raise ValueError("vs must not be larger than the true airspeed")
        # As in drag_n, Reynolds uses ISA. Reconstructing altitude from
        # pressure here would reintroduce the sharp temperature transition.
        reynolds = _reynolds_from_isa(mach, isa, aero.T0, above, xp)
        drag = self._drag_at_reynolds(mach, xp.exp(ln_delta), mass, reynolds, xp)
        thrust = drag + mass * (aero.g0 * vs / tas + acc)
        return xp.exp(
            self._log_parts(
                thrust, mach, ln_delta, xp.log(temperature / aero.T0), self._log_sfc, xp
            )[0]
        )

    def fuel_flow_at_thrust(self, thrust, mach, h, *, dT=0.0):
        """Total fuel flow in kg/s for a given total net thrust in N."""
        mach, h, theta = _condition(mach, h, dT)
        thrust = np.asarray(thrust, dtype=float)
        if np.any(~np.isfinite(thrust)):
            raise ValueError("thrust must be finite")
        log_flow = self._log_parts(
            thrust, mach, np.log(_delta(h)), np.log(theta), self._log_sfc, np
        )[0]
        return np.exp(log_flow)

    def drag_n(self, mach, ln_delta, ln_mass, *, xp=np):
        """Clean, level-flight drag in N from the log pressure ratio and log mass."""
        delta = xp.exp(ln_delta)
        altitude = xp.where(
            delta > _DTROP,
            (1 - delta ** (1 / _EXPONENT)) * aero.T0 / (-aero.beta),
            _TROP - aero.R * _TISA / aero.g0 * (ln_delta - math.log(_DTROP)),
        )
        reynolds = isa_reynolds_per_m(mach, altitude, xp=xp)
        return self._drag_at_reynolds(mach, delta, xp.exp(ln_mass), reynolds, xp)

    def _drag_at_reynolds(self, mach, delta, mass, reynolds, xp):
        pressure_area = 0.5 * aero.gamma * aero.p0 * delta * mach**2 * self._area
        lift = mass * aero.g0 / pressure_area
        return pressure_area * self.drag.cd(lift, mach, reynolds_per_m=reynolds, xp=xp)

    def _log_parts(self, thrust, mach, ln_delta, ln_theta, log_sfc, xp):
        scale = _THRUST_FLOOR * self._corrected_reference
        u = thrust / (xp.exp(ln_delta) * scale)
        bounded = xp.where(u < -30, -30.0, u)
        zero = bounded * 0
        log_thrust = (
            math.log(scale) + xp.log(xp.logaddexp(zero, bounded)) + (u - bounded)
        )
        log_power = log_sfc + log_thrust + MACH_EXPONENT * xp.log(mach / REFERENCE_MACH)
        log_idle = zero + self._log_idle
        correction = ln_delta + 0.5 * ln_theta
        return (
            correction + 0.25 * xp.logaddexp(4 * log_power, 4 * log_idle),
            correction + log_power,
            correction + log_idle,
        )

    def log_flow_parts(
        self,
        mach,
        ln_delta,
        ln_mass,
        sin_gamma,
        acc_g,
        ln_theta,
        *,
        xp=np,
        log_tsfc_factor=0.0,
    ):
        """Natural logs of the total, powered and idle flow in kg/s.

        For optimization and automatic differentiation with ``xp`` (NumPy,
        JAX or a CasADi wrapper). Inputs are Mach, log pressure ratio, log
        mass in kg, sine of the flight-path angle, acceleration in units of
        g, and log temperature ratio. ``log_tsfc_factor`` multiplies the TSFC
        by its exponential and can be a symbolic value.
        """
        thrust = self.drag_n(mach, ln_delta, ln_mass, xp=xp) + aero.g0 * xp.exp(
            ln_mass
        ) * (sin_gamma + acc_g)
        return self._log_parts(
            thrust, mach, ln_delta, ln_theta, self._log_sfc + log_tsfc_factor, xp
        )


def _condition(mach, h, dT):
    mach = np.asarray(mach, dtype=float)
    h = np.asarray(h, dtype=float)
    dT = np.asarray(dT, dtype=float)
    if np.any(~np.isfinite(h)) or np.any(~np.isfinite(dT)):
        raise ValueError("h and dT must be finite")
    if np.any(~np.isfinite(mach)) or np.any(mach <= 0):
        raise ValueError("mach must be positive and finite")
    temperature = _isa_temperature(h) + dT
    if np.any(temperature <= 0):
        raise ValueError("The static temperature must be positive")
    return mach, h, temperature / aero.T0


def build_fuel_model(
    aircraft: Aircraft | str,
    engine: str | None = None,
    *,
    tsfc: float | None = None,
    idle_fuel_flow: float | None = None,
) -> FuelModel:
    """Build the fuel model of an aircraft type.

    Without ``engine``, the model uses the calibration on a fleet with mixed
    engines when the type has one, and else the default engine of the
    aircraft record. With ``engine``, a name from the record's engine options,
    it uses the calibration of that engine family, or the mixed-fleet
    calibration of the type.

    ``tsfc`` (effective cruise TSFC in kg/(N s)) and ``idle_fuel_flow`` (per
    engine, kg/s) replace the calibrated values. For a type or engine without
    a calibration, give ``tsfc``; the idle flow and cruise thrust then come
    from the engine table.
    """
    aircraft = (
        load_aircraft(aircraft.upper()) if isinstance(aircraft, str) else aircraft
    )
    code = str(aircraft.icao).upper()
    record = aircraft.engine
    options = [record.default, *record.options] if record else []
    options = [name for name in options if name]
    if engine is not None:
        match = next((n for n in options if n.upper() == engine.upper()), None)
        if match is None:
            raise ValueError(
                f"Engine {engine!r} is not an option of the {code} record: {options}"
            )
        engine = match

    calibrations = _calibrations()
    family = _engine_family(engine or (record.default if record else "") or "")
    if engine is None and (code, MIXED) in calibrations:
        key = (code, MIXED)
    elif (code, family) in calibrations:
        key = (code, family)
        engine = engine or record.default
    elif (code, MIXED) in calibrations:
        key = (code, MIXED)
    else:
        key = None
        engine = engine or (record.default if record else None)

    if key is not None:
        values = dict(calibrations[key])
        calibration = key[1]
    else:
        if tsfc is None:
            calibrated = sorted({ty for ty, _ in calibrations})
            raise ValueError(
                f"No fuel calibration for {code} with engine {engine!r}. "
                f"Give tsfc= for an uncalibrated model. Calibrated types: {calibrated}"
            )
        row = _engine_table().get(str(engine).upper())
        if row is None:
            raise ValueError(f"Engine {engine!r} is not in the engine table")
        values = {"idle_fuel_flow": _positive(row["ff_idl"])}
        values["reference_thrust"] = _positive(row["cruise_thrust"]) or (
            0.2 * (_positive(row["max_thrust"]) or math.nan)
        )
        if values["idle_fuel_flow"] is None and idle_fuel_flow is None:
            raise ValueError(
                f"Engine {engine!r} has no idle flow; give idle_fuel_flow="
            )
        calibration = None
    if tsfc is not None:
        values["tsfc"] = tsfc
        calibration = None
    if idle_fuel_flow is not None:
        values["idle_fuel_flow"] = idle_fuel_flow
        calibration = None
    return FuelModel(aircraft, engine=engine, calibration=calibration, **values)


def _positive(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _fuel_at_thrust(model, thrust, mach, altitude, temperature):
    """Fuel flow of the native model or a legacy thrust-only fuel model."""
    if isinstance(model, FuelModel):
        dT = np.asarray(temperature, dtype=float) - _isa_temperature(
            np.asarray(altitude, dtype=float)
        )
        return model.fuel_flow_at_thrust(thrust, mach, altitude, dT=dT)
    if np.ndim(thrust) == 0:
        return model.fuel_flow_scalar(float(thrust))
    if hasattr(model, "fuel_flow_kg_s"):
        return model.fuel_flow_kg_s(thrust)
    return np.asarray([model.fuel_flow_scalar(float(t)) for t in thrust])
