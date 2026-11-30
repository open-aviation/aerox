"""Grey-box clean-flight fuel model using geometry drag and corrected turbojet thrust."""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from functools import cache
import math
from pathlib import Path

import numpy as np

from aerox import aero
from aerox.aircraft import Aircraft, load_aircraft
from .drag import DragExpression, build_drag_model

_ENGINE_DATA = Path(__file__).resolve().parents[1] / "data" / "engines"
_TROP = 11_000.0
_TISA = aero.T0 + aero.beta * _TROP
_EXPONENT = -aero.g0 / (aero.beta * aero.R)
_DTROP = (_TISA / aero.T0) ** _EXPONENT


def _delta(h):
    h = np.asarray(h, dtype=float)
    below = (1 + aero.beta * np.minimum(h, _TROP) / aero.T0) ** _EXPONENT
    return np.where(
        h <= _TROP, below, _DTROP * np.exp(-aero.g0 * (h - _TROP) / (aero.R * _TISA))
    )


@dataclass(frozen=True)
class FuelParameters:
    """Per-engine cruise TSFC in kg/(N s), thrust in N and idle flow in kg/s.

    Cruise altitude is pressure altitude in metres. Level is the natural log
    of the powered-flow calibration factor. Engine count converts to total flow.
    """

    n_engines: int
    tsfc_cruise: float
    cruise_thrust_n: float
    cruise_mach: float
    cruise_alt_m: float
    idle_ff_kgs: float
    level: float = 0.0
    mach_exp: float = 0.47
    thrust_exp: float = 0.0
    drag_scale: float = 1.0

    @classmethod
    def from_engine(cls, name, n_engines, **overrides):
        """Use AeroX's ICAO and cruise data for an engine, with explicit overrides."""
        with (_ENGINE_DATA / "engines.csv").open(encoding="utf8", newline="") as f:
            row = next((v for v in csv.DictReader(f) if v["name"] == name), None)
        if row is None:
            raise ValueError(f"Unknown engine {name!r}")
        values = {}
        for key, column, scale in (
            ("tsfc_cruise", "cruise_sfc", 0.001),
            ("cruise_thrust_n", "cruise_thrust", 1.0),
            ("cruise_mach", "cruise_mach", 1.0),
            ("cruise_alt_m", "cruise_alt", aero.ft),
            ("idle_ff_kgs", "ff_idl", 1.0),
        ):
            value = row[column]
            if key not in overrides and (
                not value or not math.isfinite(float(value)) or float(value) <= 0
            ):
                raise ValueError(f"Engine {name!r} needs an explicit {key}")
            if value:
                values[key] = float(value) * scale
        return cls(n_engines=n_engines, **(values | overrides))

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if self.n_engines < 1 or int(self.n_engines) != self.n_engines:
            raise ValueError("n_engines must be a positive integer")
        for name in (
            "tsfc_cruise",
            "cruise_thrust_n",
            "cruise_mach",
            "cruise_alt_m",
            "idle_ff_kgs",
            "drag_scale",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@cache
def _calibrations():
    with (_ENGINE_DATA / "fuel_calibrations.csv").open(
        newline="", encoding="utf8"
    ) as f:
        result = {}
        for row in csv.DictReader(f):
            key = row.pop("aircraft"), row.pop("engine_family")
            values = {k: float(v) for k, v in row.items()}
            values["n_engines"] = int(row["n_engines"])
            result[key] = FuelParameters(**values)
        return result


def available_fuel_models() -> list[tuple[str, str]]:
    """Calibrated (ICAO type, engine family) pairs; an empty family denotes a pooled fit."""
    return sorted(_calibrations())


class FuelModel:
    """Clean-flight, total-aircraft fuel flow from drag and corrected engine thrust."""

    def __init__(self, aircraft: Aircraft, parameters: FuelParameters):
        self.drag: DragExpression = build_drag_model(aircraft).expression()
        if not self.drag.has_wave_drag:
            raise ValueError("The fuel model requires a drag model with wave drag")
        self.area_m2 = aircraft.wing.area
        self.parameters = parameters
        cruise_theta = (
            max(aero.T0 + aero.beta * parameters.cruise_alt_m, _TISA) / aero.T0
        )
        self._reference_thrust = (
            parameters.n_engines
            * parameters.cruise_thrust_n
            / float(_delta(parameters.cruise_alt_m))
        )
        self._log_sfc = math.log(parameters.tsfc_cruise / math.sqrt(cruise_theta))
        self._log_idle = math.log(parameters.n_engines * parameters.idle_ff_kgs)

    def drag_n(self, mach, ln_delta, ln_mass, *, xp=np):
        """Clean, level-flight drag in N using log pressure ratio and log mass in kg."""
        delta = xp.exp(ln_delta)
        altitude = xp.where(
            delta > _DTROP,
            (1 - delta ** (1 / _EXPONENT)) * aero.T0 / (-aero.beta),
            _TROP - aero.R * _TISA / aero.g0 * (ln_delta - math.log(_DTROP)),
        )
        pressure_area = 0.5 * aero.gamma * aero.p0 * delta * mach**2 * self.area_m2
        lift = xp.exp(ln_mass) * aero.g0 / pressure_area
        return pressure_area * self.drag.cd(lift, mach, h=altitude, xp=xp)

    def _log_parts(self, thrust, mach, ln_delta, ln_theta, level, b, q, xp):
        scale = 0.02 * self._reference_thrust
        u = thrust / (xp.exp(ln_delta) * scale)
        bounded = xp.where(u < -30, -30.0, u)
        zero = bounded * 0
        log_thrust = (
            math.log(scale) + xp.log(xp.logaddexp(zero, bounded)) + (u - bounded)
        )
        log_power = (
            self._log_sfc
            + level
            + log_thrust
            + b * xp.log(mach / self.parameters.cruise_mach)
            + q * (log_thrust - math.log(self._reference_thrust))
        )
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
        acc_in,
        ln_theta,
        *,
        xp=np,
        coefficients=None,
    ):
        """Natural logs of total, powered and idle kg/s; array backend preserves derivatives.

        Inputs are Mach, log pressure ratio, log mass in kg, sine of the flight
        path angle, acceleration in g and log temperature ratio. Optional
        coefficients (level, Mach exponent, thrust exponent, drag scale) may be
        differentiable scalars on the caller's backend.
        """
        p = self.parameters
        level, b, q, k = (
            (p.level, p.mach_exp, p.thrust_exp, p.drag_scale)
            if coefficients is None
            else coefficients
        )
        thrust = k * self.drag_n(mach, ln_delta, ln_mass, xp=xp) + aero.g0 * xp.exp(
            ln_mass
        ) * (sin_gamma + acc_in)
        return self._log_parts(thrust, mach, ln_delta, ln_theta, level, b, q, xp)

    def fuel_flow_kg_s(
        self,
        mach,
        pressure_altitude_m,
        mass_kg,
        *,
        static_temperature_k=None,
        sin_gamma=0.0,
        acceleration_mps2=0.0,
    ):
        """Total fuel flow in kg/s at scalar or broadcastable clean-flight states."""
        mach, delta, theta = _condition(mach, pressure_altitude_m, static_temperature_k)
        mass = np.asarray(mass_kg, dtype=float)
        sg = np.asarray(sin_gamma, dtype=float)
        acc = np.asarray(acceleration_mps2, dtype=float)
        if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
            raise ValueError("mass_kg must be finite and positive")
        if np.any(~np.isfinite(sg)) or np.any(abs(sg) > 1) or np.any(~np.isfinite(acc)):
            raise ValueError(
                "sin_gamma must be within [-1, 1] and acceleration must be finite"
            )
        return np.exp(
            self.log_flow_parts(
                mach, np.log(delta), np.log(mass), sg, acc / aero.g0, np.log(theta)
            )[0]
        )

    def from_thrust(
        self,
        total_aircraft_thrust_n,
        *,
        mach,
        pressure_altitude_m,
        static_temperature_k=None,
    ):
        """Total flow in kg/s for an independently supplied net thrust demand in N."""
        mach, delta, theta = _condition(mach, pressure_altitude_m, static_temperature_k)
        thrust = np.asarray(total_aircraft_thrust_n, dtype=float)
        if np.any(~np.isfinite(thrust)):
            raise ValueError("total_aircraft_thrust_n must be finite")
        p = self.parameters
        return np.exp(
            self._log_parts(
                thrust,
                mach,
                np.log(delta),
                np.log(theta),
                p.level,
                p.mach_exp,
                p.thrust_exp,
                np,
            )[0]
        )


def _condition(mach, h, temperature):
    mach = np.asarray(mach, dtype=float)
    h = np.asarray(h, dtype=float)
    if np.any(~np.isfinite(h)):
        raise ValueError("pressure_altitude_m must be finite")
    temperature = (
        np.maximum(aero.T0 + aero.beta * h, _TISA)
        if temperature is None
        else np.asarray(temperature, dtype=float)
    )
    if (
        np.any(~np.isfinite(mach))
        or np.any(mach <= 0)
        or np.any(~np.isfinite(temperature))
        or np.any(temperature <= 0)
    ):
        raise ValueError("Mach and static temperature must be positive and finite")
    return mach, _delta(h), temperature / aero.T0


def build_fuel_model(
    aircraft: Aircraft | str,
    engine_family: str | None = None,
    *,
    parameters: FuelParameters | None = None,
) -> FuelModel:
    """Build the pooled or sole calibrated fit, a named family, or an explicit engine model."""
    aircraft = (
        load_aircraft(aircraft.upper()) if isinstance(aircraft, str) else aircraft
    )
    if parameters is not None:
        if engine_family is not None:
            raise ValueError(
                "Choose an engine family or supply explicit fuel parameters"
            )
        return FuelModel(aircraft, parameters)
    code = aircraft.icao.upper()
    pairs = _calibrations()
    families = [family for ty, family in pairs if ty == code]
    family = (
        engine_family.lower()
        if engine_family is not None
        else (families[0] if len(families) == 1 else "")
    )
    if (code, family) not in pairs:
        raise ValueError(
            f"No calibrated fuel model for {code} with family {family!r}; available: {families}. Supply FuelParameters for an uncalibrated engine."
        )
    return FuelModel(aircraft, pairs[code, family])


def _fuel_at_thrust(model, thrust, mach, altitude, temperature):
    """Evaluate the flight condition for the native model or the legacy thrust-only callback."""
    if isinstance(model, FuelModel):
        return model.from_thrust(
            thrust,
            mach=mach,
            pressure_altitude_m=altitude,
            static_temperature_k=temperature,
        )
    if np.ndim(thrust) == 0:
        return model.fuel_flow_scalar(float(thrust))
    if hasattr(model, "fuel_flow_kg_s"):
        return model.fuel_flow_kg_s(thrust)
    return np.asarray([model.fuel_flow_scalar(float(t)) for t in thrust])
