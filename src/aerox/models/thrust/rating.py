"""Available thrust of turbofan engines from certified ratings.

thrust = n_engines * F_ref * rating * lapse(Mach, h, BPR) * flat_rating(dT) * correction

``F_ref`` is the sea-level static rating of the engine variant. The lapse is
a fitted total-pressure form. The flat rating holds thrust constant below the
break temperature. The correction of the maximum climb and maximum cruise
ratings reproduces a published maximum cruise thrust and fades to 1 at sea
level. Every part is a smooth closed form, so the model also evaluates with
JAX or CasADi through the ``xp`` argument.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cache
import math
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from aerox import aero
from aerox.aircraft import Aircraft, load_aircraft
from ..drag.expression import _math

_ENGINE_DATA = Path(__file__).resolve().parents[2] / "data" / "engines"
_LBF = 4.4482216152605
_FT = 0.3048
_TROPOPAUSE_TEMPERATURE = 216.65
_PRESSURE_EXPONENT = -aero.g0 / (aero.beta * aero.R)
_STRATOSPHERE_SCALE = aero.R * _TROPOPAUSE_TEMPERATURE / aero.g0

# Lapse: K delta0 [1 - a M^P - 3 softplus(theta0 - TR) / (1.5 + M)],
# a = A0 + A1 (BPR - 5) delta + A2 (1 - delta). K sets the sea-level static
# lapse to 1. tools/fit_thrust_lapse.py fits the constants and checks them.
LAPSE_A0 = 0.5766
LAPSE_A1 = 0.0304
LAPSE_A2 = -0.1418
LAPSE_P = 0.7589
LAPSE_TR = 0.9515
_LAPSE_SHARPNESS = 60.0
_MACH_EPS = 1e-8
# Max climb = (1 - k delta) x take-off level, with k = MCL_DELTA_FACTOR or, when
# the certified maximum continuous thrust is below 0.90 of the take-off thrust,
# k = 1 - MCT / take-off, so that maximum climb at sea level does not exceed the
# certified maximum continuous thrust. Max cruise = 0.93 x max climb. The cruise factor is the assumption of Lents et al. (NASA NTRS
# 20170000881); the CFM56 pages give a median ratio of 0.917 (n = 26).
MCL_DELTA_FACTOR = 0.10
MCR_FACTOR = 0.93
# Median MCT / take-off of 209 type-certificate rows; used when a sheet has none.
DEFAULT_MCT_RATIO = 0.917
# Flat-rating breaks as ISA deviation (K) when the sheet states none.
DEFAULT_TAKEOFF_FLAT_DT = 15.0
DEFAULT_CONTINUOUS_FLAT_DT = 10.0
_FLAT_SHARPNESS = 1.0  # 1/K
CORRECTION_ALTITUDE_M = 35_000 * 0.3048
# Only the CFM pages define their values as maximum cruise thrust. The other
# sources give a "cruise thrust" without a definition; their points are used in
# the lapse fit only.
CORRECTION_SOURCES = ("cfm_cfm56_web_pages_archived",)
# Idle as a fraction of the take-off thrust at the flight condition (weak evidence).
IDLE_FRACTION = 0.07

RATINGS = ("takeoff", "max_continuous", "max_climb", "max_cruise", "idle")

# Explicit record-name aliases to type-certificate variants. EASA TCDS E.066
# lists the CFM56-3 models without their sub-model suffixes. FAA TCDS E6WE
# Note 11 defines the nameplate form TFE731-2-XY as the basic TFE731-2 model
# with an installation rating code X and an equipment code Y. The ICAO
# databank names the HTF7000 models with their certified AS907 model, for
# example "HTF7250G (AS907-2-1G)". EASA TCDS E.061 lists the RB211-535E4
# models only with the -37 suffix. FAA TCDS E3GL Note 15 gives the FJ44-1AP-21
# as a part number of the FJ44-1AP. The F108-CF-100 is the military CFM56-2B-1
# (secondary sources; the FAA sheet E2GL does not name it).
RATING_ALIASES = {
    "CFM56-3-B1": "CFM56-3",
    "CFM56-3B-2": "CFM56-3B",
    "CFM56-3C-1": "CFM56-3C",
    "TFE731-2-2B": "TFE731-2",
    "TFE731-2-3B": "TFE731-2",
    "HTF7000": "AS907-1-1A",
    "HTF7250G": "AS907-2-1G",
    "HTF7350": "AS907-2-1A",
    "RB211-535E4": "RB211-535E4-37",
    "RB211-535E4B": "RB211-535E4-B-37",
    "FJ44-1AP-21": "FJ44-1AP",
    "F108-CF-100": "CFM56-2B",
}
# Sub-model and installation suffixes tried in this order when a name has no
# exact entry, for example CFM56-5B8 -> CFM56-5B8/P and Trent 772 -> Trent 772-60.
NAME_SUFFIXES = ("/P", "/P1", "/P2", "/3", "/2P", "/F", "-60", "-17", "-61", "-84")
# ICAO databank entries that combine several variants in one name.
ICAO_COMBINED = {
    "LEAP-1A35A/35AX/33/33X/33B2/33B2X/32/32X/30": [
        "LEAP-1A35A",
        "LEAP-1A35AX",
        "LEAP-1A33",
        "LEAP-1A33X",
        "LEAP-1A33B2",
        "LEAP-1A33B2X",
        "LEAP-1A32",
        "LEAP-1A32X",
        "LEAP-1A30",
    ],
    "LEAP-1A26/26E1": ["LEAP-1A26", "LEAP-1A26E1"],
    "LEAP-1A24/24E1/23": ["LEAP-1A24", "LEAP-1A24E1", "LEAP-1A23"],
    "LEAP-1B28/28B1/28B2/28B3": [
        "LEAP-1B28",
        "LEAP-1B28B1",
        "LEAP-1B28B2",
        "LEAP-1B28B3",
    ],
    "LEAP-1C30/30B1": ["LEAP-1C30", "LEAP-1C30B1"],
    "CF34-10A16/B/C/D": [
        "CF34-10A16",
        "CF34-10A16B",
        "CF34-10A16C",
        "CF34-10A16D",
        "CF34-10A16-C",
        "CF34-10A16-D",
    ],
    "CF34-3A/A1/A2/B1/B2": ["CF34-3A", "CF34-3A1", "CF34-3A2", "CF34-3B1", "CF34-3B2"],
    "CF34-8C5, CF34-8C5/B": ["CF34-8C5", "CF34-8C5/B"],
    "CF34-8C5A1, CF34-8C5A1/B": ["CF34-8C5A1", "CF34-8C5A1/B"],
    "CF34-8C5B1, CF34-8C5B1/B": ["CF34-8C5B1", "CF34-8C5B1/B"],
    "CF34-8C5A2, CF34-8C5A2/B": ["CF34-8C5A2", "CF34-8C5A2/B"],
    "CF34-8C5A3, CF34-8C5/M, CF34-8C5A1/M, CF34-8C5A2/M": [
        "CF34-8C5A3",
        "CF34-8C5/M",
        "CF34-8C5A1/M",
        "CF34-8C5A2/M",
    ],
    "CF6-80C2B5F/B6F/B7F": ["CF6-80C2B5F", "CF6-80C2B6F", "CF6-80C2B7F"],
    "GEnx-1B70/75/P2, 1B70/72/P2, 1B70C/P2, 1B70/P2": [
        "GEnx-1B70/75/P2",
        "GEnx-1B70/72/P2",
        "GEnx-1B70C/P2",
        "GEnx-1B70/P2",
    ],
}


def name_key(name: str) -> str:
    """Comparison key of an engine name: no case, spaces, RB211 prefix or Mk."""
    key = name.upper().replace(" ", "").replace(".", "")
    for prefix in ("RB211-TRENT", "RB211TRENT"):
        if key.startswith(prefix):
            key = "TRENT" + key[len(prefix) :]
    return key.replace("TAYMK", "TAY")


def match_engine(
    name: str, names: list[str], aliases: dict[str, str] | None = None
) -> str | None:
    """The entry of ``names`` for an engine name, or None.

    The rules, in order: an explicit alias, the same name key, and the name
    key plus one of ``NAME_SUFFIXES``.
    """
    keys = {name_key(n): n for n in names}
    target = (aliases or {}).get(name, name)
    if name_key(target) in keys:
        return keys[name_key(target)]
    for suffix in NAME_SUFFIXES:
        if name_key(target + suffix) in keys:
            return keys[name_key(target + suffix)]
    return None


@cache
def _ratings() -> dict[str, dict[str, str]]:
    with (_ENGINE_DATA / "engine_ratings.csv").open(encoding="utf8", newline="") as f:
        return {row["engine"]: row for row in csv.DictReader(f)}


@cache
def _icao() -> dict[str, dict[str, str]]:
    with (_ENGINE_DATA / "engines.csv").open(encoding="utf8", newline="") as f:
        table = {}
        for row in csv.DictReader(f):
            for name in ICAO_COMBINED.get(row["name"], [row["name"]]):
                table[name] = row
        return table


@cache
def _other_bypass_ratios() -> dict[str, tuple[float, str]]:
    """Bypass ratio and basis ("published" or "estimate") of engine variants or
    families outside the ICAO databank."""
    with (_ENGINE_DATA / "engine_bypass_ratios.csv").open(
        encoding="utf8", newline=""
    ) as f:
        return {
            row["engine"]: (float(row["bypass_ratio"]), row["basis"])
            for row in csv.DictReader(f)
        }


@cache
def _cruise_points() -> dict[str, dict[str, str]]:
    """Points used for the correction: those of a source that defines the value
    as maximum cruise thrust (CORRECTION_SOURCES)."""
    with (_ENGINE_DATA / "engine_max_cruise.csv").open(
        encoding="utf8", newline=""
    ) as f:
        return {
            row["engine"]: row
            for row in csv.DictReader(f)
            if row["source"] in CORRECTION_SOURCES
        }


def rating_engine(name: str) -> str | None:
    """Type-certificate variant used for an engine name, or None."""
    return match_engine(name, list(_ratings()), RATING_ALIASES)


def icao_engine(name: str) -> str | None:
    """ICAO databank entry used for an engine name, or None."""
    return match_engine(name, list(_icao()))


def cruise_point_engine(name: str) -> str | None:
    """Maximum cruise point used for the correction of an engine name, or None."""
    return match_engine(name, list(_cruise_points()))


def _number(text: str | None) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _softplus(x, sharpness, xp):
    return xp.log(1 + xp.exp(sharpness * x)) / sharpness


def _root(mach, xp):
    """Smooth square root of the Mach number: 0 and a zero slope at Mach 0."""
    return xp.sqrt(xp.sqrt(mach**2 + 1e-8)) - 0.01


def atmosphere(h, xp=np):
    """ISA pressure ratio and ISA temperature ratio at pressure altitude h in m."""
    m = _math(xp)
    temperature = m.maximum(aero.T0 + aero.beta * h, _TROPOPAUSE_TEMPERATURE)
    above = m.maximum(h - 11_000.0, 0.0)
    delta = (temperature / aero.T0) ** _PRESSURE_EXPONENT * xp.exp(
        -above / _STRATOSPHERE_SCALE
    )
    return delta, temperature / aero.T0


def lapse(mach, delta, theta, bypass_ratio, xp=np, constants=None):
    """Thrust lapse relative to sea-level static ISA; temperature ratio is ISA.

    ``constants`` is ``(A0, A1, A2, P, TR)``; the default is the fitted set.
    """
    a0, a1, a2, power, tr = constants or (
        LAPSE_A0,
        LAPSE_A1,
        LAPSE_A2,
        LAPSE_P,
        LAPSE_TR,
    )
    tau = 1 + 0.2 * mach**2
    a = a0 + a1 * (bypass_ratio - 5) * delta + a2 * (1 - delta)
    scale = 1 / (
        1 - 2 * math.log1p(math.exp(_LAPSE_SHARPNESS * (1 - tr))) / _LAPSE_SHARPNESS
    )
    # Smooth M^P: 0 and a zero slope at Mach 0.
    mach_power = (mach**2 + _MACH_EPS) ** (power / 2) - _MACH_EPS ** (power / 2)
    hot = 3 * _softplus(theta * tau - tr, _LAPSE_SHARPNESS, xp) / (1.5 + mach)
    return scale * delta * tau**3.5 * (1 - a * mach_power - hot)


def flat_rating(mach, dT, break_dT, xp=np):
    """1 below the break ISA deviation, a smooth linear loss above it."""
    tau = 1 + 0.2 * mach**2
    root_mach = _root(mach, xp)
    slope = 3 * tau / (aero.T0 * (1.5 + mach) * (1 - 0.49 * root_mach))
    return 1 - slope * _softplus(dT - break_dT, _FLAT_SHARPNESS, xp)


@dataclass(frozen=True)
class CruisePoint:
    """Published maximum cruise thrust of one engine at a flight condition."""

    engine: str
    thrust: float
    mach: float
    h: float
    source: str


class ThrustModel:
    """Available thrust of all engines in N.

    Build it with :func:`build_thrust_model`. Thrust values are per engine in N
    and ``flat_rating_temperatures`` are ISA deviations in K.
    """

    def __init__(
        self,
        *,
        engine: str | None,
        n_engines: int,
        static_thrust: float,
        continuous_thrust: float,
        bypass_ratio: float,
        flat_rating_temperatures: dict[str, float],
        rating_source: str,
        cruise_point: CruisePoint | None = None,
        correction: float | None = None,
        defaults: tuple[str, ...] = (),
        thrust_definition: str = "unspecified",
        apr_thrust: float | None = None,
        document: str | None = None,
    ):
        for label, value in (
            ("static_thrust", static_thrust),
            ("continuous_thrust", continuous_thrust),
            ("bypass_ratio", bypass_ratio),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a positive finite number")
        if correction is not None and not (
            math.isfinite(correction) and correction > 0
        ):
            raise ValueError("correction must be a positive finite number")
        self.engine = engine
        self.n_engines = int(n_engines)
        self.static_thrust = float(static_thrust)
        self.continuous_thrust = min(float(continuous_thrust), self.static_thrust)
        self.bypass_ratio = float(bypass_ratio)
        self.flat_rating_temperatures = {
            "takeoff": float(flat_rating_temperatures["takeoff"]),
            "continuous": float(flat_rating_temperatures["continuous"]),
        }
        self.rating_source = rating_source
        self.defaults = tuple(defaults)
        self.thrust_definition = thrust_definition
        self.apr_thrust = apr_thrust
        self.document = document
        self.cruise_point = cruise_point
        # The correction of the maximum climb and maximum cruise ratings applies
        # in full at the cruise point (or 35,000 ft) and fades with 1 - delta to
        # 1 at sea level. The other ratings have no correction.
        self._climb_delta_factor = max(
            MCL_DELTA_FACTOR, 1 - self.continuous_thrust / self.static_thrust
        )
        h_ref = cruise_point.h if cruise_point else CORRECTION_ALTITUDE_M
        self._correction_delta = float(atmosphere(h_ref)[0])
        self._ln_correction = 0.0
        if correction is not None:
            self._ln_correction = math.log(correction)
        elif cruise_point is not None:
            model = self.thrust("max_cruise", cruise_point.mach, cruise_point.h)
            self._ln_correction = math.log(
                self.n_engines * cruise_point.thrust / float(model)
            )
        self.correction = math.exp(self._ln_correction)

    def __repr__(self) -> str:
        return (
            f"ThrustModel(engine={self.engine!r}, n_engines={self.n_engines}, "
            f"static_thrust={self.static_thrust:.0f}, rating_source="
            f"{self.rating_source!r}, correction={self.correction:.3f})"
        )

    def thrust(self, rating, mach, h, dT=0.0, *, xp=np):
        """Total thrust in N of a rating, for any array backend ``xp``.

        ``rating`` is one of ``RATINGS``. Inputs are Mach, pressure altitude
        in m and ISA deviation in K. The function does not check its inputs.
        ``xp`` needs ``exp``, ``log``, ``sqrt`` and ``maximum`` (or ``fmax``).
        """
        if rating not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}")
        delta, theta = atmosphere(h, xp)
        level = self.static_thrust
        flat = self.flat_rating_temperatures[
            "takeoff" if rating in ("takeoff", "idle") else "continuous"
        ]
        factor = 1.0
        if rating in ("max_continuous", "max_climb", "max_cruise"):
            fade = (1 - delta) / (1 - self._correction_delta)
            factor = (1 - self._climb_delta_factor * delta) * xp.exp(
                self._ln_correction * fade
            )
            if rating == "max_cruise":
                factor = MCR_FACTOR * factor
            elif rating == "max_continuous":
                # Maximum continuous is the highest rating without a time
                # limit, so it is never below maximum climb.
                certified = self.continuous_thrust / self.static_thrust
                factor = _math(xp).maximum(certified, factor)
        elif rating == "idle":
            factor = IDLE_FRACTION
        return (
            self.n_engines
            * level
            * factor
            * lapse(mach, delta, theta, self.bypass_ratio, xp)
            * flat_rating(mach, dT, flat, xp)
        )

    def _evaluate(self, rating, mach, h, dT):
        mach = np.asarray(mach, dtype=float)
        h = np.asarray(h, dtype=float)
        dT = np.asarray(dT, dtype=float)
        if np.any(~np.isfinite(mach)) or np.any(mach < 0):
            raise ValueError("mach must be finite and not negative")
        if np.any(~np.isfinite(h)) or np.any(~np.isfinite(dT)):
            raise ValueError("h and dT must be finite")
        return self.thrust(rating, mach, h, dT)

    def max_takeoff(self, mach, h, dT=0.0):
        """Maximum take-off thrust of all engines in N (normal rating)."""
        return self._evaluate("takeoff", mach, h, dT)

    def max_continuous(self, mach, h, dT=0.0):
        """Maximum continuous thrust of all engines in N."""
        return self._evaluate("max_continuous", mach, h, dT)

    def max_climb(self, mach, h, dT=0.0):
        """Maximum climb thrust of all engines in N (with the correction)."""
        return self._evaluate("max_climb", mach, h, dT)

    def max_cruise(self, mach, h, dT=0.0):
        """Maximum cruise thrust of all engines in N (with the correction)."""
        return self._evaluate("max_cruise", mach, h, dT)

    def idle(self, mach, h, dT=0.0):
        """Idle thrust of all engines in N (a fixed fraction of take-off thrust)."""
        return self._evaluate("idle", mach, h, dT)


def build_thrust_model(
    aircraft: Aircraft | str,
    engine: str | None = None,
    *,
    static_thrust: float | None = None,
    bypass_ratio: float | None = None,
    flat_rating_temperatures: dict[str, float] | None = None,
    correction: float | None = None,
) -> ThrustModel:
    """Build the available-thrust model of an aircraft type.

    Without ``engine``, the model uses the default engine of the aircraft
    record. With ``engine``, give a name from the record's engine options.
    The ratings come from the type-certificate table; an engine without a
    table row uses the ICAO databank rated thrust and default ratings.

    ``static_thrust`` (sea-level static take-off thrust of one engine, N),
    ``bypass_ratio``, ``flat_rating_temperatures`` (``{"takeoff": K,
    "continuous": K}`` ISA deviations) and ``correction`` (a factor of the
    maximum climb and maximum cruise ratings; 1 turns it off) replace the
    table values.
    """
    aircraft = (
        load_aircraft(aircraft.upper()) if isinstance(aircraft, str) else aircraft
    )
    code = str(aircraft.icao).upper()
    record = aircraft.engine
    n_engines = record.number if record else None
    if not n_engines or n_engines < 1:
        raise ValueError(f"The {code} record has no engine count")
    options = [n for n in [record.default, *(record.options or [])] if n]
    if engine is None:
        engine = record.default
    else:
        match = next((n for n in options if n.upper() == engine.upper()), None)
        if match is None:
            raise ValueError(
                f"Engine {engine!r} is not an option of the {code} record: {options}"
            )
        engine = match
    if not engine:
        raise ValueError(f"The {code} record has no default engine")
    return _engine_model(
        engine,
        n_engines,
        static_thrust=static_thrust,
        bypass_ratio=bypass_ratio,
        flat_rating_temperatures=flat_rating_temperatures,
        correction=correction,
        owner=f"the {code} record",
    )


def _engine_model(
    engine: str,
    n_engines: int,
    *,
    static_thrust: float | None = None,
    bypass_ratio: float | None = None,
    flat_rating_temperatures: dict[str, float] | None = None,
    correction: float | None = None,
    owner: str = "the aircraft record",
) -> ThrustModel:
    ratings = _ratings()
    icao = _icao()
    variant = rating_engine(engine)
    icao_name = icao_engine(engine)
    defaults: list[str] = []
    values: dict[str, Any] = {}
    if variant is not None:
        row = ratings[variant]
        members = [
            r for r in ratings.values() if r["engine_family"] == row["engine_family"]
        ]
        static = _number(row["takeoff_thrust_n"])
        mct = _number(row["mct_thrust_n"])
        if mct is None:
            defaults.append("max_continuous_thrust")
        flat = {}
        for key, column, default in (
            ("takeoff", "takeoff_flat_temp_c", DEFAULT_TAKEOFF_FLAT_DT),
            ("continuous", "mct_flat_temp_c", DEFAULT_CONTINUOUS_FLAT_DT),
        ):
            text = row[column]
            if text:
                flat[key] = float(text) - (aero.T0 - 273.15)
            else:
                flat[key] = default
                defaults.append(f"{key}_flat_rating")
        bpr = _number(icao[icao_name]["bpr"]) if icao_name else None
        if bpr is None:
            family_bpr = [
                _number(icao[n]["bpr"])
                for r in members
                if (n := icao_engine(r["engine"]))
                and _number(icao[n]["bpr"]) is not None
            ]
            if family_bpr:
                bpr = median(family_bpr)
                defaults.append("bypass_ratio_of_family")
            else:
                other = _other_bypass_ratios()
                entry = other.get(variant) or other.get(row["engine_family"])
                if entry:
                    bpr = entry[0]
                    defaults.append(
                        "bypass_ratio_estimate"
                        if entry[1] == "estimate"
                        else "bypass_ratio_of_literature"
                    )
        values.update(
            rating_source="tcds",
            thrust_definition=row["thrust_definition"],
            apr_thrust=_number(row["apr_thrust_n"]),
            document=row["doc_id"],
        )
    elif icao_name is not None:
        row = icao[icao_name]
        static = _number(row["max_thrust"])
        mct = None
        bpr = _number(row["bpr"])
        flat = {
            "takeoff": DEFAULT_TAKEOFF_FLAT_DT,
            "continuous": DEFAULT_CONTINUOUS_FLAT_DT,
        }
        defaults += [
            "max_continuous_thrust",
            "takeoff_flat_rating",
            "continuous_flat_rating",
        ]
        values.update(rating_source="icao")
    elif static_thrust is not None and bypass_ratio is not None:
        static = static_thrust
        mct = None
        bpr = bypass_ratio
        flat = {
            "takeoff": DEFAULT_TAKEOFF_FLAT_DT,
            "continuous": DEFAULT_CONTINUOUS_FLAT_DT,
        }
        defaults += [
            "max_continuous_thrust",
            "takeoff_flat_rating",
            "continuous_flat_rating",
        ]
        values.update(rating_source="user")
    else:
        raise ValueError(
            f"Engine {engine!r} of {owner} has no type-certificate rating "
            "and no ICAO databank entry. Give static_thrust= and bypass_ratio=."
        )

    if static_thrust is not None:
        ratio = (mct or DEFAULT_MCT_RATIO * static) / static
        static = float(static_thrust)
        mct = ratio * static
    if bypass_ratio is not None:
        bpr = bypass_ratio
    if bpr is None:
        raise ValueError(f"Engine {engine!r} has no bypass ratio; give bypass_ratio=")
    if flat_rating_temperatures:
        unknown = set(flat_rating_temperatures) - {"takeoff", "continuous"}
        if unknown:
            raise ValueError("flat_rating_temperatures keys are takeoff, continuous")
        flat.update(flat_rating_temperatures)
        defaults = [d for d in defaults if d[:-12] not in flat_rating_temperatures]

    point = None
    point_name = cruise_point_engine(engine)
    if point_name is not None:
        p = _cruise_points()[point_name]
        point = CruisePoint(
            engine=point_name,
            thrust=float(p["max_cruise_thrust_lbf"]) * _LBF,
            mach=float(p["mach"]),
            h=float(p["altitude_ft"]) * _FT,
            source=p["source"],
        )
    return ThrustModel(
        engine=engine,
        n_engines=n_engines,
        static_thrust=static,
        continuous_thrust=mct or DEFAULT_MCT_RATIO * static,
        bypass_ratio=bpr,
        flat_rating_temperatures=flat,
        cruise_point=point,
        correction=correction,
        defaults=tuple(defaults),
        **values,
    )
