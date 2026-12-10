"""Transonic wave-drag formulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .core import FloatArray

# Drag-rise term above the record cruise Mach, added to the Lock wave drag:
#     dCD = DRAG_RISE_COEFFICIENT * max(M - M_on, 0)^3,
#     M_on = max(M_cruise, MMO - DRAG_RISE_ONSET_MARGIN),
# with M_cruise the record ``drag.reference_mach``. The coefficient 30 is the
# rounded least-squares fit (30.5; 29.4 to 33.1 with one type left out) to the
# measured drag rise from the cruise Mach to MMO of ten transport types (Obert,
# Aerodynamic Design of Transport Aircraft, 2009, chapter 24, as digitized by
# Krull, 2025, doi:10.7910/DVN/2UBNIE). ``tools/fit_drag_rise_term.py``
# reproduces it. The margin 0.075 limits the onset for records whose cruise
# Mach is far below MMO, so that the term adds at most 30 * 0.075^3 = 0.0127
# at MMO.
DRAG_RISE_COEFFICIENT = 30.0
DRAG_RISE_ONSET_MARGIN = 0.075


def drag_rise_onset_mach(cruise_mach: float, mmo: float | None) -> float:
    """Onset Mach of the drag-rise term: ``max(cruise_mach, mmo - margin)``.

    Without an MMO, the onset is the cruise Mach.
    """

    if mmo is None:
        return float(cruise_mach)
    return max(float(cruise_mach), float(mmo) - DRAG_RISE_ONSET_MARGIN)


@dataclass(frozen=True)
class KornLockWaveDrag:
    """Korn critical-Mach relation with Lock's fourth-power wave-drag rise.

    With ``drag_rise_onset_mach``, the wave drag also includes the cubic
    drag-rise term ``DRAG_RISE_COEFFICIENT * max(M - drag_rise_onset_mach, 0)^3``.
    The term does not depend on the lift coefficient.
    """

    wing_sweep_rad: float
    thickness_to_chord_ratio: float
    technology_factor: float = 0.95
    drag_rise_onset_mach: float | None = None

    def __post_init__(self) -> None:
        values = (
            self.wing_sweep_rad,
            self.thickness_to_chord_ratio,
            self.technology_factor,
        )
        if any(not np.isfinite(value) for value in values):
            raise ValueError("wave-drag parameters must be finite")
        if not 0.0 <= self.wing_sweep_rad < np.deg2rad(70.0):
            raise ValueError("wing sweep must lie between zero and 70 degrees")
        if not 0.02 <= self.thickness_to_chord_ratio <= 0.30:
            raise ValueError("thickness-to-chord ratio is outside model support")
        if not 0.5 <= self.technology_factor <= 1.1:
            raise ValueError("technology factor is outside model support")
        onset = self.drag_rise_onset_mach
        if onset is not None and not (np.isfinite(onset) and 0.0 < onset < 1.0):
            raise ValueError("drag-rise onset Mach must lie between zero and one")

    def _critical_mach_from_lift(self, lift: FloatArray) -> FloatArray:
        cosine = np.cos(self.wing_sweep_rad)
        return (
            self.technology_factor / cosine
            - self.thickness_to_chord_ratio / cosine**2
            - 0.1 * lift / cosine**3
            - 0.108
        )

    def critical_mach(self, lift_coefficient: ArrayLike) -> FloatArray:
        """Return the sweep-adjusted critical Mach estimate."""

        lift = np.asarray(lift_coefficient, dtype=float)
        if np.any(~np.isfinite(lift)):
            raise ValueError("lift_coefficient must be finite")
        return self._critical_mach_from_lift(lift)

    def drag_rise(self, mach: ArrayLike) -> FloatArray:
        """Return the drag-rise term; zero without an onset Mach."""

        mach_array = np.asarray(mach, dtype=float)
        if self.drag_rise_onset_mach is None:
            return np.zeros_like(mach_array)
        excess = np.maximum(mach_array - self.drag_rise_onset_mach, 0.0)
        return DRAG_RISE_COEFFICIENT * excess**3

    def evaluate(
        self, mach: ArrayLike, lift_coefficient: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """Return wave-drag increment and critical Mach in one vector pass.

        The increment includes the drag-rise term.
        """

        mach_array, lift = np.broadcast_arrays(
            np.asarray(mach, dtype=float),
            np.asarray(lift_coefficient, dtype=float),
        )
        if np.any(~np.isfinite(mach_array + lift)) or np.any(mach_array < 0.0):
            raise ValueError("Mach and lift coefficient must be finite")
        critical = self._critical_mach_from_lift(lift)
        excess = np.maximum(mach_array - critical, 0.0)
        return 20.0 * excess**4 + self.drag_rise(mach_array), critical

    def drag_coefficient_increment(
        self, mach: ArrayLike, lift_coefficient: ArrayLike
    ) -> FloatArray:
        """Return the wave-drag coefficient increment, with the drag-rise term."""

        wave, _ = self.evaluate(mach, lift_coefficient)
        return wave

    def drag_coefficient_increment_scalar(
        self, mach: float, lift_coefficient: float
    ) -> float:
        if not np.isfinite(mach + lift_coefficient) or mach < 0.0:
            raise ValueError("Mach and lift coefficient must be finite")
        lift = np.asarray(lift_coefficient, dtype=float)
        critical = float(self._critical_mach_from_lift(lift))
        excess = max(mach - critical, 0.0)
        wave = 20.0 * excess**4
        if self.drag_rise_onset_mach is not None:
            rise = max(mach - self.drag_rise_onset_mach, 0.0)
            wave += DRAG_RISE_COEFFICIENT * rise**3
        return wave
