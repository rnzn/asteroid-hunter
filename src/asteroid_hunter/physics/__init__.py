"""Astrophysics & planetary-defense modules: sizing, known-object cross-matching, and threat scoring."""

from asteroid_hunter.physics.scoring import (
    classify_angular_rate,
    compute_city_killer_score,
    estimate_impact_energy_mt,
)
from asteroid_hunter.physics.sizing import (
    DiameterEstimate,
    diameter_from_h_mag,
    neatm_diameter_from_flux_jy,
    neatm_flux_jy,
)
from asteroid_hunter.physics.xmatch import KnownObjectMatch, KnownObjectMatcher

__all__ = [
    "DiameterEstimate",
    "KnownObjectMatch",
    "KnownObjectMatcher",
    "classify_angular_rate",
    "compute_city_killer_score",
    "diameter_from_h_mag",
    "estimate_impact_energy_mt",
    "neatm_diameter_from_flux_jy",
    "neatm_flux_jy",
]
