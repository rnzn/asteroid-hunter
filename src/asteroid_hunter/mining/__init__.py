"""Aim 2: Asteroid prospecting — credible composition, resource value, Δv, and launch windows."""

from asteroid_hunter.mining.composition import (
    CompositionAssessment,
    ResourceTier,
    assess_composition,
)
from asteroid_hunter.mining.pipeline import run_mining_scan
from asteroid_hunter.mining.sources import (
    NHATSClient,
    SBDBPhysicalClient,
    SsODNetClient,
)
from asteroid_hunter.mining.windows import (
    LaunchWindowEstimate,
    compute_lambert_windows,
    solve_lambert_universal,
)

__all__ = [
    "CompositionAssessment",
    "LaunchWindowEstimate",
    "NHATSClient",
    "ResourceTier",
    "SBDBPhysicalClient",
    "SsODNetClient",
    "assess_composition",
    "compute_lambert_windows",
    "run_mining_scan",
    "solve_lambert_universal",
]
