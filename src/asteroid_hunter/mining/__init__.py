"""Aim 2: Asteroid prospecting — credible composition, resource value, Δv, and launch windows."""

from asteroid_hunter.mining.composition import (
    CompositionAssessment,
    ResourceTier,
    assess_composition,
    compute_radar_albedo,
)
from asteroid_hunter.mining.pipeline import run_mining_scan
from asteroid_hunter.mining.sources import (
    NHATSClient,
    SBDBPhysicalClient,
    SsODNetClient,
    fetch_jwst_spectra_batch,
)
from asteroid_hunter.mining.windows import (
    LaunchWindowEstimate,
    compute_lambert_windows,
    shoemaker_helin_dv,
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
    "compute_radar_albedo",
    "fetch_jwst_spectra_batch",
    "run_mining_scan",
    "shoemaker_helin_dv",
    "solve_lambert_universal",
]
