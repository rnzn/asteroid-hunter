"""Unit tests for optical H-mag sizing, NEATM thermal IR sizing, impact energy, and priority scoring."""

from __future__ import annotations

import pytest

from asteroid_hunter.physics.scoring import (
    classify_angular_rate,
    compute_city_killer_score,
    estimate_impact_energy_mt,
)
from asteroid_hunter.physics.sizing import (
    diameter_from_h_mag,
    neatm_diameter_from_flux_jy,
    neatm_flux_jy,
)
from asteroid_hunter.storage.schema import OrbitClass


def test_h_mag_sizing_benchmark_apophis_and_bennu() -> None:
    # Apophis H ~ 19.7 -> ~340-400 m nominal (p_V = 0.14 -> ~408 m, p_V = 0.25 -> ~305 m)
    apophis = diameter_from_h_mag(19.7)
    assert 280.0 <= apophis.min_m <= 340.0
    assert 370.0 <= apophis.nom_m <= 450.0
    assert apophis.max_m > apophis.nom_m > apophis.min_m

    # City-killer H = 22.0 -> ~140 m nominal
    ck = diameter_from_h_mag(22.0)
    assert 100.0 <= ck.nom_m <= 160.0


def test_neatm_forward_inverse_roundtrip() -> None:
    true_d_m = 120.0
    flux = neatm_flux_jy(
        diameter_m=true_d_m,
        wavelength_um=10.0,
        r_helio_au=1.30,
        delta_obs_au=0.40,
        phase_angle_deg=20.0,
        eta=1.0,
    )
    assert flux > 0.0
    est = neatm_diameter_from_flux_jy(
        flux_jy=flux,
        wavelength_um=10.0,
        r_helio_au=1.30,
        delta_obs_au=0.40,
        phase_angle_deg=20.0,
        eta_nom=1.0,
    )
    assert est.nom_m == pytest.approx(true_d_m, rel=1e-3)
    assert est.min_m < est.nom_m < est.max_m
    assert est.method == "NEATM"


def test_impact_energy_chelyabinsk_and_tunguska_scales() -> None:
    # ~20 m at v_inf ~15 km/s -> ~0.4-0.5 Mt TNT
    e_20 = estimate_impact_energy_mt(20.0, v_inf_km_s=15.0)
    assert e_20 is not None and 0.2 <= e_20 <= 1.0

    # ~60 m (Tunguska scale) -> ~10-20 Mt TNT
    e_60 = estimate_impact_energy_mt(60.0, v_inf_km_s=15.0)
    assert e_60 is not None and 5.0 <= e_60 <= 25.0

    # ~140 m (regional devastation) -> ~100-350 Mt TNT
    e_140 = estimate_impact_energy_mt(140.0, v_inf_km_s=15.0)
    assert e_140 is not None and 100.0 <= e_140 <= 350.0


def test_classification_and_city_killer_priority_ordering() -> None:
    assert classify_angular_rate(150.0) == OrbitClass.NEO_CANDIDATE
    assert classify_angular_rate(30.0) == OrbitClass.MBA_CANDIDATE
    assert classify_angular_rate(None, earth_moid_au=0.01, diam_nom_m=150.0) == OrbitClass.PHA_CANDIDATE

    # Unconfirmed 140 m PHA must strongly outrank a known 15 m Main-Belt object
    score_high = compute_city_killer_score(
        diam_nom_m=140.0,
        orbit_class=OrbitClass.PHA_CANDIDATE,
        earth_moid_au=0.008,
        is_known=False,
        arc_hours=6.0,
        snr_stacked=8.0,
        half_stack_consistent=True,
    )
    score_low = compute_city_killer_score(
        diam_nom_m=15.0,
        orbit_class=OrbitClass.MBA_CANDIDATE,
        is_known=True,
        arc_hours=500.0,
        snr_stacked=6.0,
        half_stack_consistent=True,
    )
    assert score_high >= 85.0
    assert score_low <= 35.0
    assert score_high > score_low
