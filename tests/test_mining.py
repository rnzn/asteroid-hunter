"""Unit tests for Aim 2: composition disambiguation, Lambert launch windows, DuckDB storage, and HTML report."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from asteroid_hunter.config import Settings
from asteroid_hunter.dashboard.mining_report import generate_mining_report
from asteroid_hunter.dashboard.server import create_app
from asteroid_hunter.mining.composition import (
    ResourceTier,
    assess_composition,
    compute_radar_albedo,
)
from asteroid_hunter.mining.windows import (
    AU_KM,
    MU_SUN,
    compute_lambert_windows,
    dv_from_leo,
    shoemaker_helin_dv,
    solve_lambert_universal,
    synodic_period_years,
)
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import (
    LaunchWindowRecord,
    MiningProspectRecord,
    SpectrumRecord,
    TaxonomyRecord,
)


def test_x_complex_albedo_and_radar_disambiguation() -> None:
    # Dark X-type -> P-carbonaceous (water/volatiles)
    p_dark = assess_composition(tax_class="X", albedo_pv=0.045, diameter_m=300.0)
    assert p_dark.resource_tier == ResourceTier.WATER_VOLATILES
    assert "carbonaceous" in p_dark.tax_class
    assert p_dark.est_water_tonnes is not None and p_dark.est_water_tonnes > 0

    # Moderate-albedo X-type -> M-metallic candidate with honest caveat
    m_cand = assess_composition(tax_class="Xk", albedo_pv=0.16, diameter_m=500.0)
    assert m_cand.resource_tier == ResourceTier.METALS_PGM
    assert "M-candidate" in m_cand.tax_class
    assert not m_cand.radar_metal_confirmed
    assert m_cand.pgm_ppm_nom >= 8.0
    assert any("radar" in c.lower() for c in m_cand.caveats)

    # Radar-confirmed metallic core (1986 DA benchmark: OC=2.4e6 m^2, D=2300m -> sigma_hat_OC=0.578, CPR=0.09)
    alb_1986da = compute_radar_albedo(2_400_000.0, 2300.0)
    assert alb_1986da is not None and 0.55 <= alb_1986da <= 0.60
    m_radar = assess_composition(
        tax_class="M", radar_albedo=alb_1986da, radar_cpr=0.09, diameter_m=2300.0
    )
    assert m_radar.resource_tier == ResourceTier.METALS_PGM
    assert m_radar.radar_metal_confirmed is True
    assert m_radar.pgm_ppm_nom >= 15.0
    assert m_radar.est_pgm_tonnes is not None and m_radar.est_pgm_tonnes > 0
    assert m_radar.est_cobalt_tonnes is not None and m_radar.est_cobalt_tonnes > 0

    # High-CPR E-type enstatite sanity check (3103 Eger benchmark: sigma_hat_OC=0.351, CPR=0.80 -> NOT metal!)
    e_radar = assess_composition(
        tax_class="Xe", albedo_pv=0.64, radar_albedo=0.351, radar_cpr=0.80, diameter_m=1500.0
    )
    assert e_radar.resource_tier == ResourceTier.SILICATE_ISRU
    assert e_radar.radar_metal_confirmed is False
    assert "E-enstatite" in e_radar.tax_class

    # Elongated S-type with broadside radar echo (2003 SD220 benchmark) must remain SILICATE_ISRU
    s_broadside = assess_composition(
        tax_class="S", albedo_pv=0.34, radar_albedo=0.43, radar_cpr=0.20, diameter_m=790.0
    )
    assert s_broadside.resource_tier == ResourceTier.SILICATE_ISRU
    assert s_broadside.radar_metal_confirmed is False

    # Bright X-type -> E-enstatite (silicate ISRU)
    e_bright = assess_composition(tax_class="Xe", albedo_pv=0.46, diameter_m=200.0)
    assert e_bright.resource_tier == ResourceTier.SILICATE_ISRU
    assert "E-enstatite" in e_bright.tax_class

    # Bare X-type with no albedo or radar -> NEEDS_RECON with capped credibility
    x_bare = assess_composition(tax_class="X")
    assert x_bare.resource_tier == ResourceTier.NEEDS_RECON
    assert x_bare.composition_confidence <= 40.0
    assert any("albedo" in c.lower() for c in x_bare.caveats)


def test_hydrated_carbonaceous_and_spin_barrier() -> None:
    bennu_like = assess_composition(
        tax_class="Ch",
        albedo_pv=0.044,
        diameter_m=490.0,
        density_kg_m3=1190.0,
        rot_period_hr=4.296,
        has_jwst_spectrum=True,
        n_literature_refs=5,
        orbit_condition_code=0,
    )
    assert bennu_like.resource_tier == ResourceTier.WATER_VOLATILES
    assert bennu_like.composition_confidence >= 90.0
    assert bennu_like.spin_feasibility == "BENIGN"
    assert bennu_like.est_water_tonnes is not None and bennu_like.est_water_tonnes > 1e6

    fast_rock = assess_composition(tax_class="S(IV)", albedo_pv=0.22, rot_period_hr=0.9)
    assert fast_rock.resource_tier == ResourceTier.SILICATE_ISRU
    assert fast_rock.spin_feasibility == "FAST_MONOLITH"
    assert any("2.2 hr" in c for c in fast_rock.caveats)

    unknown_rock = assess_composition()
    assert unknown_rock.resource_tier == ResourceTier.NEEDS_RECON
    assert unknown_rock.composition_confidence == 0.0
    assert len(unknown_rock.caveats) >= 1


def test_lambert_earth_to_mars_and_bennu_windows() -> None:
    # Shoemaker-Helin fast pre-screener sanity check (Bennu low dv vs 1986 DA high dv)
    sh_bennu = shoemaker_helin_dv(1.126, 0.204, 6.03)
    sh_1986da = shoemaker_helin_dv(2.813, 0.585, 4.29)
    assert sh_bennu is not None and 4.5 <= sh_bennu <= 7.5
    assert sh_1986da is not None and sh_1986da > sh_bennu + 1.0

    # Near-Hohmann transfer from 1.0 AU to 1.524 AU (172 deg transfer angle, 255 days)
    r1 = np.array([1.0 * AU_KM, 0.0, 0.0])
    ang = math.radians(172.0)
    r2 = np.array([1.524 * AU_KM * math.cos(ang), 1.524 * AU_KM * math.sin(ang), 0.0])
    v_earth = np.array([0.0, math.sqrt(MU_SUN / (1.0 * AU_KM)), 0.0])
    v_mars = np.array(
        [
            -math.sqrt(MU_SUN / (1.524 * AU_KM)) * math.sin(ang),
            math.sqrt(MU_SUN / (1.524 * AU_KM)) * math.cos(ang),
            0.0,
        ]
    )

    sol = solve_lambert_universal(r1, r2, 255.0 * 86400.0, prograde=True)
    assert sol is not None
    v1, v2 = sol
    v_inf_dep = float(np.linalg.norm(v1 - v_earth))
    v_inf_arr = float(np.linalg.norm(v2 - v_mars))
    dv_tot = dv_from_leo(v_inf_dep) + v_inf_arr
    assert 2.6 <= v_inf_dep <= 3.6
    assert 5.5 <= dv_tot <= 7.0

    # Synodic cadence check for Bennu (a=1.126 AU -> ~6.0 yr)
    syn = synodic_period_years(1.1264)
    assert syn is not None and 5.5 <= syn <= 6.5

    # Real Bennu J2000-ish orbital elements over 2027-2036
    windows, porkchop = compute_lambert_windows(
        a_au=1.12639,
        e=0.20375,
        inc_deg=6.0349,
        om_deg=2.0609,
        w_deg=66.2231,
        ma_deg=101.7039,
        epoch_mjd=55562.0,
        start_mjd=61406.0,
        years=9.0,
        dep_step_days=40.0,
        tof_days_grid=(140, 200, 260, 320),
        max_windows=4,
        return_porkchop=True,
    )
    assert len(windows) >= 2
    assert min(w.dv_total_km_s for w in windows) < 7.5
    assert porkchop is not None
    assert len(porkchop["tof_days"]) == 4
    assert len(porkchop["dv_grid"]) == 4


def test_aim2_duckdb_persistence_report_and_api(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()

    pork = {
        "dep_dates": ["2027-01-01", "2028-01-01", "2029-01-01"],
        "tof_days": [160, 220],
        "dv_grid": [[5.2, 6.1, 4.9], [5.8, 5.4, 5.1]],
    }
    prospect = MiningProspectRecord(
        designation="101955",
        fullname="101955 Bennu (1999 RQ36)",
        resource_tier=ResourceTier.WATER_VOLATILES.value,
        tax_class="B",
        albedo_pv=0.044,
        diameter_m=490.0,
        rot_period_hr=4.296,
        density_kg_m3=1190.0,
        orbit_condition_code=0,
        a_au=1.126,
        e=0.204,
        inc_deg=6.03,
        composition_confidence=92.0,
        resource_value_score=88.0,
        accessibility_score=29.0,
        feasibility_score=10.0,
        mining_score=88.4,
        best_dv_km_s=5.09,
        best_launch_utc="2028-09-12",
        best_arrive_utc="2029-04-02",
        best_tof_days=202.0,
        best_dv_source="NASA_JPL_NHATS (round-trip)",
        n_viable_trajectories=1240,
        synodic_period_yr=6.1,
        water_mass_frac_pct=6.0,
        metal_mass_frac_pct=1.0,
        total_mass_tonnes=7.3e7,
        est_water_tonnes=4.4e6,
        est_metal_tonnes=7.3e5,
        spin_feasibility="BENIGN",
        has_jwst_spectrum=True,
        evidence_summary="Carbonaceous B-type spectrum; albedo p_V=0.044; density=1190 kg/m3",
        references_json=json.dumps(["Lauretta2019", "Binzel2015"]),
        caveats_json=json.dumps([]),
        porkchop_json=json.dumps(pork),
    )

    with CatalogStore(settings.db_path) as store:
        store.upsert_taxonomy(
            [
                TaxonomyRecord(
                    designation="101955",
                    tax_class="B",
                    albedo_pv=0.044,
                    rotation_period_hr=4.296,
                    composition_confidence=92.0,
                    resource_tier=ResourceTier.WATER_VOLATILES.value,
                )
            ]
        )
        store.upsert_spectra(
            [
                SpectrumRecord(
                    spectrum_id="JWST:101955:spec1",
                    designation="101955",
                    instrument="JWST/NIRSpec",
                    source_ref="MAST Prog 1234",
                )
            ]
        )
        store.upsert_launch_windows(
            [
                LaunchWindowRecord(
                    window_id="NHATS:101955:min_dv:2028-09-12",
                    designation="101955",
                    depart_utc="2028-09-12",
                    arrive_utc="2029-04-02",
                    delta_v_km_s=5.09,
                    tof_days=202.0,
                    mission_type="NHATS_ROUNDTRIP",
                    source_model="NASA_JPL_NHATS",
                )
            ]
        )
        store.upsert_mining_prospects([prospect])

        rows = store.list_mining_prospects(resource_tier="WATER_VOLATILES", max_dv_km_s=6.0)
        assert len(rows) == 1
        assert rows[0].designation == "101955"

        pq = store.export_parquet(tmp_path / "parquet")
        assert (tmp_path / "parquet" / "mining_prospects.parquet").exists()
        assert (tmp_path / "parquet" / "launch_windows.parquet").exists()
        assert len(pq) == 8

        html_out = tmp_path / "mining_report.html"
        html = generate_mining_report(store, output_path=html_out)
        assert html_out.exists()
        assert "101955 Bennu" in html
        assert "Porkchop Plot" in html

    client = TestClient(create_app(settings))
    r_html = client.get("/mining")
    assert r_html.status_code == 200
    assert "101955 Bennu" in r_html.text

    r_api = client.get("/api/mining/prospects", params={"resource_tier": "WATER_VOLATILES"})
    assert r_api.status_code == 200
    data = r_api.json()
    assert len(data) == 1
    assert data[0]["designation"] == "101955"


def test_1d_spectroscopy_band_fitting_m_s_and_ch() -> None:
    from asteroid_hunter.mining.spectra import analyze_reflectance_spectrum

    wl = np.linspace(0.45, 2.45, 160)

    # 1. Classic featureless red metallic M-type continuum (+22%/um slope, no 1um/2um bands)
    rf_m = 1.0 + 0.22 * (wl - 1.25)
    sa_m = analyze_reflectance_spectrum("6178", wl, rf_m, instrument="IRTF/SpeX")
    assert sa_m is not None
    assert sa_m.slope_pct_per_um is not None and 18.0 <= sa_m.slope_pct_per_um <= 26.0
    assert sa_m.band_1um_depth_pct is not None and abs(sa_m.band_1um_depth_pct) < 2.5
    assert "metallic" in sa_m.spectral_verdict.lower()

    # 2. Classic S-type stony asteroid with strong 1 um (14%) & 2 um (10%) olivine/pyroxene dips
    rf_s = (
        1.0
        + 0.15 * (wl - 1.25)
        - 0.14 * np.exp(-0.5 * ((wl - 0.96) / 0.08) ** 2)
        - 0.10 * np.exp(-0.5 * ((wl - 1.95) / 0.10) ** 2)
    )
    sa_s = analyze_reflectance_spectrum("433", wl, rf_s, instrument="IRTF/SpeX")
    assert sa_s is not None
    assert sa_s.band_1um_depth_pct is not None and sa_s.band_1um_depth_pct >= 10.0
    assert sa_s.band_2um_depth_pct is not None and sa_s.band_2um_depth_pct >= 6.0
    assert "silicate" in sa_s.spectral_verdict.lower()

    # 3. Hydrated Ch-type carbonaceous with 0.7 um phyllosilicate band (5%)
    rf_ch = 1.0 - 0.02 * (wl - 1.25) - 0.055 * np.exp(-0.5 * ((wl - 0.70) / 0.04) ** 2)
    sa_ch = analyze_reflectance_spectrum("19", wl, rf_ch, instrument="SMASS+SpeX")
    assert sa_ch is not None
    assert sa_ch.band_07um_depth_pct is not None and sa_ch.band_07um_depth_pct >= 3.5
    assert "0.7" in sa_ch.spectral_verdict


def test_mission_engineering_payloads_roundtrip_and_recon() -> None:
    from asteroid_hunter.batch_hunt import _visit_key
    from asteroid_hunter.mining.mission import (
        compute_recon_observability,
        compute_roundtrip_estimate,
        compute_vehicle_payloads,
    )

    # Vehicle payload sanity check at C3=12 km^2/s^2, dv_arr=1.8 km/s, dv_total=5.4 km/s
    vehs = compute_vehicle_payloads(c3_km2_s2=12.0, dv_arr_km_s=1.8, dv_total_km_s=5.4)
    assert len(vehs) == 3
    fh = next(v for v in vehs if "Falcon Heavy" in v.vehicle)
    star = next(v for v in vehs if "Starship" in v.vehicle)
    assert 5000.0 <= fh.delivered_chem_kg <= 12000.0
    assert fh.delivered_sep_kg > fh.delivered_chem_kg
    assert star.delivered_chem_kg > fh.delivered_chem_kg

    # Round-trip return & 2027-2032 JWST FOR + Goldstone recon on Bennu elements
    recon = compute_recon_observability(
        a_au=1.12639,
        e=0.20375,
        inc_deg=6.0349,
        om_deg=2.0609,
        w_deg=66.2231,
        ma_deg=101.7039,
        epoch_mjd=55562.0,
        h_mag=20.6,
        diameter_m=490.0,
    )
    assert recon.best_close_approach_utc is not None
    assert recon.min_earth_dist_au is not None and recon.min_earth_dist_au < 1.0
    assert recon.jwst_best_window is not None and recon.jwst_windows_count >= 1
    assert recon.goldstone_snr_est is not None and recon.goldstone_snr_est > 0

    rt = compute_roundtrip_estimate(
        a_au=1.12639,
        e=0.20375,
        inc_deg=6.0349,
        om_deg=2.0609,
        w_deg=66.2231,
        ma_deg=101.7039,
        epoch_mjd=55562.0,
        outbound_depart_utc="2030-10-04",
        outbound_arrive_utc="2031-05-02",
        dv_outbound_km_s=5.18,
    )
    assert rt is not None
    assert rt.dv_roundtrip_km_s > rt.dv_outbound_km_s
    assert rt.earth_entry_km_s <= 14.5

    # Batch hunter MAST visit grouping sanity check
    assert _visit_key("jw07041001001_02101_00001_mirimage") == "jw07041001001_02101"
    assert _visit_key("jw07041001001_02101_00004_mirimage") == "jw07041001001_02101"

