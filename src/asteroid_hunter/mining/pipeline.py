"""End-to-end Aim 2 Asteroid Mining Prospecting Pipeline (Full 1,394-NEO Scan + Radar Cross-Match).

Combines:
1. Full NASA JPL SBDB characterized NEO catalog (~1,394 NEOs) pre-screened via Shoemaker-Helin delta-v
2. NASA JPL NHATS accessible NEO catalog (dv <= 10 km/s) & future (>= 2027) precomputed trajectories
3. IMCCE SsODNet Datacloud peer-reviewed literature & planetary radar cross-match (Arecibo/Goldstone
   OC radar cross-section -> radar albedo sigma_hat_OC, circular polarization ratio mu_c / CPR,
   majority-vote taxonomy, albedo, bulk density, spin)
4. STScI MAST CAOM batch lookup for public JWST NIRSpec/MIRI asteroid spectra
5. Universal-variable 2-body Lambert solver for 2027-2036 rendezvous windows & porkchop grids
6. Three transparent 0-100 profile scores: Balanced, Metals/PGM Ore, and Water/Propellant Depot
"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from asteroid_hunter.config import Settings
from asteroid_hunter.mining.composition import (
    ResourceTier,
    assess_composition,
    compute_radar_albedo,
)
from asteroid_hunter.mining.mission import (
    ReconObservabilityPlan,
    compute_recon_observability,
    compute_roundtrip_estimate,
    compute_vehicle_payloads,
)
from asteroid_hunter.mining.sources import (
    NHATSClient,
    NHATSTarget,
    SBDBPhysicalClient,
    SBDBPhysicalRecord,
    SsODNetClient,
    SsODNetEnrichment,
    fetch_jwst_spectra_batch,
)
from asteroid_hunter.mining.spectra import SMASSCatalogClient, SpectralAnalysis
from asteroid_hunter.mining.windows import (
    LaunchWindowEstimate,
    compute_lambert_windows,
    shoemaker_helin_dv,
    synodic_period_years,
)
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import (
    LaunchWindowRecord,
    MiningProspectRecord,
    SpectrumRecord,
    TaxonomyRecord,
)

# Earliest future departure date to consider for forward mission planning
MIN_FUTURE_DEPART_UTC = "2027-01-01"

# Curated benchmark NEOs spanning radar-confirmed metallic, hydrated carbonaceous, silicate, JWST, & recon
BENCHMARK_DESIGNATIONS: tuple[str, ...] = (
    # Hydrated carbonaceous / water benchmarks
    "101955",  # Bennu (B-type, OSIRIS-REx, Arecibo radar)
    "162173",  # Ryugu (Cb-type, Hayabusa2)
    "341843",  # 2008 EV5 (C/B-type)
    "2100",  # Ra-Shalom (Xc/C-type, Virkki+2022 radar)
    "3200",  # Phaethon (B-type, public JWST NIRSpec)
    # Metallic / M-type / radar-observed X-complex benchmarks
    "6178",  # 1986 DA (Radar-confirmed metallic M-type, Ostro+1991b sigma_hat_OC=0.58)
    "3554",  # Amun (Classic X/M-debated NEA)
    "436724",  # 2011 UW158 (Famous platinum-headline radar-observed Xc/M-debated NEA)
    "85990",  # 1999 JV6 (Xk moderate-albedo M-candidate, a=1.01 AU)
    "48603",  # 1995 BC2 (X moderate-albedo M-candidate, p_V=0.23)
    "3103",  # Eger (Classic E-type enstatite with high radar CPR=0.80 — false-metal sanity check!)
    "4660",  # Nereus (Xe-type bright E-enstatite, ultra-accessible)
    "10302",  # 1989 ML (X-type ultra-accessible)
    # Silicate / sample-return / radar / JWST benchmarks
    "99942",  # Apophis (Sq-type, 2029 close approach)
    "433",  # Eros (S-type, NEAR Shoemaker + Virkki+2022 radar)
    "25143",  # Itokawa (S(IV)-type, Hayabusa)
    "65803",  # Didymos (S-type, DART + public JWST NIRSpec + radar)
    "4179",  # Toutatis (S-type, extensive Goldstone/Arecibo radar)
    "29075",  # 1950 DA (Radar-observed metallic/EM candidate)
    "53319",  # 1999 JM8 (Slow-tumbler radar-observed X/C NEA)
    "1943",  # Anteros (L-type)
    "469219",  # Kamo'oalewa (2016 HO3 Earth quasi-satellite, Tianwen-2)
    "2000 SG344",  # Ultra-low dv NHATS target needing composition recon
)


def _extract_proper_name(fullname: str) -> str | None:
    cleaned = re.sub(r"\([^)]*\)", "", fullname).strip()
    parts = cleaned.split()
    if len(parts) >= 2 and parts[0].isdigit():
        name = " ".join(parts[1:]).strip()
        if len(name) >= 4 and not re.match(r"^\d{4}\s+[A-Z]", name):
            return name
    return None


def _extract_provisional(fullname: str) -> str | None:
    m = re.search(r"\(([^)]+)\)", fullname)
    return m.group(1).strip() if m else None


def _jwst_candidate_tokens(designation: str, fullname: str) -> list[str]:
    proper = _extract_proper_name(fullname)
    if proper:
        ascii_name = re.sub(r"[^A-Za-z0-9 \-]+", "", proper).strip().upper()
        if len(ascii_name) >= 4:
            return [ascii_name]
    prov = _extract_provisional(fullname)
    if prov and len(prov) >= 6:
        return [prov.upper()]
    if not designation.isdigit() and len(designation) >= 6:
        return [designation.upper()]
    return []


def _is_xm_tagged(rec: SBDBPhysicalRecord) -> bool:
    if rec.spec_b and rec.spec_b.strip().upper().startswith(("X", "M")):
        return True
    if rec.spec_t and any(c in rec.spec_t.strip().upper() for c in ("M", "X", "E", "P")):
        return True
    return False


def _is_carbonaceous_tagged(rec: SBDBPhysicalRecord) -> bool:
    if rec.spec_b and rec.spec_b.strip().upper().startswith(("C", "B", "D", "P", "F", "G", "T")):
        return True
    if rec.spec_t and any(c in rec.spec_t.strip().upper() for c in ("C", "B", "D", "F", "G")):
        return True
    if rec.albedo is not None and rec.albedo <= 0.085:
        return True
    return False


def _estimate_diameter_m(
    nhats: NHATSTarget | None,
    sbdb: SBDBPhysicalRecord | None,
    ssodnet: SsODNetEnrichment | None,
    albedo_pv: float | None,
    h_mag: float | None,
) -> float | None:
    if sbdb and sbdb.diameter_km and sbdb.diameter_km > 0:
        return round(sbdb.diameter_km * 1000.0, 1)
    if ssodnet and ssodnet.diameters_km:
        return round(float(median(ssodnet.diameters_km)) * 1000.0, 1)
    if h_mag is not None and albedo_pv is not None and albedo_pv > 0.005:
        d_km = (1329.0 / (albedo_pv**0.5)) * (10.0 ** (-0.2 * h_mag))
        return round(d_km * 1000.0, 1)
    if nhats and nhats.min_size_m and nhats.max_size_m:
        return round((nhats.min_size_m * nhats.max_size_m) ** 0.5, 1)
    if h_mag is not None:
        d_km = (1329.0 / (0.14**0.5)) * (10.0 ** (-0.2 * h_mag))
        return round(d_km * 1000.0, 1)
    return None


def _compute_profile_scores(
    *,
    best_dv_km_s: float | None,
    resource_value_score: float,
    metal_value_score: float,
    water_value_score: float,
    composition_confidence: float,
    radar_metal_confirmed: bool,
    spin_feasibility: str,
    diameter_m: float | None,
    orbit_condition_code: int | None,
) -> dict[str, float]:
    """Compute transparent 0-100 scores for Balanced, Metals/PGM, and Water/Propellant profiles."""
    # Physical & operational feasibility (0-10 pts)
    spin_pts = {
        "BENIGN": 5.0,
        "SLOW_TUMBLER": 3.5,
        "UNKNOWN": 2.0,
        "FAST_MONOLITH": 0.5,
    }.get(spin_feasibility, 2.0)

    if diameter_m is None:
        size_pts = 1.0
    elif 20.0 <= diameter_m <= 2500.0:
        size_pts = 3.0
    elif diameter_m > 2500.0:
        size_pts = 2.5
    elif diameter_m >= 10.0:
        size_pts = 1.5
    else:
        size_pts = 0.5

    if orbit_condition_code is not None and orbit_condition_code <= 1:
        occ_pts = 2.0
    elif orbit_condition_code is not None and orbit_condition_code <= 3:
        occ_pts = 1.0
    else:
        occ_pts = 0.0
    feas_pts = min(10.0, spin_pts + size_pts + occ_pts)

    # 1. Balanced Profile (Access 35 + Resource 30 + Credibility 25 + Feasibility 10)
    acc_bal = (
        0.0
        if best_dv_km_s is None
        else max(0.0, min(35.0, 35.0 * (10.5 - best_dv_km_s) / (10.5 - 4.0)))
    )
    bal_total = round(
        min(100.0, acc_bal + 0.30 * resource_value_score + 0.25 * composition_confidence + feas_pts),
        1,
    )

    # 2. Metals / PGM Profile (Metal/PGM Ore 38 + Metallic-envelope Access 30 + Credibility/Radar 24 + Feas 8)
    # Uses a wider 4.5-12.5 km/s accessibility curve so real metallic NEAs (6-11.5 km/s) separate cleanly
    acc_met = (
        0.0
        if best_dv_km_s is None
        else max(0.0, min(30.0, 30.0 * (12.5 - best_dv_km_s) / (12.5 - 4.5)))
    )
    radar_bonus = 4.0 if radar_metal_confirmed else 0.0
    met_total = round(
        min(
            100.0,
            0.38 * metal_value_score
            + acc_met
            + min(24.0, 0.24 * composition_confidence + radar_bonus)
            + 0.8 * feas_pts,
        ),
        1,
    )

    # 3. Water / Propellant Depot Profile (Water/Hydration 38 + Access 32 + Credibility 22 + Feas 8)
    acc_wat = (
        0.0
        if best_dv_km_s is None
        else max(0.0, min(32.0, 32.0 * (9.5 - best_dv_km_s) / (9.5 - 4.0)))
    )
    wat_total = round(
        min(
            100.0,
            0.38 * water_value_score + acc_wat + 0.22 * composition_confidence + 0.8 * feas_pts,
        ),
        1,
    )

    return {
        "mining_score": bal_total,
        "metals_score": met_total,
        "water_score": wat_total,
        "accessibility_score": round(acc_bal, 1),
        "feasibility_score": round(feas_pts, 1),
    }


def _parse_nhats_window(
    designation: str, traj: dict[str, Any] | None, label: str
) -> LaunchWindowRecord | None:
    if not traj or not isinstance(traj, dict):
        return None
    launch = str(traj.get("launch") or "").strip()
    dv = traj.get("dv_total")
    dur_out = traj.get("dur_out")
    dur_total = traj.get("dur_total")
    if not launch or dv is None:
        return None
    if launch[:10] < MIN_FUTURE_DEPART_UTC:
        return None
    try:
        dv_f = float(dv)
        tof_out = float(dur_out) if dur_out is not None else float(dur_total or 180.0) / 2.0
        dep_dt = datetime.strptime(launch[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        arr_dt = dep_dt + timedelta(days=int(round(tof_out)))
        arr_str = arr_dt.strftime("%Y-%m-%d")
    except Exception:
        return None

    return LaunchWindowRecord(
        window_id=f"NHATS:{designation}:{label}:{launch[:10]}",
        designation=designation,
        depart_utc=launch[:10],
        arrive_utc=arr_str,
        delta_v_km_s=round(dv_f, 3),
        tof_days=round(float(dur_total or tof_out), 1),
        mission_type="NHATS_ROUNDTRIP",
        source_model="NASA_JPL_NHATS",
    )


def _select_tax_class(
    sbdb: SBDBPhysicalRecord | None, ssodnet: SsODNetEnrichment | None
) -> str | None:
    """Choose highest-priority taxonomy (SBDB Bus-DeMeo > SsODNet consensus > Tholen)."""
    if sbdb and sbdb.spec_b:
        return sbdb.spec_b
    if ssodnet and ssodnet.tax_classes:
        counts = Counter(ssodnet.tax_classes)
        scheme_rank = {"mahlke": 3, "bus-demeo": 2, "smass": 2, "bus": 2, "tholen": 1}
        best_rank_for_cls: dict[str, int] = {}
        for cls, scheme in zip(ssodnet.tax_classes, ssodnet.tax_schemes):
            r = max((v for k, v in scheme_rank.items() if k in scheme.lower()), default=0)
            best_rank_for_cls[cls] = max(best_rank_for_cls.get(cls, 0), r)
        return max(counts.keys(), key=lambda c: (counts[c], best_rank_for_cls.get(c, 0)))
    if sbdb and sbdb.spec_t:
        return sbdb.spec_t
    return None


def _enrich_single_target(
    designation: str,
    nhats_row: NHATSTarget | None,
    sbdb_row: SBDBPhysicalRecord | None,
    sh_dv_km_s: float | None,
    nhats_client: NHATSClient,
    ssodnet_client: SsODNetClient,
    smass_client: SMASSCatalogClient,
    jwst_hits: list[dict[str, Any]],
    *,
    fetch_nhats_detail: bool = False,
    compute_porkchop: bool = False,
    fetch_1d_spectrum: bool = True,
) -> tuple[
    MiningProspectRecord,
    TaxonomyRecord,
    list[SpectrumRecord],
    list[LaunchWindowRecord],
]:
    fullname = (
        (sbdb_row.full_name if sbdb_row else None)
        or (nhats_row.fullname if nhats_row else None)
        or designation
    )
    prov = _extract_provisional(fullname)

    # 1. Live per-target enrichments (SsODNet literature + planetary radar; NHATS detail; SMASS 1D spectrum)
    ssodnet = ssodnet_client.fetch_enrichment(designation)
    nhats_detail = nhats_client.fetch_target_detail(designation) if fetch_nhats_detail else None
    spec_analysis: SpectralAnalysis | None = (
        smass_client.fetch_best_spectrum(designation, provisional=prov) if fetch_1d_spectrum else None
    )

    # 2. Merge physical measurements & planetary radar cross-match
    tax_raw = _select_tax_class(sbdb_row, ssodnet)
    albedo_pv: float | None = None
    if sbdb_row and sbdb_row.albedo is not None:
        albedo_pv = sbdb_row.albedo
    elif ssodnet.albedos:
        albedo_pv = round(float(median(ssodnet.albedos)), 4)

    density_kg_m3: float | None = (
        round(float(median(ssodnet.densities_kg_m3)), 1) if ssodnet.densities_kg_m3 else None
    )
    rot_per_hr: float | None = None
    if sbdb_row and sbdb_row.rot_per_hr is not None:
        rot_per_hr = sbdb_row.rot_per_hr
    elif ssodnet.rot_periods_hr:
        rot_per_hr = round(float(median(ssodnet.rot_periods_hr)), 3)

    h_mag = (sbdb_row.h_mag if sbdb_row and sbdb_row.h_mag is not None else None) or (
        nhats_row.h_mag if nhats_row else None
    )
    diam_m = _estimate_diameter_m(nhats_row, sbdb_row, ssodnet, albedo_pv, h_mag)
    occ = (
        sbdb_row.condition_code
        if sbdb_row and sbdb_row.condition_code is not None
        else (nhats_row.occ if nhats_row else None)
    )

    # Derive planetary radar albedo sigma_hat_OC = OC / (pi/4 * D^2) and median CPR mu_c
    radar_oc_med = float(median(ssodnet.radar_oc_m2)) if ssodnet.radar_oc_m2 else None
    radar_albedo = compute_radar_albedo(radar_oc_med, diam_m)
    radar_cpr = round(float(median(ssodnet.radar_cprs)), 3) if ssodnet.radar_cprs else None

    # 3. Composition, Radar Disambiguation & PGM/Water Assay Assessment
    comp = assess_composition(
        tax_class=tax_raw,
        albedo_pv=albedo_pv,
        diameter_m=diam_m,
        density_kg_m3=density_kg_m3,
        rot_period_hr=rot_per_hr,
        radar_albedo=radar_albedo,
        radar_cpr=radar_cpr,
        has_jwst_spectrum=bool(jwst_hits),
        n_literature_refs=len(ssodnet.references),
        orbit_condition_code=occ,
    )
    if radar_albedo is not None and not (sbdb_row and sbdb_row.diameter_km):
        comp.caveats.append(
            "Radar albedo uses H-magnitude/median diameter estimate; refine with direct radar/thermal size."
        )

    # Direct 1D reflectance spectrum cross-check (catches silicate bands in X-candidates & confirms featureless M/X!)
    if spec_analysis is not None:
        b1 = spec_analysis.band_1um_depth_pct
        b07 = spec_analysis.band_07um_depth_pct
        sl = spec_analysis.slope_pct_per_um
        comp.evidence_summary = f"{comp.evidence_summary}; 1D {spec_analysis.instrument}: {spec_analysis.spectral_verdict}"
        if comp.resource_tier == ResourceTier.METALS_PGM:
            if b1 is not None and b1 >= 6.5:
                comp.caveats.append(
                    f"Direct 1D spectrum shows strong 1 μm silicate absorption (Band I = {b1:.1f}%) — argues against a pure iron core; likely silicate-rich or stony-iron."
                )
                comp.metal_value_score = max(35.0, comp.metal_value_score - 22.0)
            elif b1 is not None and b1 < 3.0 and (sl is not None and sl >= 10.0):
                comp.composition_confidence = min(100.0, round(comp.composition_confidence + 10.0, 1))
        elif comp.resource_tier == ResourceTier.WATER_VOLATILES:
            if b07 is not None and b07 >= 2.5:
                comp.composition_confidence = min(100.0, round(comp.composition_confidence + 10.0, 1))
                comp.water_value_score = min(100.0, round(comp.water_value_score + 6.0, 1))
            else:
                comp.composition_confidence = min(100.0, round(comp.composition_confidence + 4.0, 1))
        else:
            comp.composition_confidence = min(100.0, round(comp.composition_confidence + 4.0, 1))

    # 4. Launch Windows: Future (>= 2027-01-01) NASA JPL NHATS + 2027-2036 Lambert 2-body solver
    window_records: list[LaunchWindowRecord] = []
    nhats_best_dv: float | None = None
    nhats_best_launch: str | None = None
    nhats_best_arrive: str | None = None
    nhats_best_tof: float | None = None
    nhats_best_c3: float | None = None
    n_via = nhats_row.n_via_traj if nhats_row else 0
    next_obs_window: str | None = None
    radar_obs_window: str | None = None

    if nhats_row:
        if nhats_row.next_obs_start:
            next_obs_window = (
                f"{nhats_row.next_obs_start} to {nhats_row.next_obs_end or '?'} (V~{nhats_row.next_obs_mag})"
                if nhats_row.next_obs_mag
                else f"{nhats_row.next_obs_start} to {nhats_row.next_obs_end or '?'}"
            )
        if nhats_row.radar_obs_goldstone:
            radar_obs_window = (
                f"Goldstone {nhats_row.radar_obs_goldstone} (SNR {nhats_row.radar_snr_goldstone})"
                if nhats_row.radar_snr_goldstone
                else f"Goldstone {nhats_row.radar_obs_goldstone}"
            )

    if nhats_detail:
        n_via = int(nhats_detail.get("n_via_traj") or n_via)
        obs_s = nhats_detail.get("obs_start") or (nhats_row.next_obs_start if nhats_row else None)
        obs_e = nhats_detail.get("obs_end") or (nhats_row.next_obs_end if nhats_row else None)
        obs_m = nhats_detail.get("obs_mag") or (nhats_row.next_obs_mag if nhats_row else None)
        if obs_s:
            next_obs_window = f"{obs_s} to {obs_e or '?'} (V~{obs_m})" if obs_m else f"{obs_s} to {obs_e or '?'}"
        rad_g = nhats_detail.get("radar_obs_g") or (nhats_row.radar_obs_goldstone if nhats_row else None)
        rad_snr = nhats_detail.get("radar_snr_g") or (nhats_row.radar_snr_goldstone if nhats_row else None)
        if rad_g:
            radar_obs_window = f"Goldstone {rad_g} (SNR {rad_snr})" if rad_snr else f"Goldstone {rad_g}"

        w_dv = _parse_nhats_window(designation, nhats_detail.get("min_dv_traj"), "min_dv")
        w_dur = _parse_nhats_window(designation, nhats_detail.get("min_dur_traj"), "min_dur")
        future_nhats = [w for w in (w_dv, w_dur) if w is not None]
        if w_dv:
            window_records.append(w_dv)
        if w_dur and (w_dv is None or w_dur.depart_utc != w_dv.depart_utc):
            window_records.append(w_dur)

        if future_nhats:
            best_nh = min(future_nhats, key=lambda w: w.delta_v_km_s)
            nhats_best_dv = best_nh.delta_v_km_s
            nhats_best_launch = best_nh.depart_utc
            nhats_best_arrive = best_nh.arrive_utc
            nhats_best_tof = best_nh.tof_days
            traj_src = nhats_detail.get("min_dv_traj") if best_nh == w_dv else nhats_detail.get("min_dur_traj")
            c3_raw = (traj_src or {}).get("c3")
            if c3_raw is not None:
                try:
                    nhats_best_c3 = round(float(c3_raw), 2)
                except Exception:
                    pass

    lambert_windows: list[LaunchWindowEstimate] = []
    porkchop: dict[str, Any] | None = None
    has_elements = bool(
        sbdb_row
        and sbdb_row.a_au is not None
        and sbdb_row.e is not None
        and sbdb_row.inc_deg is not None
        and sbdb_row.om_deg is not None
        and sbdb_row.w_deg is not None
        and sbdb_row.ma_deg is not None
        and sbdb_row.epoch_mjd is not None
    )
    if has_elements:
        assert sbdb_row is not None
        outer_neo = sbdb_row.a_au > 1.6  # type: ignore[operator]
        if compute_porkchop:
            tof_grid = (120, 180, 240, 310, 390, 480, 580) if outer_neo else (100, 140, 180, 220, 260, 310, 360)
        else:
            tof_grid = (160, 240, 340, 460, 580) if outer_neo else (130, 190, 250, 320)
        lambert_windows, porkchop = compute_lambert_windows(
            a_au=sbdb_row.a_au,  # type: ignore[arg-type]
            e=sbdb_row.e,  # type: ignore[arg-type]
            inc_deg=sbdb_row.inc_deg,  # type: ignore[arg-type]
            om_deg=sbdb_row.om_deg,  # type: ignore[arg-type]
            w_deg=sbdb_row.w_deg,  # type: ignore[arg-type]
            ma_deg=sbdb_row.ma_deg,  # type: ignore[arg-type]
            epoch_mjd=sbdb_row.epoch_mjd,  # type: ignore[arg-type]
            start_mjd=61406.0,  # 2027-01-01
            years=9.0,  # 2027-2036
            dep_step_days=28.0 if compute_porkchop else 42.0,
            tof_days_grid=tof_grid,
            max_windows=5,
            return_porkchop=compute_porkchop,
        )
        for lw in lambert_windows:
            window_records.append(
                LaunchWindowRecord(
                    window_id=f"LAMBERT:{designation}:{lw.depart_utc}:{int(lw.tof_days)}",
                    designation=designation,
                    depart_utc=lw.depart_utc,
                    arrive_utc=lw.arrive_utc,
                    delta_v_km_s=lw.dv_total_km_s,
                    tof_days=lw.tof_days,
                    mission_type=lw.mission_type,
                    source_model=lw.source_model,
                )
            )

    best_lambert = min(lambert_windows, key=lambda w: w.dv_total_km_s) if lambert_windows else None
    best_dv_km_s: float | None = None
    best_launch_utc: str | None = None
    best_arrive_utc: str | None = None
    best_tof_days: float | None = None
    best_c3: float | None = None
    best_dv_source: str | None = None

    if nhats_best_dv is not None and (
        best_lambert is None or nhats_best_dv <= best_lambert.dv_total_km_s + 0.6
    ):
        best_dv_km_s = round(nhats_best_dv, 3)
        best_launch_utc = nhats_best_launch
        best_arrive_utc = nhats_best_arrive
        best_tof_days = nhats_best_tof
        best_c3 = nhats_best_c3 if nhats_best_c3 is not None else (best_lambert.c3_km2_s2 if best_lambert else None)
        best_dv_source = "NASA_JPL_NHATS (round-trip)"
    elif best_lambert is not None:
        best_dv_km_s = best_lambert.dv_total_km_s
        best_launch_utc = best_lambert.depart_utc
        best_arrive_utc = best_lambert.arrive_utc
        best_tof_days = best_lambert.tof_days
        best_c3 = best_lambert.c3_km2_s2
        best_dv_source = "LAMBERT_2BODY (1-way rendezvous)"
    elif nhats_row and nhats_row.min_dv_km_s is not None:
        best_dv_km_s = round(nhats_row.min_dv_km_s, 3)
        best_tof_days = float(nhats_row.min_dv_dur_days) if nhats_row.min_dv_dur_days else None
        best_dv_source = "NASA_JPL_NHATS (catalog)"
    elif sh_dv_km_s is not None:
        best_dv_km_s = sh_dv_km_s
        best_dv_source = "SHOEMAKER_HELIN (analytical)"

    # 5. Mission Engineering: Launch Vehicle Payloads + Round-Trip Return + 2027-2032 Recon Windows
    mission_plan: ReconObservabilityPlan | None = None
    if has_elements:
        assert sbdb_row is not None
        mission_plan = compute_recon_observability(
            a_au=sbdb_row.a_au,  # type: ignore[arg-type]
            e=sbdb_row.e,  # type: ignore[arg-type]
            inc_deg=sbdb_row.inc_deg,  # type: ignore[arg-type]
            om_deg=sbdb_row.om_deg,  # type: ignore[arg-type]
            w_deg=sbdb_row.w_deg,  # type: ignore[arg-type]
            ma_deg=sbdb_row.ma_deg,  # type: ignore[arg-type]
            epoch_mjd=sbdb_row.epoch_mjd,  # type: ignore[arg-type]
            h_mag=h_mag,
            diameter_m=diam_m,
        )
        if not next_obs_window and mission_plan.irtf_spex_window:
            next_obs_window = mission_plan.irtf_spex_window
        if not radar_obs_window and mission_plan.best_close_approach_utc:
            radar_obs_window = (
                f"CA {mission_plan.best_close_approach_utc} "
                f"(Δ={mission_plan.min_earth_dist_au:.3f} AU, est. SNR {mission_plan.goldstone_snr_est})"
            )
        if best_lambert is not None:
            rt = compute_roundtrip_estimate(
                a_au=sbdb_row.a_au,  # type: ignore[arg-type]
                e=sbdb_row.e,  # type: ignore[arg-type]
                inc_deg=sbdb_row.inc_deg,  # type: ignore[arg-type]
                om_deg=sbdb_row.om_deg,  # type: ignore[arg-type]
                w_deg=sbdb_row.w_deg,  # type: ignore[arg-type]
                ma_deg=sbdb_row.ma_deg,  # type: ignore[arg-type]
                epoch_mjd=sbdb_row.epoch_mjd,  # type: ignore[arg-type]
                outbound_depart_utc=best_lambert.depart_utc,
                outbound_arrive_utc=best_lambert.arrive_utc,
                dv_outbound_km_s=best_lambert.dv_total_km_s,
            )
            if rt is not None:
                mission_plan.roundtrip = asdict(rt)
    else:
        mission_plan = ReconObservabilityPlan()

    dv_arr_for_veh = best_lambert.dv_arr_rend_km_s if best_lambert else None
    payloads = compute_vehicle_payloads(
        c3_km2_s2=best_c3,
        dv_arr_km_s=dv_arr_for_veh,
        dv_total_km_s=best_dv_km_s,
    )
    mission_plan.vehicle_payloads = [asdict(v) for v in payloads]

    syn_yr = synodic_period_years(sbdb_row.a_au) if (sbdb_row and sbdb_row.a_au) else None

    scores = _compute_profile_scores(
        best_dv_km_s=best_dv_km_s,
        resource_value_score=comp.resource_value_score,
        metal_value_score=comp.metal_value_score,
        water_value_score=comp.water_value_score,
        composition_confidence=comp.composition_confidence,
        radar_metal_confirmed=comp.radar_metal_confirmed,
        spin_feasibility=comp.spin_feasibility,
        diameter_m=diam_m,
        orbit_condition_code=occ,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    prospect = MiningProspectRecord(
        designation=designation,
        fullname=fullname,
        resource_tier=comp.resource_tier.value,
        tax_class=comp.tax_class,
        albedo_pv=albedo_pv,
        diameter_m=diam_m,
        rot_period_hr=rot_per_hr,
        density_kg_m3=density_kg_m3,
        radar_albedo=radar_albedo,
        radar_cpr=radar_cpr,
        radar_metal_confirmed=comp.radar_metal_confirmed,
        orbit_condition_code=occ,
        h_mag=h_mag,
        a_au=sbdb_row.a_au if sbdb_row else None,
        e=sbdb_row.e if sbdb_row else None,
        inc_deg=sbdb_row.inc_deg if sbdb_row else None,
        earth_moid_au=sbdb_row.moid_au if sbdb_row else None,
        composition_confidence=comp.composition_confidence,
        resource_value_score=comp.resource_value_score,
        accessibility_score=scores["accessibility_score"],
        feasibility_score=scores["feasibility_score"],
        mining_score=scores["mining_score"],
        metals_score=scores["metals_score"],
        water_score=scores["water_score"],
        best_dv_km_s=best_dv_km_s,
        sh_dv_km_s=sh_dv_km_s,
        best_launch_utc=best_launch_utc,
        best_arrive_utc=best_arrive_utc,
        best_tof_days=best_tof_days,
        best_c3_km2_s2=best_c3,
        best_dv_source=best_dv_source,
        n_viable_trajectories=n_via,
        synodic_period_yr=syn_yr,
        water_mass_frac_pct=comp.water_mass_frac_pct,
        metal_mass_frac_pct=comp.metal_mass_frac_pct,
        pgm_ppm_nom=comp.pgm_ppm_nom,
        pgm_ppm_low=comp.pgm_ppm_low,
        pgm_ppm_high=comp.pgm_ppm_high,
        total_mass_tonnes=comp.total_mass_tonnes,
        est_water_tonnes=comp.est_water_tonnes,
        est_metal_tonnes=comp.est_metal_tonnes,
        est_nickel_tonnes=comp.est_nickel_tonnes,
        est_cobalt_tonnes=comp.est_cobalt_tonnes,
        est_pgm_tonnes=comp.est_pgm_tonnes,
        spin_feasibility=comp.spin_feasibility,
        has_jwst_spectrum=bool(jwst_hits),
        next_obs_window=next_obs_window,
        radar_obs_window=radar_obs_window,
        evidence_summary=comp.evidence_summary,
        references_json=json.dumps(ssodnet.references),
        caveats_json=json.dumps(comp.caveats),
        porkchop_json=json.dumps(porkchop) if porkchop else None,
        spectral_analysis_json=json.dumps(asdict(spec_analysis)) if spec_analysis else None,
        mission_plan_json=json.dumps(asdict(mission_plan)) if mission_plan else None,
        updated_utc=now_iso,
    )

    taxonomy = TaxonomyRecord(
        designation=designation,
        tax_class=comp.tax_class,
        albedo_pv=albedo_pv,
        radar_albedo=radar_albedo,
        rotation_period_hr=rot_per_hr,
        composition_confidence=comp.composition_confidence,
        resource_tier=comp.resource_tier.value,
        updated_utc=now_iso,
    )

    spectra: list[SpectrumRecord] = []
    if spec_analysis is not None:
        spectra.append(
            SpectrumRecord(
                spectrum_id=f"SMASS:{designation}",
                designation=designation,
                instrument=spec_analysis.instrument,
                wavelength_um_json=json.dumps(spec_analysis.wavelength_um),
                reflectance_json=json.dumps(spec_analysis.reflectance),
                band_3um_depth=spec_analysis.band_3um_depth_pct,
                source_ref=spec_analysis.source_url,
                ingested_utc=now_iso,
            )
        )
    for hit in jwst_hits[:3]:
        obs_id = str(hit.get("obs_id") or hit.get("target_name") or "jwst_spec")
        inst = str(hit.get("instrument_name") or "JWST/NIRSpec")
        filt = str(hit.get("filters") or "")
        spectra.append(
            SpectrumRecord(
                spectrum_id=f"JWST_CAOM:{designation}:{obs_id}",
                designation=designation,
                instrument=f"JWST {inst} ({filt})".strip(" ()"),
                source_ref=f"MAST Prog {hit.get('proposal_id')} ({hit.get('target_name')})",
                ingested_utc=now_iso,
            )
        )

    return prospect, taxonomy, spectra, window_records


def run_mining_scan(
    settings: Settings,
    store: CatalogStore,
    *,
    max_dv_km_s: float = 10.0,
    max_dur_days: int = 450,
    max_occ: int = 6,
    max_enrich: int = 115,
    porkchop_top_n: int = 14,
    check_jwst: bool = True,
) -> dict[str, Any]:
    """Screen ALL ~1,394 SBDB characterized NEOs + NHATS dv<=10, then deeply enrich top multi-commodity prospects."""
    nhats_client = NHATSClient(settings)
    sbdb_client = SBDBPhysicalClient(settings)
    ssodnet_client = SsODNetClient(settings)
    smass_client = SMASSCatalogClient(settings)
    smass_client.load_index()

    errors: list[str] = []
    nhats_targets: list[NHATSTarget] = []
    sbdb_map: dict[str, SBDBPhysicalRecord] = {}

    try:
        nhats_targets = nhats_client.fetch_accessible_targets(
            max_dv_km_s=max_dv_km_s,
            max_dur_days=max_dur_days,
            max_occ=max_occ,
        )
    except Exception as exc:
        errors.append(f"NHATS bulk query failed: {exc}")

    try:
        sbdb_map = sbdb_client.fetch_characterized_neos(limit=5000)
    except Exception as exc:
        errors.append(f"SBDB characterized NEO query failed: {exc}")

    # Deduplicate SBDB characterized catalog by canonical primary designation (pdes)
    unique_sbdb: dict[str, SBDBPhysicalRecord] = {r.pdes: r for r in sbdb_map.values()}
    nhats_by_des: dict[str, NHATSTarget] = {t.designation: t for t in nhats_targets}

    def _find_sbdb(t: NHATSTarget) -> SBDBPhysicalRecord | None:
        if t.designation in sbdb_map:
            return sbdb_map[t.designation]
        prov = _extract_provisional(t.fullname)
        if prov and prov in sbdb_map:
            return sbdb_map[prov]
        return None

    # 1. Fast analytical Shoemaker-Helin delta-v pre-screen across ALL ~1,394 SBDB characterized NEOs
    sh_dv_by_pdes: dict[str, float | None] = {}
    xm_all: list[tuple[float, str, SBDBPhysicalRecord]] = []
    carb_all: list[tuple[float, str, SBDBPhysicalRecord]] = []
    mod_alb_all: list[tuple[float, str, SBDBPhysicalRecord]] = []
    accessible_sbdb_count = 0

    for pdes, rec in unique_sbdb.items():
        sh = (
            shoemaker_helin_dv(rec.a_au, rec.e, rec.inc_deg)
            if (rec.a_au is not None and rec.e is not None and rec.inc_deg is not None)
            else None
        )
        sh_dv_by_pdes[pdes] = sh
        dv_sort = sh if sh is not None else 99.0
        if sh is not None and sh <= 8.5:
            accessible_sbdb_count += 1
        if _is_xm_tagged(rec):
            xm_all.append((dv_sort, pdes, rec))
        elif _is_carbonaceous_tagged(rec):
            carb_all.append((dv_sort, pdes, rec))
        elif rec.albedo is not None and 0.085 <= rec.albedo <= 0.30 and not rec.spec_b and not rec.spec_t:
            mod_alb_all.append((dv_sort, pdes, rec))

    xm_all.sort(key=lambda x: x[0])
    carb_all.sort(key=lambda x: x[0])
    mod_alb_all.sort(key=lambda x: x[0])

    # Match NHATS accessible targets against SBDB
    char_nhats: list[tuple[str, NHATSTarget, SBDBPhysicalRecord]] = []
    unchar_nhats: list[tuple[str, NHATSTarget]] = []
    for nt in nhats_targets:
        sb = _find_sbdb(nt)
        if sb is not None:
            char_nhats.append((sb.pdes, nt, sb))
        else:
            unchar_nhats.append((nt.designation, nt))
    char_nhats.sort(key=lambda item: item[1].min_dv_km_s or 99.0)

    # 2. Build comprehensive multi-commodity shortlist for live radar + SsODNet + 2027-2036 Lambert enrichment
    selected: dict[str, tuple[NHATSTarget | None, SBDBPhysicalRecord | None]] = {}

    # A. All curated benchmarks (radar-metallic, hydrated sample-return, JWST, recon)
    for des in BENCHMARK_DESIGNATIONS:
        sb = sbdb_map.get(des)
        nt = nhats_by_des.get(des)
        if sb is not None or nt is not None:
            key = sb.pdes if sb else des
            selected[key] = (nt, sb)

    # B. 100% of ALL X/M/E/P tagged NEOs across the entire 1,394-NEO SBDB catalog!
    for _, pdes, rec in xm_all:
        if len(selected) >= max_enrich - 12:
            break
        if pdes not in selected:
            selected[pdes] = (nhats_by_des.get(pdes), rec)

    # C. All characterized NEOs appearing in the NHATS dv <= 10 km/s pool
    for pdes, nt, rec in char_nhats:
        if len(selected) >= max_enrich - 10:
            break
        if pdes not in selected:
            selected[pdes] = (nt, rec)

    # D. Top low-delta-v carbonaceous/hydrated NEOs from the 1,394 catalog
    for _, pdes, rec in carb_all[:25]:
        if len(selected) >= max_enrich - 8:
            break
        if pdes not in selected:
            selected[pdes] = (nhats_by_des.get(pdes), rec)

    # E. Top low-delta-v moderate-albedo un-typed NEOs (hidden M-type candidates!)
    for _, pdes, rec in mod_alb_all[:15]:
        if len(selected) >= max_enrich - 6:
            break
        if pdes not in selected:
            selected[pdes] = (nhats_by_des.get(pdes), rec)

    # F. Top 6 ultra-low delta-v uncharacterized NHATS targets (honest NEEDS_RECON contrast)
    added_recon = 0
    for des, nt in unchar_nhats:
        if added_recon >= 6 or len(selected) >= max_enrich:
            break
        if des not in selected:
            selected[des] = (nt, None)
            added_recon += 1

    # 3. Single fast batch query to STScI MAST CAOM for public JWST spectra
    jwst_map: dict[str, list[dict[str, Any]]] = {}
    if check_jwst and selected:
        token_map: dict[str, list[str]] = {}
        for des, (nt, sb) in selected.items():
            fname = (sb.full_name if sb else None) or (nt.fullname if nt else None) or des
            toks = _jwst_candidate_tokens(des, fname)
            if toks:
                token_map[des] = toks
        jwst_map = fetch_jwst_spectra_batch(token_map)

    # 4. Select top targets across Metals + Water + Balanced for full 2D porkchop heatmaps
    porkchop_priority = (
        "433953",  # 1997 XR2 (M-type, 6.03 km/s!)
        "6178",  # 1986 DA (Radar-confirmed metallic!)
        "363067",  # 2000 CO101 (Xk M-candidate, 6.70 km/s)
        "152563",  # 1992 BF (Xc M-candidate, 7.01 km/s)
        "85990",  # 1999 JV6 (Xk M-candidate, 7.15 km/s)
        "48603",  # 1995 BC2 (X M-candidate, 7.81 km/s)
        "101955",  # Bennu (Water #1)
        "162173",  # Ryugu (Water #2)
        "341843",  # 2008 EV5 (Water #3)
        "10302",  # 1989 ML
        "4660",  # Nereus
        "99942",  # Apophis
        "65803",  # Didymos (JWST)
        "469219",  # Kamo'oalewa
    )
    porkchop_targets: set[str] = set()
    for des in porkchop_priority:
        if des in selected and len(porkchop_targets) < porkchop_top_n:
            porkchop_targets.add(des)
    for des, (_, sb) in selected.items():
        if len(porkchop_targets) >= porkchop_top_n:
            break
        if sb is not None:
            porkchop_targets.add(des)

    prospects: list[MiningProspectRecord] = []
    taxonomies: list[TaxonomyRecord] = []
    all_spectra: list[SpectrumRecord] = []
    all_windows: list[LaunchWindowRecord] = []

    bench_set = set(BENCHMARK_DESIGNATIONS)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {
            pool.submit(
                _enrich_single_target,
                des,
                nt,
                sb,
                sh_dv_by_pdes.get(des),
                nhats_client,
                ssodnet_client,
                smass_client,
                jwst_map.get(des, []),
                fetch_nhats_detail=(nt is not None or des in bench_set),
                compute_porkchop=(des in porkchop_targets),
                fetch_1d_spectrum=True,
            ): des
            for des, (nt, sb) in selected.items()
        }
        for fut in as_completed(futs):
            des = futs[fut]
            try:
                p, t, s_list, w_list = fut.result()
                prospects.append(p)
                taxonomies.append(t)
                all_spectra.extend(s_list)
                all_windows.extend(w_list)
            except Exception as exc:
                errors.append(f"Enrichment failed for {des}: {exc}")

    prospects.sort(key=lambda r: (-r.mining_score, -r.composition_confidence, r.best_dv_km_s or 99.0))

    store.conn.execute("DELETE FROM launch_windows")
    store.conn.execute("DELETE FROM mining_prospects")
    store.conn.execute("DELETE FROM object_taxonomy")
    store.conn.execute("DELETE FROM object_spectra")

    store.upsert_taxonomy(taxonomies)
    store.upsert_spectra(all_spectra)
    store.upsert_launch_windows(all_windows)
    store.upsert_mining_prospects(prospects)

    by_tier: dict[str, int] = {}
    radar_measured = 0
    radar_confirmed_metal = 0
    smass_1d_count = 0
    for p in prospects:
        by_tier[p.resource_tier] = by_tier.get(p.resource_tier, 0) + 1
        if p.radar_albedo is not None or p.radar_cpr is not None:
            radar_measured += 1
        if p.radar_metal_confirmed:
            radar_confirmed_metal += 1
        if p.spectral_analysis_json:
            smass_1d_count += 1

    return {
        "nhats_accessible_pool": len(nhats_targets),
        "sbdb_characterized_pool": len(unique_sbdb),
        "sbdb_xm_total_screened": len(xm_all),
        "sbdb_accessible_sh_lt_8_5": accessible_sbdb_count,
        "nhats_sbdb_overlap": len(char_nhats),
        "enriched_prospects": len(prospects),
        "radar_measured_count": radar_measured,
        "radar_confirmed_metal_count": radar_confirmed_metal,
        "smass_1d_spectra_count": smass_1d_count,
        "launch_windows_stored": len(all_windows),
        "jwst_spectra_linked": sum(1 for s in all_spectra if s.spectrum_id.startswith("JWST")),
        "by_tier": by_tier,
        "errors": errors,
    }
