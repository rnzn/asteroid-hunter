"""High-level orchestration pipelines for Track 1 (Surveys) and Track 2 (Space Telescope Images)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from asteroid_hunter.config import Settings
from asteroid_hunter.imaging.detectors import (
    DetectedTracklet,
    DifferenceTrackletDetector,
    ShiftAndStackDetector,
)
from asteroid_hunter.imaging.frames import load_space_frame
from asteroid_hunter.imaging.preprocess import preprocess_sequence
from asteroid_hunter.ingest.fink import FinkClient
from asteroid_hunter.ingest.jpl import JPLClient
from asteroid_hunter.ingest.mpc import MPCClient
from asteroid_hunter.physics.scoring import (
    classify_angular_rate,
    compute_city_killer_score,
    estimate_impact_energy_mt,
)
from asteroid_hunter.physics.sizing import diameter_from_h_mag, neatm_diameter_from_flux_jy
from asteroid_hunter.physics.xmatch import KnownObjectMatcher
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import (
    CandidateRecord,
    ObservationRecord,
    SourceSystem,
    TrackletRecord,
    TriageStatus,
)


def run_survey_scan(
    settings: Settings,
    store: CatalogStore,
    *,
    include_fink: bool = True,
    include_scout: bool = True,
    include_neocp: bool = True,
    include_sentry: bool = True,
    include_sbdb: bool = True,
    limit: int = 30,
) -> dict[str, Any]:
    """Execute Track 1 ingestion across Rubin/ZTF Fink, MPC NEOCP, and NASA JPL APIs."""
    summary: dict[str, Any] = {"sources": {}, "errors": []}
    jpl = JPLClient(settings)
    mpc = MPCClient(settings)
    fink = FinkClient(settings)

    if include_scout:
        try:
            scout_cands = jpl.fetch_scout_candidates()
            n = store.upsert_candidates(scout_cands)
            summary["sources"]["JPL_SCOUT"] = n
        except Exception as exc:
            summary["errors"].append(f"JPL_SCOUT: {exc}")

    if include_neocp:
        try:
            neocp_cands = mpc.fetch_neocp_candidates()
            n = store.upsert_candidates(neocp_cands)
            summary["sources"]["MPC_NEOCP"] = n
        except Exception as exc:
            summary["errors"].append(f"MPC_NEOCP: {exc}")

    if include_sentry:
        try:
            sentry_cands = jpl.fetch_sentry_city_killers(limit=limit)
            n = store.upsert_candidates(sentry_cands)
            summary["sources"]["JPL_SENTRY"] = n
        except Exception as exc:
            summary["errors"].append(f"JPL_SENTRY: {exc}")

    if include_sbdb:
        try:
            sbdb_cands = jpl.fetch_recent_city_killer_neos(limit=limit)
            n = store.upsert_candidates(sbdb_cands)
            summary["sources"]["JPL_SBDB"] = n
        except Exception as exc:
            summary["errors"].append(f"JPL_SBDB: {exc}")

    if include_fink:
        try:
            fink_cands, fink_obs, fink_meta = fink.harvest_moving_candidates(limit=limit)
            store.upsert_observations(fink_obs)
            n = store.upsert_candidates(fink_cands)
            summary["sources"]["FINK_LSST_ZTF"] = n
            summary["fink_meta"] = fink_meta
        except Exception as exc:
            summary["errors"].append(f"FINK: {exc}")

    return summary


def run_image_detection(
    image_paths: list[Path],
    settings: Settings,
    store: CatalogStore,
    *,
    method: str = "both",  # "diff", "shift_stack", or "both"
    xmatch: bool = True,
    assumed_r_helio_au: float = 1.25,
    assumed_delta_au: float = 0.35,
    vx_range_px_hr: tuple[float, float] = (-40.0, 40.0),
    vy_range_px_hr: tuple[float, float] = (-40.0, 40.0),
    id_prefix: str = "img",
) -> list[CandidateRecord]:
    """Execute Track 2 moving-object detection on a sequence of JWST FITS or Roman WFI ASDF frames."""
    settings.ensure_dirs()
    frames = [load_space_frame(p) for p in image_paths]
    seq = preprocess_sequence(frames)
    ref = seq.ref_frame

    mission_upper = ref.mission.upper()
    if mission_upper == "SYNTHETIC_JWST":
        src_system = SourceSystem.SYNTHETIC_JWST.value
    elif mission_upper == "SYNTHETIC_ROMAN":
        src_system = SourceSystem.SYNTHETIC_ROMAN.value
    elif "ROMAN" in mission_upper:
        src_system = SourceSystem.ROMAN_WFI.value
    elif "MIRI" in ref.instrument.upper():
        src_system = SourceSystem.JWST_MIRI.value
    else:
        src_system = SourceSystem.JWST_NIRCAM.value

    detected: list[DetectedTracklet] = []
    if method in ("diff", "both"):
        diff_det = DifferenceTrackletDetector()
        detected.extend(
            diff_det.detect(seq, cutouts_dir=settings.cutouts_dir, id_prefix=f"{id_prefix}_diff")
        )

    if method in ("shift_stack", "both") and len(seq.frames) >= 4:
        arc_hr = max(float(seq.dt_hours[-1]), 1e-4)
        step = max(1.0, 1.2 / arc_hr)
        vx_grid = np.arange(vx_range_px_hr[0], vx_range_px_hr[1] + 0.5 * step, step)
        vy_grid = np.arange(vy_range_px_hr[0], vy_range_px_hr[1] + 0.5 * step, step)
        ss_det = ShiftAndStackDetector(backend=settings.compute_backend)
        ss_hits = ss_det.detect(
            seq,
            vx_grid_px_hr=vx_grid,
            vy_grid_px_hr=vy_grid,
            cutouts_dir=settings.cutouts_dir,
            id_prefix=f"{id_prefix}_ss",
        )
        # Avoid duplicating a tracklet already caught by DifferenceTrackletDetector
        for hit in ss_hits:
            dup = any(
                math.hypot(hit.x0_px - d.x0_px, hit.y0_px - d.y0_px) < 6.0
                and math.hypot(hit.vx_px_hr - d.vx_px_hr, hit.vy_px_hr - d.vy_px_hr) < 6.0
                for d in detected
            )
            if not dup:
                detected.append(hit)

    matcher = KnownObjectMatcher(
        timeout_s=settings.http_timeout_s, user_agent=settings.user_agent
    )
    now = datetime.now(timezone.utc).isoformat()
    out_candidates: list[CandidateRecord] = []
    out_tracklets: list[TrackletRecord] = []
    out_obs: list[ObservationRecord] = []

    for trk in detected:
        known = None
        if xmatch and not mission_upper.startswith("SYNTHETIC"):
            known = matcher.match_position(
                trk.ra0_deg,
                trk.dec0_deg,
                ref.epoch_mjd,
                mission="JWST" if "JWST" in mission_upper else ("ROMAN" if "ROMAN" in mission_upper else "GROUND"),
                observatory_code=ref.observatory_code,
            )

        is_known = known is not None
        r_h = known.r_helio_au if (known and known.r_helio_au) else assumed_r_helio_au
        delta = known.delta_au if (known and known.delta_au) else assumed_delta_au

        # Size estimation: NEATM for JWST MIRI thermal IR (>= 4.5 um), else H-mag estimate
        if ref.wavelength_um >= 4.5 and trk.flux_jy is not None and trk.flux_jy > 0:
            size_est = neatm_diameter_from_flux_jy(
                flux_jy=trk.flux_jy,
                wavelength_um=ref.wavelength_um,
                r_helio_au=r_h,
                delta_obs_au=delta,
            )
            h_est = None
        else:
            # Estimate apparent AB mag from Jy if available, else default H proxy ~22.0 (~130m)
            if trk.flux_jy is not None and trk.flux_jy > 0:
                app_mag = -2.5 * math.log10(trk.flux_jy / 3631.0)
                h_est = round(app_mag - 5.0 * math.log10(max(0.05, r_h * delta)) - 0.8, 2)
            else:
                h_est = 22.0
            size_est = diameter_from_h_mag(
                h_est,
                p_v_dark=settings.albedo_dark,
                p_v_nom=settings.albedo_nominal,
                p_v_bright=settings.albedo_bright,
            )

        orbit_cls = classify_angular_rate(
            trk.total_rate_arcsec_hr,
            diam_nom_m=size_est.nom_m,
        )
        energy_mt = estimate_impact_energy_mt(size_est.nom_m)
        ck_score = compute_city_killer_score(
            diam_nom_m=size_est.nom_m,
            orbit_class=orbit_cls,
            is_known=is_known,
            arc_hours=trk.arc_hours,
            snr_stacked=trk.snr_stacked,
            half_stack_consistent=trk.half_stack_consistent,
            min_band_m=settings.city_killer_min_m,
            max_band_m=settings.city_killer_max_m,
        )

        trk_rec = TrackletRecord(
            tracklet_id=trk.tracklet_id,
            source_system=src_system,
            n_obs=trk.n_obs,
            arc_hours=trk.arc_hours,
            ra_deg=trk.ra0_deg,
            dec_deg=trk.dec0_deg,
            ra_rate_arcsec_hr=trk.dra_arcsec_hr,
            dec_rate_arcsec_hr=trk.ddec_arcsec_hr,
            total_rate_arcsec_hr=trk.total_rate_arcsec_hr,
            snr_stacked=trk.snr_stacked,
            half_stack_consistent=trk.half_stack_consistent,
            detection_method=trk.method,
            known_designation=known.designation if known else None,
            known_sep_arcsec=known.sep_arcsec if known else None,
            cutout_paths_json=json.dumps(trk.cutout_paths),
        )
        out_tracklets.append(trk_rec)

        for idx_e, ep in enumerate(trk.epoch_positions):
            iso_t = Time(ep["epoch_mjd"], format="mjd", scale="utc").isot + "Z"
            out_obs.append(
                ObservationRecord(
                    obs_id=f"{trk.tracklet_id}:ep{idx_e:02d}",
                    tracklet_id=trk.tracklet_id,
                    source_system=src_system,
                    obs_utc=iso_t,
                    ra_deg=ep["ra_deg"],
                    dec_deg=ep["dec_deg"],
                    ra_err_arcsec=round(ref.pixel_scale_arcsec * 0.5, 3),
                    dec_err_arcsec=round(ref.pixel_scale_arcsec * 0.5, 3),
                    band=ref.filter_name,
                    flux_jy=ep["flux_jy"],
                    observatory_code=ref.observatory_code,
                    frame_ref=ep["frame_ref"],
                    cutout_path=trk.cutout_paths[0] if trk.cutout_paths else None,
                )
            )

        desig = known.designation if known else f"AH-{trk.tracklet_id.upper()}"
        cand_id = f"{src_system.lower()}:{trk.tracklet_id}"
        out_candidates.append(
            CandidateRecord(
                candidate_id=cand_id,
                designation=desig,
                tracklet_id=trk.tracklet_id,
                is_known=is_known,
                source_system=src_system,
                orbit_class_est=orbit_cls.value,
                h_mag=h_est,
                diam_min_m=size_est.min_m,
                diam_nom_m=size_est.nom_m,
                diam_max_m=size_est.max_m,
                size_method=size_est.method,
                impact_energy_mt=energy_mt,
                city_killer_score=ck_score,
                ra_deg=trk.ra0_deg,
                dec_deg=trk.dec0_deg,
                obs_utc=Time(ref.epoch_mjd, format="mjd", scale="utc").isot + "Z",
                n_obs=trk.n_obs,
                arc_hours=trk.arc_hours,
                triage_status=TriageStatus.KNOWN.value if is_known else TriageStatus.NEW.value,
                metadata_json=json.dumps(
                    {
                        "mission": ref.mission,
                        "instrument": ref.instrument,
                        "filter": ref.filter_name,
                        "wavelength_um": ref.wavelength_um,
                        "detection_method": trk.method,
                        "snr_stacked": trk.snr_stacked,
                        "half_stack_consistent": trk.half_stack_consistent,
                        "total_rate_arcsec_hr": trk.total_rate_arcsec_hr,
                        "flux_jy": trk.flux_jy,
                        "size_assumptions": size_est.assumptions,
                        "cutout_paths": trk.cutout_paths,
                    }
                ),
                updated_utc=now,
            )
        )

    store.upsert_tracklets(out_tracklets)
    store.upsert_observations(out_obs)
    store.upsert_candidates(out_candidates)
    return out_candidates
