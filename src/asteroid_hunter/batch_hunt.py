"""Aim 1 Turnkey Multi-Visit GPU/CPU Batch Hunter across public ecliptic JWST & Roman MAST fields."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from asteroid_hunter.config import Settings, detect_compute_capabilities
from asteroid_hunter.dashboard.report import generate_vetting_report
from asteroid_hunter.export.ades import export_ades_psv
from asteroid_hunter.ingest.mast import MASTClient, MASTObservationSummary
from asteroid_hunter.pipeline import run_image_detection
from asteroid_hunter.storage.catalog import CatalogStore


def _visit_key(obs_id: str) -> str:
    """Group MAST obs_ids belonging to the same dithered JWST/Roman visit/observation."""
    # JWST obs_ids look like jw07041001001_02101_00001_mirimage -> program+visit prefix jw07041001001_02101
    m = re.match(r"^(jw\d{11}_\d{5})", obs_id.lower())
    if m:
        return m.group(1)
    parts = obs_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else obs_id


def run_batch_hunt(
    settings: Settings,
    store: CatalogStore,
    *,
    mission: str = "JWST",
    max_ecliptic_lat_deg: float = 12.0,
    max_visits: int = 8,
    min_exposures_per_visit: int = 4,
    max_frames_per_visit: int = 8,
    method: str = "both",
    xmatch: bool = True,
    output_html: Path | None = None,
) -> dict[str, Any]:
    """Discover, download, GPU/CPU shift-and-stack, and vet moving objects across multiple MAST visits."""
    hw = detect_compute_capabilities()
    mast = MASTClient(settings)
    obs_list = mast.search_ecliptic_observations(
        mission=mission,
        max_ecliptic_lat_deg=max_ecliptic_lat_deg,
        limit=max(60, max_visits * 15),
    )

    by_visit: dict[str, list[MASTObservationSummary]] = defaultdict(list)
    for obs in obs_list:
        by_visit[_visit_key(obs.obs_id)].append(obs)

    # Prefer visits with >= min_exposures_per_visit exposures and lowest |ecliptic latitude|
    eligible = [
        (vkey, rows)
        for vkey, rows in by_visit.items()
        if len(rows) >= min_exposures_per_visit
    ]
    eligible.sort(key=lambda item: (abs(item[1][0].ecliptic_lat_deg), -len(item[1])))
    chosen_visits = eligible[:max_visits]

    visit_summaries: list[dict[str, Any]] = []
    total_candidates = 0
    uncataloged_candidates = 0
    ades_files: list[str] = []
    errors: list[str] = []

    ades_dir = settings.exports_dir / "ades"
    ades_dir.mkdir(parents=True, exist_ok=True)

    for vkey, rows in chosen_visits:
        obs_ids = [r.obs_id for r in rows[:max_frames_per_visit]]
        try:
            files = mast.download_targeted_products(
                obs_ids, mission=mission, max_files=max_frames_per_visit
            )
        except Exception as exc:
            errors.append(f"Download failed for visit {vkey}: {exc}")
            continue

        if len(files) < 3:
            visit_summaries.append(
                {
                    "visit": vkey,
                    "frames_downloaded": len(files),
                    "candidates": 0,
                    "uncataloged": 0,
                    "status": "SKIPPED_FEW_FRAMES",
                }
            )
            continue

        try:
            cands = run_image_detection(
                files,
                settings,
                store,
                method=method,
                xmatch=xmatch,
                id_prefix=f"{mission.lower()}_{vkey}",
            )
        except Exception as exc:
            errors.append(f"Detection failed for visit {vkey}: {exc}")
            continue

        n_uncat = 0
        for c in cands:
            if not c.is_known:
                n_uncat += 1
                obs_recs = store.get_observations_for_tracklet(c.tracklet_id) if c.tracklet_id else []
                psv = export_ades_psv(c, obs_recs)
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", c.candidate_id)
                out_psv = ades_dir / f"{safe_name}.psv"
                out_psv.write_text(psv, encoding="utf-8")
                ades_files.append(str(out_psv))

        total_candidates += len(cands)
        uncataloged_candidates += n_uncat
        visit_summaries.append(
            {
                "visit": vkey,
                "target": rows[0].target_name,
                "ecliptic_lat_deg": round(rows[0].ecliptic_lat_deg, 2),
                "frames_downloaded": len(files),
                "candidates": len(cands),
                "uncataloged": n_uncat,
                "status": "OK",
            }
        )

    if output_html is not None:
        generate_vetting_report(store, output_path=output_html, live_server_mode=False)

    return {
        "mission": mission.upper(),
        "device": hw["device_name"],
        "visits_found": len(eligible),
        "visits_scanned": len(visit_summaries),
        "total_candidates": total_candidates,
        "uncataloged_candidates": uncataloged_candidates,
        "ades_exported": ades_files,
        "visits": visit_summaries,
        "errors": errors,
    }
