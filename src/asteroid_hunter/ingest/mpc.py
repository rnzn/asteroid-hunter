"""Minor Planet Center (MPC) client: NEOCP live feed and Rubin X05 observation lookup."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

import httpx

from asteroid_hunter.config import Settings
from asteroid_hunter.physics.scoring import (
    classify_angular_rate,
    compute_city_killer_score,
    estimate_impact_energy_mt,
)
from asteroid_hunter.physics.sizing import diameter_from_h_mag
from asteroid_hunter.storage.schema import CandidateRecord, SourceSystem, TriageStatus

MPC_NEOCP_JSON_URL = "https://minorplanetcenter.net/Extended_Files/neocp.json"
MPC_GET_OBS_URL = "https://data.minorplanetcenter.net/api/get-obs"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


class MPCClient:
    """Queries the IAU Minor Planet Center NEO Confirmation Page and observation archive."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_neocp_candidates(self) -> list[CandidateRecord]:
        """Fetch active unconfirmed NEO Confirmation Page candidates."""
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(MPC_NEOCP_JSON_URL)
            resp.raise_for_status()
            rows = resp.json()

        if not isinstance(rows, list):
            return []

        now = datetime.now(timezone.utc).isoformat()
        candidates: list[CandidateRecord] = []

        for row in rows:
            desig = str(row.get("Temp_Desig") or "").strip()
            if not desig:
                continue
            h_mag = _safe_float(row.get("H"))
            score = _safe_float(row.get("Score"))
            ra_hr = _safe_float(row.get("R.A."))
            ra_deg = round(ra_hr * 15.0, 5) if ra_hr is not None else None
            dec_deg = _safe_float(row.get("Decl."))
            n_obs = int(row.get("NObs") or 0)
            arc_days = _safe_float(row.get("Arc")) or 0.0
            arc_hours = round(arc_days * 24.0, 2)

            diam = (
                diameter_from_h_mag(
                    h_mag,
                    p_v_dark=self.settings.albedo_dark,
                    p_v_nom=self.settings.albedo_nominal,
                    p_v_bright=self.settings.albedo_bright,
                )
                if h_mag is not None
                else None
            )
            orbit_cls = classify_angular_rate(
                None, neo_score=score, diam_nom_m=diam.nom_m if diam else None
            )
            energy_mt = estimate_impact_energy_mt(diam.nom_m if diam else None)
            ck_score = compute_city_killer_score(
                diam_nom_m=diam.nom_m if diam else None,
                orbit_class=orbit_cls,
                neo_score=score,
                is_known=False,
                arc_hours=arc_hours,
                min_band_m=self.settings.city_killer_min_m,
                max_band_m=self.settings.city_killer_max_m,
            )

            candidates.append(
                CandidateRecord(
                    candidate_id=f"mpc_neocp:{desig}",
                    designation=desig,
                    is_known=False,
                    source_system=SourceSystem.MPC_NEOCP.value,
                    orbit_class_est=orbit_cls.value,
                    h_mag=h_mag,
                    diam_min_m=diam.min_m if diam else None,
                    diam_nom_m=diam.nom_m if diam else None,
                    diam_max_m=diam.max_m if diam else None,
                    size_method=diam.method if diam else "UNKNOWN",
                    impact_energy_mt=energy_mt,
                    neo_score=score,
                    city_killer_score=ck_score,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    obs_utc=str(row.get("Updated") or now),
                    n_obs=n_obs,
                    arc_hours=arc_hours,
                    triage_status=TriageStatus.NEW.value,
                    metadata_json=json.dumps(
                        {
                            "V": row.get("V"),
                            "Not_Seen_dys": row.get("Not_Seen_dys"),
                            "Discovery_year": row.get("Discovery_year"),
                            "Discovery_month": row.get("Discovery_month"),
                            "Discovery_day": row.get("Discovery_day"),
                        }
                    ),
                    updated_utc=now,
                )
            )
        return candidates

    def fetch_observations_for_designation(
        self, designation: str, *, observatory_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Query MPC Observations API (ADES JSON) for a given designation (e.g. Rubin X05 filter)."""
        payload = {"desigs": [designation], "output_format": ["ADES_DF"]}
        try:
            with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
                resp = client.get(MPC_GET_OBS_URL, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return []

        if not isinstance(data, list) or not data:
            return []
        obs = data[0].get("ADES_DF") or []
        if observatory_filter:
            obs = [o for o in obs if str(o.get("stn", "")).upper() == observatory_filter.upper()]
        return obs
