"""Fink community alert broker client for Vera C. Rubin Observatory (LSST) and ZTF."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

import httpx
from astropy.coordinates import SkyCoord
import astropy.units as u

from asteroid_hunter.config import Settings
from asteroid_hunter.physics.scoring import (
    classify_angular_rate,
    compute_city_killer_score,
    estimate_impact_energy_mt,
)
from asteroid_hunter.physics.sizing import diameter_from_h_mag
from asteroid_hunter.storage.schema import (
    CandidateRecord,
    ObservationRecord,
    OrbitClass,
    SourceSystem,
    TriageStatus,
)

FINK_LSST_BASE = "https://api.lsst.fink-portal.org/api/v1"
FINK_ZTF_BASE = "https://api.ztf.fink-portal.org/api/v1"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _ecliptic_lat_deg(ra_deg: float, dec_deg: float) -> float:
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    return float(coord.geocentrictrueecliptic.lat.deg)


class FinkClient:
    """Queries Fink Rubin/LSST and ZTF REST APIs for Solar System & unlinked moving alerts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_lsst_statistics(self, date: str = "") -> list[dict[str, Any]]:
        """Fetch latest nightly ingestion statistics from the Fink Rubin/LSST broker."""
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.post(
                f"{FINK_LSST_BASE}/statistics",
                json={"date": date, "output-format": "json"},
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []

    def fetch_lsst_tags(
        self,
        tag: str = "in_sso_catalog",
        *,
        n: int = 30,
        startdate: str | None = None,
        stopdate: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch latest Rubin/LSST alerts matching a Fink tag (e.g. Solar System or orphan candidates)."""
        body: dict[str, Any] = {"tag": tag, "n": n, "output-format": "json"}
        if startdate:
            body["startdate"] = startdate
        if stopdate:
            body["stopdate"] = stopdate
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.post(f"{FINK_LSST_BASE}/tags", json=body)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data if isinstance(data, list) else []

    def fetch_ztf_sso_candidates(self, *, n: int = 25) -> list[dict[str, Any]]:
        """Fetch latest Solar System candidate alerts from Fink ZTF."""
        body = {
            "class": "Solar System candidate",
            "n": n,
            "output-format": "json",
        }
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.post(f"{FINK_ZTF_BASE}/latests", json=body)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data if isinstance(data, list) else []

    def fetch_lsst_sso_by_name(self, designation: str) -> list[dict[str, Any]]:
        """Retrieve Rubin/LSST diaSource detections associated with a Solar System object."""
        body = {"n_or_d": designation, "output-format": "json"}
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.post(f"{FINK_LSST_BASE}/sso", json=body)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data if isinstance(data, list) else []

    def harvest_moving_candidates(
        self,
        *,
        limit: int = 30,
        max_ecliptic_lat_deg: float = 25.0,
    ) -> tuple[list[CandidateRecord], list[ObservationRecord], dict[str, Any]]:
        """Pull live Rubin/LSST (and ZTF fallback) Solar System & orphan moving alerts.

        Targets both newly reported Solar System alerts and unlinked single-night alerts near
        the ecliptic that fall outside Rubin's 3-night/14-day HelioLinC3D linking window.
        """
        stats = self.fetch_lsst_statistics()
        meta: dict[str, Any] = {
            "lsst_stats_latest": stats[-1] if stats else {},
            "tags_queried": [],
        }

        alerts: list[tuple[str, dict[str, Any]]] = []

        # Query live Rubin/LSST moving-object tags over the past 14 days
        from datetime import timedelta

        start_str = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        for tag in ("fink_fat_sso_candidate", "faint_trails", "is_solar_system"):
            rows = self.fetch_lsst_tags(tag=tag, n=limit, startdate=start_str)
            meta["tags_queried"].append({"tag": tag, "count": len(rows)})
            if not rows:
                continue
            # Filter out same-MJD multi-CCD satellite streaks in faint_trails
            if tag == "faint_trails":
                mjd_counts: dict[str, int] = {}
                for r in rows:
                    key = f"{float(r.get('r:midpointMjdTai') or 0.0):.5f}"
                    mjd_counts[key] = mjd_counts.get(key, 0) + 1
                rows = [
                    r
                    for r in rows
                    if mjd_counts.get(f"{float(r.get('r:midpointMjdTai') or 0.0):.5f}", 0) == 1
                    and not r.get("r:glint_trail")
                ]
            for r in rows:
                r["f:tag"] = tag
                alerts.append((SourceSystem.RUBIN_FINK.value, r))

        # Also query ZTF Solar System candidates (proven live orphan/candidate stream)
        ztf_rows = self.fetch_ztf_sso_candidates(n=limit)
        meta["ztf_sso_candidates"] = len(ztf_rows)
        for r in ztf_rows:
            alerts.append((SourceSystem.ZTF_FINK.value, r))

        now = datetime.now(timezone.utc).isoformat()
        candidates: list[CandidateRecord] = []
        observations: list[ObservationRecord] = []
        seen: set[str] = set()

        for src_sys, row in alerts:
            ra = _safe_float(row.get("r:ra") or row.get("i:ra") or row.get("ra"))
            dec = _safe_float(row.get("r:dec") or row.get("i:dec") or row.get("dec"))
            if ra is None or dec is None:
                continue

            ecl_lat = abs(_ecliptic_lat_deg(ra, dec))
            if ecl_lat > max_ecliptic_lat_deg:
                continue

            obj_id = str(
                row.get("r:diaObjectId")
                or row.get("r:ssObjectId")
                or row.get("i:objectId")
                or row.get("r:diaSourceId")
                or ""
            ).strip()
            if not obj_id or obj_id in seen:
                continue
            seen.add(obj_id)

            mag = _safe_float(
                row.get("r:psfMag") or row.get("i:magpsf") or row.get("r:apFlux")
            )
            band = str(row.get("r:band") or row.get("i:fid") or "r")
            obs_time = str(
                row.get("r:midpointMjdTai") or row.get("i:jd") or row.get("v:lastdate") or now
            )
            ss_name = str(row.get("i:ssnamenr") or row.get("r:ssObjectId") or "").strip()
            is_known = bool(ss_name and ss_name.lower() not in {"null", "none", "0", ""})

            # Conservative H-mag proxy for unlinked survey alert (~22.5 -> ~100 m NEO if at ~0.3 AU)
            h_proxy = (mag + 2.0) if (mag is not None and 10.0 <= mag <= 26.0) else None
            diam = (
                diameter_from_h_mag(
                    h_proxy,
                    p_v_dark=self.settings.albedo_dark,
                    p_v_nom=self.settings.albedo_nominal,
                    p_v_bright=self.settings.albedo_bright,
                )
                if h_proxy is not None
                else None
            )
            orbit_cls = OrbitClass.NEO_CANDIDATE if not is_known else OrbitClass.MBA_CANDIDATE
            energy_mt = estimate_impact_energy_mt(diam.nom_m if diam else None)
            ck_score = compute_city_killer_score(
                diam_nom_m=diam.nom_m if diam else None,
                orbit_class=orbit_cls,
                is_known=is_known,
                arc_hours=1.0,
                min_band_m=self.settings.city_killer_min_m,
                max_band_m=self.settings.city_killer_max_m,
            )

            prefix = "fink_lsst" if src_sys == SourceSystem.RUBIN_FINK.value else "fink_ztf"
            obs_code = "X05" if src_sys == SourceSystem.RUBIN_FINK.value else "I41"
            desig = ss_name if is_known else f"FINK-{obj_id[-8:]}"
            cand_id = f"{prefix}:{obj_id}"

            observations.append(
                ObservationRecord(
                    obs_id=f"{cand_id}:0",
                    tracklet_id=cand_id,
                    source_system=src_sys,
                    obs_utc=obs_time,
                    ra_deg=round(ra, 6),
                    dec_deg=round(dec, 6),
                    mag=mag,
                    band=band,
                    observatory_code=obs_code,
                )
            )
            candidates.append(
                CandidateRecord(
                    candidate_id=cand_id,
                    designation=desig,
                    tracklet_id=cand_id,
                    is_known=is_known,
                    source_system=src_sys,
                    orbit_class_est=orbit_cls.value,
                    h_mag=round(h_proxy, 2) if h_proxy is not None else None,
                    diam_min_m=diam.min_m if diam else None,
                    diam_nom_m=diam.nom_m if diam else None,
                    diam_max_m=diam.max_m if diam else None,
                    size_method="H_MAG_ALBEDO" if diam else "UNKNOWN",
                    impact_energy_mt=energy_mt,
                    city_killer_score=ck_score,
                    ra_deg=round(ra, 6),
                    dec_deg=round(dec, 6),
                    obs_utc=obs_time,
                    n_obs=1,
                    arc_hours=0.5,
                    triage_status=TriageStatus.KNOWN.value if is_known else TriageStatus.NEW.value,
                    metadata_json=json.dumps(
                        {
                            "ecliptic_lat_deg": round(ecl_lat, 2),
                            "fink_class": row.get("v:classification") or row.get("f:tag"),
                            "mag": mag,
                            "band": band,
                        }
                    ),
                    updated_utc=now,
                )
            )

        return candidates, observations, meta
