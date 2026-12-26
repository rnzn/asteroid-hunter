"""NASA JPL SSD/CNEOS clients: Scout (unconfirmed NEOs), SBDB, Sentry, and Close Approach Data."""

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
from asteroid_hunter.storage.schema import CandidateRecord, SourceSystem, TriageStatus

SCOUT_URL = "https://ssd-api.jpl.nasa.gov/scout.api"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
SBDB_QUERY_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SENTRY_URL = "https://ssd-api.jpl.nasa.gov/sentry.api"
CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _parse_scout_ra_dec(ra_str: str | None, dec_str: str | None) -> tuple[float | None, float | None]:
    if not ra_str or not dec_str:
        return None, None
    try:
        c = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg), frame="icrs")
        return round(float(c.ra.deg), 5), round(float(c.dec.deg), 5)
    except Exception:
        return None, None


class JPLClient:
    """Fetches unconfirmed NEO hazard assessments (Scout), confirmed NEOs (SBDB), Sentry, and CAD."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_scout_candidates(self) -> list[CandidateRecord]:
        """Fetch live unconfirmed NEO Confirmation Page candidates scored by NASA JPL Scout."""
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(SCOUT_URL)
            resp.raise_for_status()
            payload = resp.json()

        rows = payload.get("data") or []
        now = datetime.now(timezone.utc).isoformat()
        candidates: list[CandidateRecord] = []

        for row in rows:
            desig = str(row.get("objectName", "")).strip()
            if not desig:
                continue
            h_mag = _safe_float(row.get("H"))
            moid = _safe_float(row.get("moid"))
            v_inf = _safe_float(row.get("vInf"))
            neo_score = _safe_float(row.get("neoScore"))
            pha_score = _safe_float(row.get("phaScore"))
            n_obs = int(row.get("nObs") or 0)
            arc_days = _safe_float(row.get("arc")) or 0.0
            arc_hours = round(arc_days * 24.0, 2)
            ra_deg, dec_deg = _parse_scout_ra_dec(row.get("ra"), row.get("dec"))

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
                None,
                earth_moid_au=moid,
                neo_score=neo_score,
                pha_score=pha_score,
                diam_nom_m=diam.nom_m if diam else None,
            )
            energy_mt = estimate_impact_energy_mt(
                diam.nom_m if diam else None, v_inf_km_s=v_inf
            )
            ck_score = compute_city_killer_score(
                diam_nom_m=diam.nom_m if diam else None,
                orbit_class=orbit_cls,
                earth_moid_au=moid,
                neo_score=neo_score,
                pha_score=pha_score,
                is_known=False,
                arc_hours=arc_hours,
                min_band_m=self.settings.city_killer_min_m,
                max_band_m=self.settings.city_killer_max_m,
            )
            candidates.append(
                CandidateRecord(
                    candidate_id=f"jpl_scout:{desig}",
                    designation=desig,
                    is_known=False,
                    source_system=SourceSystem.JPL_SCOUT.value,
                    orbit_class_est=orbit_cls.value,
                    h_mag=h_mag,
                    diam_min_m=diam.min_m if diam else None,
                    diam_nom_m=diam.nom_m if diam else None,
                    diam_max_m=diam.max_m if diam else None,
                    size_method=diam.method if diam else "UNKNOWN",
                    earth_moid_au=moid,
                    v_inf_km_s=v_inf,
                    impact_energy_mt=energy_mt,
                    neo_score=neo_score,
                    pha_score=pha_score,
                    city_killer_score=ck_score,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    obs_utc=str(row.get("lastRun") or now),
                    n_obs=n_obs,
                    arc_hours=arc_hours,
                    triage_status=TriageStatus.NEW.value,
                    metadata_json=json.dumps(
                        {
                            "rating": row.get("rating"),
                            "caDist": row.get("caDist"),
                            "elong": row.get("elong"),
                            "unc": row.get("unc"),
                            "Vmag": row.get("Vmag"),
                            "ieoScore": row.get("ieoScore"),
                        }
                    ),
                    updated_utc=now,
                )
            )
        return candidates

    def fetch_sentry_city_killers(self, *, limit: int = 40) -> list[CandidateRecord]:
        """Fetch JPL Sentry impact-monitoring objects filtered to the city-killer H-magnitude band."""
        params = {
            "h-max": f"{self.settings.h_mag_max:.1f}",
        }
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(SENTRY_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        raw_rows = payload.get("data") or []
        rows = [
            r
            for r in raw_rows
            if (_safe_float(r.get("h")) or 99.0) >= self.settings.h_mag_min
        ][:limit]
        now = datetime.now(timezone.utc).isoformat()
        candidates: list[CandidateRecord] = []

        for row in rows:
            desig = str(row.get("des", "")).strip()
            if not desig:
                continue
            h_mag = _safe_float(row.get("h"))
            diam_km = _safe_float(row.get("diameter"))
            v_inf = _safe_float(row.get("v_inf"))
            ip = _safe_float(row.get("ip"))
            ps_cum = _safe_float(row.get("ps_cum"))

            if diam_km is not None:
                d_nom = round(diam_km * 1000.0, 2)
                d_min = round(d_nom * 0.7, 2)
                d_max = round(d_nom * 1.4, 2)
                method = "CATALOG"
            elif h_mag is not None:
                est = diameter_from_h_mag(h_mag)
                d_min, d_nom, d_max, method = est.min_m, est.nom_m, est.max_m, est.method
            else:
                d_min = d_nom = d_max = None
                method = "UNKNOWN"

            energy_mt = estimate_impact_energy_mt(d_nom, v_inf_km_s=v_inf)
            orbit_cls = classify_angular_rate(
                None, earth_moid_au=0.01, diam_nom_m=d_nom, pha_score=90.0
            )
            ck_score = compute_city_killer_score(
                diam_nom_m=d_nom,
                orbit_class=orbit_cls,
                earth_moid_au=0.01,
                pha_score=90.0,
                is_known=True,
                arc_hours=720.0,
                min_band_m=self.settings.city_killer_min_m,
                max_band_m=self.settings.city_killer_max_m,
            )
            candidates.append(
                CandidateRecord(
                    candidate_id=f"jpl_sentry:{desig}",
                    designation=desig,
                    is_known=True,
                    source_system=SourceSystem.JPL_SENTRY.value,
                    orbit_class_est=orbit_cls.value,
                    h_mag=h_mag,
                    diam_min_m=d_min,
                    diam_nom_m=d_nom,
                    diam_max_m=d_max,
                    size_method=method,
                    earth_moid_au=0.01,
                    v_inf_km_s=v_inf,
                    impact_energy_mt=energy_mt,
                    neo_score=100.0,
                    pha_score=90.0,
                    city_killer_score=ck_score,
                    obs_utc=str(row.get("last_obs") or now),
                    triage_status=TriageStatus.KNOWN.value,
                    metadata_json=json.dumps(
                        {
                            "fullname": row.get("fullname"),
                            "ip": ip,
                            "ps_cum": ps_cum,
                            "ts_max": row.get("ts_max"),
                            "range": row.get("range"),
                            "n_imp": row.get("n_imp"),
                        }
                    ),
                    updated_utc=now,
                )
            )
        return candidates

    def fetch_recent_city_killer_neos(self, *, limit: int = 40) -> list[CandidateRecord]:
        """Query JPL SBDB Query API for recently discovered / close-MOID city-killer NEOs."""
        # SBDB query: NEOs with H in [19.5, 25.5] and MOID <= 0.05 AU, sorted by first_obs desc
        params = {
            "fields": "pdes,full_name,H,diameter,albedo,q,e,i,moid,first_obs,last_obs,n_obs_used,condition_code",
            "sb-group": "neo",
            "sb-cdata": json.dumps(
                {
                    "AND": [
                        f"H|RG|{self.settings.h_mag_min}|{self.settings.h_mag_max}",
                        f"moid|LE|{self.settings.pha_moid_max_au}",
                    ]
                }
            ),
            "sort": "-first_obs",
            "limit": str(limit),
        }
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(SBDB_QUERY_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        fields = payload.get("fields") or []
        data_rows = payload.get("data") or []
        now = datetime.now(timezone.utc).isoformat()
        candidates: list[CandidateRecord] = []

        for raw in data_rows:
            row = dict(zip(fields, raw))
            desig = str(row.get("pdes") or "").strip()
            if not desig:
                continue
            h_mag = _safe_float(row.get("H"))
            moid = _safe_float(row.get("moid"))
            q_au = _safe_float(row.get("q"))
            ecc = _safe_float(row.get("e"))
            inc = _safe_float(row.get("i"))
            diam_km = _safe_float(row.get("diameter"))
            n_obs = int(row.get("n_obs_used") or 0)

            if diam_km is not None:
                d_nom = round(diam_km * 1000.0, 2)
                d_min, d_max, method = round(d_nom * 0.8, 2), round(d_nom * 1.2, 2), "CATALOG"
            elif h_mag is not None:
                est = diameter_from_h_mag(h_mag)
                d_min, d_nom, d_max, method = est.min_m, est.nom_m, est.max_m, est.method
            else:
                d_min = d_nom = d_max = None
                method = "UNKNOWN"

            orbit_cls = classify_angular_rate(
                None, q_au=q_au, earth_moid_au=moid, diam_nom_m=d_nom
            )
            energy_mt = estimate_impact_energy_mt(d_nom)
            ck_score = compute_city_killer_score(
                diam_nom_m=d_nom,
                orbit_class=orbit_cls,
                earth_moid_au=moid,
                is_known=True,
                arc_hours=240.0,
                min_band_m=self.settings.city_killer_min_m,
                max_band_m=self.settings.city_killer_max_m,
            )
            candidates.append(
                CandidateRecord(
                    candidate_id=f"jpl_sbdb:{desig}",
                    designation=desig,
                    is_known=True,
                    source_system=SourceSystem.JPL_SBDB.value,
                    orbit_class_est=orbit_cls.value,
                    h_mag=h_mag,
                    diam_min_m=d_min,
                    diam_nom_m=d_nom,
                    diam_max_m=d_max,
                    size_method=method,
                    earth_moid_au=moid,
                    q_au=q_au,
                    e=ecc,
                    inc_deg=inc,
                    impact_energy_mt=energy_mt,
                    neo_score=100.0,
                    city_killer_score=ck_score,
                    obs_utc=str(row.get("last_obs") or now),
                    n_obs=n_obs,
                    triage_status=TriageStatus.KNOWN.value,
                    metadata_json=json.dumps(
                        {
                            "full_name": row.get("full_name"),
                            "first_obs": row.get("first_obs"),
                            "albedo": row.get("albedo"),
                            "condition_code": row.get("condition_code"),
                        }
                    ),
                    updated_utc=now,
                )
            )
        return candidates

    def fetch_upcoming_close_approaches(self, *, dist_max_au: float = 0.05, limit: int = 25) -> list[dict[str, Any]]:
        """Query JPL Close Approach Data API for upcoming Earth approaches."""
        params = {
            "dist-max": str(dist_max_au),
            "date-min": "now",
            "date-max": "+60",
            "h-max": f"{self.settings.h_mag_max:.1f}",
            "sort": "dist",
            "limit": str(limit),
        }
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(CAD_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        fields = payload.get("fields") or []
        return [dict(zip(fields, row)) for row in (payload.get("data") or [])]
