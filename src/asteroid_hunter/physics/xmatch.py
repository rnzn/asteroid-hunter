"""Known-object cross-matching via IMCCE SkyBoT and observer-aware JPL Horizons."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import httpx
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u

SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


@dataclass
class KnownObjectMatch:
    """A cataloged Solar System body matching an observed epoch and sky position."""

    designation: str
    ra_deg: float
    dec_deg: float
    sep_arcsec: float
    orbit_class: str = ""
    vmag: float | None = None
    dra_arcsec_hr: float | None = None
    ddec_arcsec_hr: float | None = None
    delta_au: float | None = None
    r_helio_au: float | None = None
    provider: str = "SKYBOT"


def _parse_sexagesimal_coord(ra_hms: str, dec_dms: str) -> tuple[float, float]:
    coord = SkyCoord(ra_hms, dec_dms, unit=(u.hourangle, u.deg), frame="icrs")
    return float(coord.ra.deg), float(coord.dec.deg)


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    c1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    c2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)
    return float(c1.separation(c2).arcsec)


class KnownObjectMatcher:
    """Cross-matches candidate positions against IMCCE SkyBoT and JPL Horizons.

    Supports both ground observatories (e.g. Rubin 'X05', geocentric '500') and
    L2 space telescopes (JWST '500@-170' / '@jwst') via JPL Horizons parallax verification.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 20.0,
        user_agent: str = "asteroid-hunter/0.1.0",
    ) -> None:
        self.timeout_s = timeout_s
        self.headers = {"User-Agent": user_agent}

    def query_skybot_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_mjd: float,
        *,
        radius_deg: float = 0.25,
        observer_code: str = "500",
    ) -> list[KnownObjectMatch]:
        """Query IMCCE SkyBoT for known asteroids in a cone around (ra, dec) at epoch_mjd."""
        epoch_iso = Time(epoch_mjd, format="mjd", scale="utc").isot
        params = {
            "-ep": epoch_iso,
            "-ra": f"{ra_deg:.6f}",
            "-dec": f"{dec_deg:.6f}",
            "-rd": f"{radius_deg:.4f}",
            "-loc": observer_code,
            "-mime": "json",
            "-output": "all",
        }
        try:
            with httpx.Client(timeout=self.timeout_s, headers=self.headers) as client:
                resp = client.get(SKYBOT_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except Exception:
            return []

        if not isinstance(payload, list):
            return []

        matches: list[KnownObjectMatch] = []
        for row in payload:
            try:
                name = str(row.get("Name", "")).strip()
                if not name:
                    continue
                ra_obj, dec_obj = _parse_sexagesimal_coord(
                    str(row.get("RA (hms)", "")),
                    str(row.get("DEC (dms)", "")),
                )
                sep = _angular_sep_arcsec(ra_deg, dec_deg, ra_obj, dec_obj)
                matches.append(
                    KnownObjectMatch(
                        designation=name,
                        ra_deg=ra_obj,
                        dec_deg=dec_obj,
                        sep_arcsec=round(sep, 3),
                        orbit_class=str(row.get("Class", "")),
                        vmag=_safe_float(row.get("VMag (mag)")),
                        dra_arcsec_hr=_safe_float(row.get("dRA (arcsec/h)")),
                        ddec_arcsec_hr=_safe_float(row.get("dDEC (arcsec/h)")),
                        delta_au=_safe_float(row.get("dg (ua)")),
                        r_helio_au=_safe_float(row.get("dh (ua)")),
                        provider="SKYBOT",
                    )
                )
            except Exception:
                continue

        matches.sort(key=lambda m: m.sep_arcsec)
        return matches

    def query_horizons_ephemeris(
        self,
        designation: str,
        epoch_mjd: float,
        *,
        observer_center: str = "500",
    ) -> dict[str, Any] | None:
        """Fetch exact astrometric RA/Dec and r_h/delta from JPL Horizons for a named body.

        Pass observer_center='500@-170' for JWST (L2) or 'X05@399' for Vera C. Rubin.
        """
        jd = Time(epoch_mjd, format="mjd", scale="utc").jd
        params = {
            "format": "json",
            "COMMAND": f"'{designation}'",
            "OBJ_DATA": "'NO'",
            "MAKE_EPHEM": "'YES'",
            "EPHEM_TYPE": "'OBSERVER'",
            "CENTER": f"'{observer_center}'",
            "TLIST": f"'{jd:.6f}'",
            "QUANTITIES": "'1,3,19,20,23'",
            "ANG_FORMAT": "'DEG'",
            "CSV_FORMAT": "'YES'",
        }
        try:
            with httpx.Client(timeout=self.timeout_s, headers=self.headers) as client:
                resp = client.get(HORIZONS_URL, params=params)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return None

        result_text = str(data.get("result", ""))
        if "$$SOE" not in result_text or "$$EOE" not in result_text:
            return None
        block = result_text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            return None

        parts = [p.strip() for p in lines[0].split(",")]
        # Standard CSV columns for QUANTITIES='1,3,19,20,23':
        # 0:Date, 1:solar_flag, 2:lunar_flag, 3:RA, 4:DEC, 5:dRA*cosD, 6:dDEC, 7:r, 8:rdot, 9:delta, 10:deldot, 11:S-O-T, ...
        if len(parts) < 5:
            return None
        ra = _safe_float(parts[3])
        dec = _safe_float(parts[4])
        if ra is None or dec is None:
            return None
        return {
            "designation": designation,
            "ra_deg": ra,
            "dec_deg": dec,
            "dra_arcsec_hr": _safe_float(parts[5]) if len(parts) > 5 else None,
            "ddec_arcsec_hr": _safe_float(parts[6]) if len(parts) > 6 else None,
            "r_helio_au": _safe_float(parts[7]) if len(parts) > 7 else None,
            "delta_au": _safe_float(parts[9]) if len(parts) > 9 else None,
            "observer_center": observer_center,
        }

    def match_position(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_mjd: float,
        *,
        match_radius_arcsec: float = 30.0,
        cone_radius_deg: float = 0.25,
        mission: str = "GROUND",
        observatory_code: str = "500",
    ) -> KnownObjectMatch | None:
        """Check whether (ra_deg, dec_deg, epoch_mjd) matches a known Solar System body.

        For L2 missions (JWST / ROMAN), expands the geocentric SkyBoT pre-search cone
        to account for L2 parallax (up to ~0.3-1 deg for close NEOs) and refines
        positions with JPL Horizons from the spacecraft center when available.
        """
        search_rad = max(cone_radius_deg, 0.5 if mission.upper() in {"JWST", "ROMAN"} else cone_radius_deg)
        skybot_hits = self.query_skybot_cone(
            ra_deg, dec_deg, epoch_mjd, radius_deg=search_rad, observer_code="500"
        )
        if not skybot_hits:
            return None

        # Direct match for ground observatories
        if mission.upper() not in {"JWST", "ROMAN"}:
            best = skybot_hits[0]
            return best if best.sep_arcsec <= match_radius_arcsec else None

        # For JWST (L2), query SkyBoT both at -loc 274 and geocentric fallback, then refine with Horizons 500@-170
        if mission.upper() == "JWST":
            l2_hits = self.query_skybot_cone(
                ra_deg, dec_deg, epoch_mjd, radius_deg=max(cone_radius_deg, 0.20), observer_code="274"
            )
            combined = {h.designation: h for h in (l2_hits + skybot_hits)}
            best_match: KnownObjectMatch | None = None
            for cand in list(combined.values())[:25]:
                eph = self.query_horizons_ephemeris(
                    cand.designation, epoch_mjd, observer_center="500@-170"
                )
                if eph is not None:
                    sep = _angular_sep_arcsec(ra_deg, dec_deg, eph["ra_deg"], eph["dec_deg"])
                    refined = KnownObjectMatch(
                        designation=cand.designation,
                        ra_deg=eph["ra_deg"],
                        dec_deg=eph["dec_deg"],
                        sep_arcsec=round(sep, 3),
                        orbit_class=cand.orbit_class,
                        vmag=cand.vmag,
                        dra_arcsec_hr=eph["dra_arcsec_hr"] or cand.dra_arcsec_hr,
                        ddec_arcsec_hr=eph["ddec_arcsec_hr"] or cand.ddec_arcsec_hr,
                        delta_au=eph["delta_au"] or cand.delta_au,
                        r_helio_au=eph["r_helio_au"] or cand.r_helio_au,
                        provider="HORIZONS_L2",
                    )
                    if refined.sep_arcsec <= match_radius_arcsec and (
                        best_match is None or refined.sep_arcsec < best_match.sep_arcsec
                    ):
                        best_match = refined
            return best_match

        best_match = None
        for cand in skybot_hits[:10]:
            if cand.sep_arcsec <= match_radius_arcsec and (
                best_match is None or cand.sep_arcsec < best_match.sep_arcsec
            ):
                best_match = cand

        return best_match


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None
