"""MAST Archive client for JWST (MIRI/NIRCam FITS) and Roman Space Telescope (WFI ASDF)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astropy.coordinates import SkyCoord
import astropy.units as u

from asteroid_hunter.config import Settings
from asteroid_hunter.storage.cache import CacheManager


@dataclass
class MASTObservationSummary:
    obs_id: str
    mission: str
    instrument: str
    filters: str
    target_name: str
    ra_deg: float
    dec_deg: float
    ecliptic_lat_deg: float
    t_min_mjd: float
    t_exptime_s: float
    data_url: str | None = None
    product_filename: str | None = None


class MASTClient:
    """Queries STScI MAST for public ecliptic JWST & Roman WFI observations with LRU-cached downloads."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self.cache = CacheManager(
            self.settings.cache_dir, max_bytes=self.settings.cache_max_bytes
        )

    def search_ecliptic_observations(
        self,
        *,
        mission: str = "JWST",
        instrument: str | None = None,
        max_ecliptic_lat_deg: float = 15.0,
        ra_range: tuple[float, float] | None = None,
        dec_range: tuple[float, float] | None = None,
        limit: int = 30,
    ) -> list[MASTObservationSummary]:
        """Search public MAST science image observations near the ecliptic plane.

        Uses a targeted ecliptic sky window by default (e.g. near the Galactic Bulge /
        ecliptic crossing for Roman, or a deep ecliptic strip for JWST) so queries complete
        in seconds instead of streaming hundreds of thousands of archive rows.
        """
        import json
        import httpx

        mission_upper = mission.upper()
        if mission_upper == "JWST":
            ra_range = ra_range or (0.0, 45.0)
            dec_range = dec_range or (-4.0, 18.0)
            filters_jwst: list[dict[str, Any]] = [
                {"paramName": "productLevel", "values": ["2b"]},
                {"paramName": "exp_type", "values": ["MIR_IMAGE"]},
                {"paramName": "isRestricted", "values": ["false"]},
                {"paramName": "filter", "values": ["F1000W", "F1280W", "F1500W", "F770W"]},
                {"paramName": "targ_ra", "values": [{"min": ra_range[0], "max": ra_range[1]}]},
                {"paramName": "targ_dec", "values": [{"min": dec_range[0], "max": dec_range[1]}]},
            ]
            req = {
                "service": "Mast.Jwst.Filtered.Miri",
                "format": "json",
                "params": {
                    "columns": "filename,obs_id,program,targname,filter,expstart,effexptm,targ_ra,targ_dec",
                    "filters": filters_jwst,
                },
                "pagesize": max(limit * 4, 80),
                "page": 1,
            }
            try:
                with httpx.Client(
                    timeout=min(self.settings.http_timeout_s, 15.0),
                    headers={"User-Agent": self.settings.user_agent},
                ) as client:
                    resp = client.post(
                        "https://mast.stsci.edu/api/v0/invoke",
                        data={"request": json.dumps(req)},
                    )
                    resp.raise_for_status()
                    rows = resp.json().get("data") or []
            except Exception:
                return []

            results_jwst: list[MASTObservationSummary] = []
            for row in rows:
                fn = str(row.get("filename", ""))
                if not fn.endswith("_cal.fits"):
                    continue
                if len(results_jwst) >= limit:
                    break
                try:
                    ra = float(row.get("targ_ra"))
                    dec = float(row.get("targ_dec"))
                    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
                    ecl_lat = float(coord.geocentrictrueecliptic.lat.deg)
                    if abs(ecl_lat) > max_ecliptic_lat_deg:
                        continue
                    results_jwst.append(
                        MASTObservationSummary(
                            obs_id=str(row.get("obs_id", "")),
                            mission="JWST",
                            instrument="MIRI/IMAGE",
                            filters=str(row.get("filter", "")),
                            target_name=str(row.get("targname") or f"Prog {row.get('program', '')}"),
                            ra_deg=round(ra, 6),
                            dec_deg=round(dec, 6),
                            ecliptic_lat_deg=round(ecl_lat, 2),
                            t_min_mjd=float(row.get("expstart") or 0.0),
                            t_exptime_s=float(row.get("effexptm") or 0.0),
                            data_url=f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{fn}",
                            product_filename=fn,
                        )
                    )
                except Exception:
                    continue
            results_jwst.sort(key=lambda r: abs(r.ecliptic_lat_deg))
            return results_jwst

        # Narrow, high-yield ecliptic sky patch for Roman CAOM queries
        if ra_range is None or dec_range is None:
            ra_range = ra_range or (266.2, 266.7)
            dec_range = dec_range or (-29.2, -28.7)

        filters: list[dict[str, Any]] = [
            {"paramName": "obs_collection", "values": [mission_upper]},
            {"paramName": "dataproduct_type", "values": ["image"]},
            {"paramName": "dataRights", "values": ["PUBLIC"]},
            {"paramName": "s_ra", "values": [{"min": ra_range[0], "max": ra_range[1]}]},
            {"paramName": "s_dec", "values": [{"min": dec_range[0], "max": dec_range[1]}]},
        ]
        if instrument:
            filters.append({"paramName": "instrument_name", "values": [instrument]})

        request_payload = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {"columns": "*", "filters": filters},
            "pagesize": max(limit * 2, 25),
            "page": 1,
        }

        try:
            with httpx.Client(
                timeout=min(self.settings.http_timeout_s, 15.0),
                headers={"User-Agent": self.settings.user_agent},
            ) as client:
                resp = client.post(
                    "https://mast.stsci.edu/api/v0/invoke",
                    data={"request": json.dumps(request_payload)},
                )
                resp.raise_for_status()
                payload = resp.json()
        except Exception:
            return []

        rows = payload.get("data") or []
        if not rows:
            return []

        results: list[MASTObservationSummary] = []
        for row in rows:
            if len(results) >= limit:
                break
            try:
                ra = float(row.get("s_ra"))
                dec = float(row.get("s_dec"))
                coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
                ecl_lat = float(coord.geocentrictrueecliptic.lat.deg)
                if abs(ecl_lat) > max_ecliptic_lat_deg:
                    continue
                results.append(
                    MASTObservationSummary(
                        obs_id=str(row.get("obs_id", "")),
                        mission=mission_upper,
                        instrument=str(row.get("instrument_name", "")),
                        filters=str(row.get("filters", "")),
                        target_name=str(row.get("target_name", "")),
                        ra_deg=round(ra, 6),
                        dec_deg=round(dec, 6),
                        ecliptic_lat_deg=round(ecl_lat, 2),
                        t_min_mjd=float(row.get("t_min") or 0.0),
                        t_exptime_s=float(row.get("t_exptime") or 0.0),
                        data_url=str(row.get("dataURL")) if row.get("dataURL") else None,
                    )
                )
            except Exception:
                continue

        results.sort(key=lambda r: abs(r.ecliptic_lat_deg))
        return results

    def download_targeted_products(
        self,
        obs_ids: list[str],
        *,
        mission: str = "JWST",
        max_files: int = 4,
        sca_filter: str | None = "WFI01",
    ) -> list[Path]:
        """Download targeted Level-2 science frames (single Roman SCA or JWST cal.fits) into the LRU cache."""
        from astroquery.mast import Observations

        downloaded: list[Path] = []
        if not obs_ids:
            return downloaded

        obs_table = Observations.query_criteria(
            obs_collection=mission.upper(),
            obs_id=obs_ids,
        )
        if obs_table is None or len(obs_table) == 0:
            return downloaded

        products = Observations.get_product_list(obs_table)
        if products is None or len(products) == 0:
            return downloaded

        # Filter to calibrated science files only
        wanted_suffix = "_cal.asdf" if mission.upper() == "ROMAN" else "_cal.fits"
        selected_indices = []
        for idx, row in enumerate(products):
            fname = str(row["productFilename"])
            if not fname.endswith(wanted_suffix):
                continue
            if mission.upper() == "ROMAN" and sca_filter and sca_filter.lower() not in fname.lower():
                continue
            selected_indices.append(idx)
            if len(selected_indices) >= max_files:
                break

        if not selected_indices:
            return downloaded

        sub_products = products[selected_indices]
        for row in sub_products:
            fname = str(row["productFilename"])
            cache_key = f"{mission.upper()}:{fname}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                downloaded.append(cached)
                continue

            dest_path = self.cache.path_for(cache_key, fname)
            manifest = Observations.download_products(
                sub_products[sub_products["productFilename"] == fname],
                download_dir=str(dest_path.parent),
                flat=True,
            )
            if manifest is not None and len(manifest) > 0:
                local = Path(str(manifest["Local Path"][0]))
                if local.exists():
                    self.cache.register(cache_key, local, {"mission": mission.upper()})
                    downloaded.append(local)

        return downloaded
