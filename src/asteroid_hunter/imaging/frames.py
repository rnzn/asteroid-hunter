"""Unified SpaceFrame data model and loaders for JWST (FITS + WCS) and Roman WFI (ASDF + gwcs)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

# Approximate central wavelengths (um) for common JWST MIRI/NIRCam and Roman WFI filters
FILTER_WAVELENGTH_UM: dict[str, float] = {
    # JWST MIRI
    "F560W": 5.6,
    "F770W": 7.7,
    "F1000W": 10.0,
    "F1130W": 11.3,
    "F1280W": 12.8,
    "F1500W": 15.0,
    "F1800W": 18.0,
    "F2100W": 21.0,
    # JWST NIRCam
    "F090W": 0.90,
    "F115W": 1.15,
    "F150W": 1.50,
    "F200W": 2.00,
    "F277W": 2.77,
    "F356W": 3.56,
    "F444W": 4.44,
    # Roman WFI
    "F062": 0.62,
    "F087": 0.87,
    "F106": 1.06,
    "F129": 1.29,
    "F146": 1.46,
    "F158": 1.58,
    "F184": 1.84,
    "F213": 2.13,
}


@dataclass
class SpaceFrame:
    """Normalized 2D calibrated science frame from JWST, Roman WFI, or synthetic generators."""

    data: np.ndarray  # float32 (H, W)
    err: np.ndarray | None
    dq: np.ndarray | None  # uint32 bitmask, 0 = good pixel
    wcs: Any  # astropy.wcs.WCS or gwcs.WCS
    epoch_mjd: float
    exptime_s: float
    filter_name: str
    wavelength_um: float
    mission: str  # "JWST", "ROMAN", "SYNTHETIC_JWST", "SYNTHETIC_ROMAN"
    instrument: str
    observatory_code: str
    pixel_scale_arcsec: float
    flux_unit: str = "MJy/sr"
    pixar_sr: float | None = None
    frame_ref: str = ""

    def pixel_to_sky(self, x: float, y: float) -> tuple[float, float]:
        """Convert 0-indexed (x, y) pixel coordinates to ICRS (ra_deg, dec_deg)."""
        if hasattr(self.wcs, "pixel_to_world_values"):
            ra, dec = self.wcs.pixel_to_world_values(x, y)
            return float(ra) % 360.0, float(dec)
        sky = self.wcs.pixel_to_world(x, y)
        return float(sky.ra.deg) % 360.0, float(sky.dec.deg)

    def sky_to_pixel(self, ra_deg: float, dec_deg: float) -> tuple[float, float]:
        """Convert ICRS (ra_deg, dec_deg) to 0-indexed (x, y) pixel coordinates."""
        if hasattr(self.wcs, "world_to_pixel_values"):
            x, y = self.wcs.world_to_pixel_values(ra_deg, dec_deg)
            return float(x), float(y)
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        x, y = self.wcs.world_to_pixel(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg))
        return float(x), float(y)

    def aperture_sum_to_jy(self, pixel_sum: float) -> float | None:
        """Convert integrated pixel flux sum to Janskys when flux calibration is available."""
        if pixel_sum <= 0:
            return None
        if self.flux_unit.upper() == "MJY/SR" and self.pixar_sr is not None and self.pixar_sr > 0:
            # 1 MJy/sr * sr = 1e6 Jy
            return float(pixel_sum * self.pixar_sr * 1.0e6)
        if self.flux_unit.upper() == "JY":
            return float(pixel_sum)
        return None


def _estimate_pixel_scale_arcsec(wcs: Any, shape: tuple[int, int]) -> float:
    cy, cx = shape[0] / 2.0, shape[1] / 2.0
    try:
        if hasattr(wcs, "pixel_to_world_values"):
            ra0, dec0 = wcs.pixel_to_world_values(cx, cy)
            ra1, dec1 = wcs.pixel_to_world_values(cx + 1.0, cy)
            dra = (float(ra1) - float(ra0)) * math.cos(math.radians(float(dec0)))
            ddec = float(dec1) - float(dec0)
            scale = math.hypot(dra, ddec) * 3600.0
            if 0.005 <= scale <= 10.0:
                return round(scale, 5)
    except Exception:
        pass
    return 0.11


def load_jwst_fits(path: Path | str) -> SpaceFrame:
    """Load a calibrated JWST Level-2/3 FITS image (MIRI or NIRCam)."""
    fpath = Path(path)
    with fits.open(fpath) as hdul:
        primary_hdr = hdul[0].header
        sci_hdu = hdul["SCI"] if "SCI" in hdul else hdul[0]
        sci_hdr = sci_hdu.header
        data = np.asarray(sci_hdu.data, dtype=np.float32)
        if data.ndim == 3:
            # Collapse ramp/integration cube along first axis if present
            data = np.nanmedian(data, axis=0).astype(np.float32)

        err = np.asarray(hdul["ERR"].data, dtype=np.float32) if "ERR" in hdul else None
        if err is not None and err.ndim == 3:
            err = np.nanmedian(err, axis=0).astype(np.float32)
        dq = np.asarray(hdul["DQ"].data, dtype=np.uint32) if "DQ" in hdul else None
        if dq is not None and dq.ndim == 3:
            dq = np.bitwise_or.reduce(dq, axis=0).astype(np.uint32)

        wcs = WCS(sci_hdr)
        mjd = (
            primary_hdr.get("MJD-AVG")
            or sci_hdr.get("MJD-AVG")
            or primary_hdr.get("EXPSTART")
            or sci_hdr.get("EXPSTART")
        )
        if mjd is None:
            date_obs = primary_hdr.get("DATE-OBS") or sci_hdr.get("DATE-OBS")
            mjd = float(Time(date_obs).mjd) if date_obs else 61000.0
        else:
            mjd = float(mjd)

        exptime = float(primary_hdr.get("EFFEXPTM") or primary_hdr.get("EXPTIME") or 100.0)
        filt = str(primary_hdr.get("FILTER") or sci_hdr.get("FILTER") or "F1000W").upper()
        instrument = str(primary_hdr.get("INSTRUME") or "MIRI").upper()
        mission = str(primary_hdr.get("TELESCOP") or "JWST").upper()
        if mission == "SYNTHETIC_JWST":
            obs_code = "274"
        else:
            obs_code = "274" if "JWST" in mission else "500"

        pixar_sr = sci_hdr.get("PIXAR_SR") or primary_hdr.get("PIXAR_SR")
        pixel_scale = _estimate_pixel_scale_arcsec(wcs, data.shape)
        if pixar_sr is None:
            # steradians per pixel from pixel scale
            rad_per_px = math.radians(pixel_scale / 3600.0)
            pixar_sr = rad_per_px * rad_per_px
        else:
            pixar_sr = float(pixar_sr)

        bunit = str(sci_hdr.get("BUNIT") or "MJy/sr")
        lam_um = float(
            primary_hdr.get("WAVELEN")
            or sci_hdr.get("WAVELEN")
            or FILTER_WAVELENGTH_UM.get(filt, 10.0)
        )

    return SpaceFrame(
        data=data,
        err=err,
        dq=dq,
        wcs=wcs,
        epoch_mjd=mjd,
        exptime_s=exptime,
        filter_name=filt,
        wavelength_um=lam_um,
        mission=mission,
        instrument=instrument,
        observatory_code=obs_code,
        pixel_scale_arcsec=pixel_scale,
        flux_unit=bunit,
        pixar_sr=pixar_sr,
        frame_ref=fpath.name,
    )


def load_roman_asdf(path: Path | str) -> SpaceFrame:
    """Load a Nancy Grace Roman Space Telescope Level-2 WFI ASDF file (with gwcs).

    Uses roman_datamodels when installed, and gracefully falls back to pure `asdf`
    so the pipeline runs cleanly without heavy CRDS dependencies.
    """
    fpath = Path(path)
    data: np.ndarray
    err: np.ndarray | None = None
    dq: np.ndarray | None = None
    wcs: Any = None
    meta: dict[str, Any] = {}

    try:
        import roman_datamodels as rdm  # type: ignore

        with rdm.open(fpath) as dm:
            data = np.asarray(dm.data, dtype=np.float32)
            err = np.asarray(dm.err, dtype=np.float32) if hasattr(dm, "err") and dm.err is not None else None
            dq = np.asarray(dm.dq, dtype=np.uint32) if hasattr(dm, "dq") and dm.dq is not None else None
            wcs = dm.meta.wcs
            exp = getattr(dm.meta, "exposure", None)
            inst = getattr(dm.meta, "instrument", None)
            mid_time = getattr(exp, "mid_time", None) if exp is not None else None
            mjd = float(Time(mid_time).mjd) if mid_time is not None else 61400.0
            exptime = float(getattr(exp, "effective_exposure_time", 100.0) or 100.0)
            filt = str(getattr(inst, "optical_element", "F146") or "F146").upper()
            detector = str(getattr(inst, "detector", "WFI01") or "WFI01").upper()
            mission = str(getattr(dm.meta, "telescope", "ROMAN") or "ROMAN").upper()
    except Exception:
        import asdf

        with asdf.open(fpath, memmap=False) as af:
            root = af.tree.get("roman", af.tree)
            data = np.array(root["data"], dtype=np.float32, copy=True)
            err = np.array(root["err"], dtype=np.float32, copy=True) if "err" in root and root["err"] is not None else None
            dq = np.array(root["dq"], dtype=np.uint32, copy=True) if "dq" in root and root["dq"] is not None else None
            meta = root.get("meta", {})
            wcs = meta.get("wcs")
            exp = meta.get("exposure", {})
            inst = meta.get("instrument", {})
            mid_time = exp.get("mid_time") or exp.get("mid_time_mjd")
            if isinstance(mid_time, (int, float)):
                mjd = float(mid_time)
            elif mid_time is not None:
                mjd = float(Time(mid_time).mjd)
            else:
                mjd = 61400.0
            exptime = float(exp.get("effective_exposure_time", 100.0))
            filt = str(inst.get("optical_element", "F146")).upper()
            detector = str(inst.get("detector", "WFI01")).upper()
            mission = str(meta.get("telescope", "ROMAN")).upper()

    pixel_scale = _estimate_pixel_scale_arcsec(wcs, data.shape)
    lam_um = FILTER_WAVELENGTH_UM.get(filt, 1.46)
    rad_per_px = math.radians(pixel_scale / 3600.0)
    pixar_sr = rad_per_px * rad_per_px
    bunit = str(meta.get("bunit", "MJy/sr")) if isinstance(meta, dict) else "MJy/sr"

    return SpaceFrame(
        data=data,
        err=err,
        dq=dq,
        wcs=wcs,
        epoch_mjd=mjd,
        exptime_s=exptime,
        filter_name=filt,
        wavelength_um=lam_um,
        mission=mission,
        instrument=f"WFI/{detector}",
        observatory_code="500",  # Roman L2 (placeholder until IAU MPC code assigned)
        pixel_scale_arcsec=pixel_scale,
        flux_unit=bunit,
        pixar_sr=pixar_sr,
        frame_ref=fpath.name,
    )


def load_space_frame(path: Path | str) -> SpaceFrame:
    """Auto-detect and load a JWST FITS or Roman WFI ASDF science frame."""
    fpath = Path(path)
    name_low = fpath.name.lower()
    if name_low.endswith(".asdf"):
        return load_roman_asdf(fpath)
    if name_low.endswith((".fits", ".fit", ".fits.gz", ".fts")):
        return load_jwst_fits(fpath)
    raise ValueError(f"Unsupported astronomical image format: {fpath.name}")
