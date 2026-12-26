"""Synthetic JWST MIRI (FITS + WCS) and Roman WFI L2 (ASDF + gwcs) generators with injected asteroids."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import asdf
import numpy as np
from astropy import coordinates as coord
from astropy import units as u
from astropy.io import fits
from astropy.modeling import models
from astropy.time import Time
from astropy.wcs import WCS
from gwcs import coordinate_frames as cf
from gwcs import wcs as gwcs_wcs

from asteroid_hunter.physics.sizing import neatm_flux_jy


@dataclass
class InjectedTruth:
    name: str
    x0_px: float
    y0_px: float
    vx_px_hr: float
    vy_px_hr: float
    ra0_deg: float
    dec0_deg: float
    diameter_m: float
    flux_jy: float
    single_frame_snr: float


def _add_gaussian_psf(
    img: np.ndarray, cx: float, cy: float, total_flux: float, sigma_px: float = 1.2
) -> None:
    h, w = img.shape
    r = int(math.ceil(4.0 * sigma_px))
    x0 = max(0, int(math.floor(cx)) - r)
    x1 = min(w, int(math.ceil(cx)) + r + 1)
    y0 = max(0, int(math.floor(cy)) - r)
    y1 = min(h, int(math.ceil(cy)) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    psf = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma_px**2)))
    psf /= 2.0 * math.pi * (sigma_px**2)
    img[y0:y1, x0:x1] += (total_flux * psf).astype(np.float32)


def generate_synthetic_jwst_miri_sequence(
    out_dir: Path | str,
    *,
    n_frames: int = 10,
    size: int = 128,
    arc_hours: float = 2.0,
    ra_center_deg: float = 150.0,
    dec_center_deg: float = 12.0,
    asteroid_diameter_m: float = 85.0,
    r_helio_au: float = 1.25,
    delta_au: float = 0.35,
    vx_px_hr: float = 14.0,
    vy_px_hr: float = -6.0,
    seed: int = 42,
) -> tuple[list[Path], InjectedTruth]:
    """Generate a synthetic multi-exposure JWST MIRI F1000W FITS sequence with a faint decameter NEO.

    Includes stationary background stars, dither offsets, Gaussian background noise,
    and single-frame cosmic ray spikes to verify split-half CR rejection and NEATM recovery.
    """
    rng = np.random.default_rng(seed)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    pixel_scale_arcsec = 0.11
    rad_per_px = math.radians(pixel_scale_arcsec / 3600.0)
    pixar_sr = rad_per_px * rad_per_px
    wavelength_um = 10.0

    # Compute physically realistic MIRI 10 um thermal flux (Jy) via NEATM
    flux_jy = neatm_flux_jy(
        diameter_m=asteroid_diameter_m,
        wavelength_um=wavelength_um,
        r_helio_au=r_helio_au,
        delta_obs_au=delta_au,
        phase_angle_deg=25.0,
    )
    # Convert Jy -> summed MJy/sr pixel integral
    total_mjsr = flux_jy / (pixar_sr * 1.0e6)

    # Set per-pixel noise so single-frame matched-filter SNR is ~2.3 (invisible in 1 frame,
    # ~7.3 SNR when shifted-and-stacked over 10 frames!)
    psf_sigma = 1.2
    peak_mjsr = total_mjsr / (2.0 * math.pi * psf_sigma**2)
    # Matched filter single-frame SNR = total_mjsr / (2 * sqrt(pi) * sigma * noise_sigma)
    target_single_snr = 2.4
    noise_sigma = total_mjsr / (2.0 * math.sqrt(math.pi) * psf_sigma * target_single_snr)

    # Stationary background stars in reference pixel coordinates
    n_stars = 18
    star_xs = rng.uniform(12, size - 12, size=n_stars)
    star_ys = rng.uniform(12, size - 12, size=n_stars)
    star_fluxes = rng.uniform(8.0, 45.0, size=n_stars) * total_mjsr

    # Injected asteroid starting coordinates in ref frame
    x0, y0 = 36.0, 82.0
    t0_mjd = 61399.5  # Dec 2026
    dt_hours = np.linspace(0.0, arc_hours, n_frames)

    # Reference WCS
    ref_wcs = WCS(naxis=2)
    ref_wcs.wcs.crpix = [size / 2.0 + 1.0, size / 2.0 + 1.0]
    ref_wcs.wcs.crval = [ra_center_deg, dec_center_deg]
    deg_per_px = pixel_scale_arcsec / 3600.0
    ref_wcs.wcs.cdelt = [-deg_per_px, deg_per_px]
    ref_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra0, dec0 = ref_wcs.pixel_to_world_values(x0, y0)
    paths: list[Path] = []

    for i in range(n_frames):
        # Small realistic dither offsets (+/- 2 px)
        dither_x = 0.0 if i == 0 else float(rng.uniform(-2.0, 2.0))
        dither_y = 0.0 if i == 0 else float(rng.uniform(-2.0, 2.0))

        img = rng.normal(loc=12.0, scale=noise_sigma, size=(size, size)).astype(np.float32)
        for sx, sy, sf in zip(star_xs, star_ys, star_fluxes):
            _add_gaussian_psf(img, float(sx - dither_x), float(sy - dither_y), float(sf), psf_sigma)

        # Inject moving asteroid
        ax = x0 + vx_px_hr * float(dt_hours[i]) - dither_x
        ay = y0 + vy_px_hr * float(dt_hours[i]) - dither_y
        _add_gaussian_psf(img, ax, ay, total_mjsr, psf_sigma)

        # Inject 2 unflagged cosmic rays per frame (must be rejected by split-half check!)
        for _ in range(2):
            crx = int(rng.integers(10, size - 10))
            cry = int(rng.integers(10, size - 10))
            img[cry, crx] += float(peak_mjsr * 12.0)

        dq = np.zeros((size, size), dtype=np.uint32)
        dq[5:7, 5:7] = 1  # Bad pixel patch
        err = np.full((size, size), noise_sigma, dtype=np.float32)

        w = ref_wcs.deepcopy()
        w.wcs.crpix = [size / 2.0 + 1.0 - dither_x, size / 2.0 + 1.0 - dither_y]

        primary = fits.PrimaryHDU()
        primary.header["TELESCOP"] = "SYNTHETIC_JWST"
        primary.header["INSTRUME"] = "MIRI"
        primary.header["FILTER"] = "F1000W"
        primary.header["WAVELEN"] = wavelength_um
        primary.header["MJD-AVG"] = t0_mjd + float(dt_hours[i]) / 24.0
        primary.header["DATE-OBS"] = Time(t0_mjd + float(dt_hours[i]) / 24.0, format="mjd").isot
        primary.header["EXPTIME"] = 180.0

        sci_hdu = fits.ImageHDU(data=img, header=w.to_header(), name="SCI")
        sci_hdu.header["BUNIT"] = "MJy/sr"
        sci_hdu.header["PIXAR_SR"] = pixar_sr
        err_hdu = fits.ImageHDU(data=err, name="ERR")
        dq_hdu = fits.ImageHDU(data=dq, name="DQ")

        fpath = dest / f"jw_synth_miri_{i:02d}_cal.fits"
        fits.HDUList([primary, sci_hdu, err_hdu, dq_hdu]).writeto(fpath, overwrite=True)
        paths.append(fpath)

    truth = InjectedTruth(
        name="SYNTH-JWST-NEO-85M",
        x0_px=x0,
        y0_px=y0,
        vx_px_hr=vx_px_hr,
        vy_px_hr=vy_px_hr,
        ra0_deg=float(ra0),
        dec0_deg=float(dec0),
        diameter_m=asteroid_diameter_m,
        flux_jy=flux_jy,
        single_frame_snr=target_single_snr,
    )
    return paths, truth


def _build_roman_gwcs(
    size: int, ra_center_deg: float, dec_center_deg: float, pixel_scale_arcsec: float, dither_x: float, dither_y: float
) -> gwcs_wcs.WCS:
    """Build a real gwcs tangent-plane WCS matching Roman WFI ASDF conventions."""
    deg_per_px = pixel_scale_arcsec / 3600.0
    shift_x = models.Shift(-(size / 2.0 - dither_x))
    shift_y = models.Shift(-(size / 2.0 - dither_y))
    scale_x = models.Scale(-deg_per_px)
    scale_y = models.Scale(deg_per_px)
    tan = models.Pix2Sky_TAN()
    rot = models.RotateNative2Celestial(ra_center_deg, dec_center_deg, 180.0)

    forward = (shift_x & shift_y) | (scale_x & scale_y) | tan | rot
    det_frame = cf.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    sky_frame = cf.CelestialFrame(reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg))
    return gwcs_wcs.WCS([(det_frame, forward), (sky_frame, None)])


def generate_synthetic_roman_wfi_sequence(
    out_dir: Path | str,
    *,
    n_frames: int = 5,
    size: int = 160,
    arc_hours: float = 1.0,
    ra_center_deg: float = 266.4,
    dec_center_deg: float = -22.5,
    vx_px_hr: float = 36.0,
    vy_px_hr: float = 18.0,
    seed: int = 101,
) -> tuple[list[Path], InjectedTruth]:
    """Generate a synthetic multi-dither Roman WFI Level-2 ASDF sequence (with gwcs) and fast NEO."""
    rng = np.random.default_rng(seed)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    pixel_scale_arcsec = 0.11
    psf_sigma = 1.15
    noise_sigma = 0.08
    # Brighter single-frame SNR (~8.5) for multi-dither difference-imaging tracklet linker
    total_flux = 8.5 * 2.0 * math.sqrt(math.pi) * psf_sigma * noise_sigma

    n_stars = 30
    star_xs = rng.uniform(12, size - 12, size=n_stars)
    star_ys = rng.uniform(12, size - 12, size=n_stars)
    star_fluxes = rng.uniform(5.0, 40.0, size=n_stars) * total_flux

    x0, y0 = 42.0, 50.0
    t0_mjd = 61400.2
    dt_hours = np.linspace(0.0, arc_hours, n_frames)

    ref_gwcs = _build_roman_gwcs(size, ra_center_deg, dec_center_deg, pixel_scale_arcsec, 0.0, 0.0)
    ra0, dec0 = ref_gwcs.pixel_to_world_values(x0, y0)
    paths: list[Path] = []

    for i in range(n_frames):
        dither_x = 0.0 if i == 0 else float(rng.uniform(-3.0, 3.0))
        dither_y = 0.0 if i == 0 else float(rng.uniform(-3.0, 3.0))
        img = rng.normal(loc=2.5, scale=noise_sigma, size=(size, size)).astype(np.float32)

        for sx, sy, sf in zip(star_xs, star_ys, star_fluxes):
            _add_gaussian_psf(img, float(sx - dither_x), float(sy - dither_y), float(sf), psf_sigma)

        ax = x0 + vx_px_hr * float(dt_hours[i]) - dither_x
        ay = y0 + vy_px_hr * float(dt_hours[i]) - dither_y
        _add_gaussian_psf(img, ax, ay, total_flux, psf_sigma)

        dq = np.zeros((size, size), dtype=np.uint32)
        dq[20:22, 20:22] = 4  # Simulated hot pixels masked in DQ
        img[20:22, 20:22] = 500.0
        err = np.full((size, size), noise_sigma, dtype=np.float32)

        gw = _build_roman_gwcs(
            size, ra_center_deg, dec_center_deg, pixel_scale_arcsec, dither_x, dither_y
        )
        mjd_i = t0_mjd + float(dt_hours[i]) / 24.0

        tree = {
            "roman": {
                "data": img,
                "err": err,
                "dq": dq,
                "meta": {
                    "telescope": "SYNTHETIC_ROMAN",
                    "bunit": "MJy/sr",
                    "wcs": gw,
                    "instrument": {
                        "name": "WFI",
                        "detector": "WFI01",
                        "optical_element": "F146",
                    },
                    "exposure": {
                        "mid_time": Time(mjd_i, format="mjd").isot,
                        "mid_time_mjd": mjd_i,
                        "effective_exposure_time": 120.0,
                    },
                },
            }
        }
        fpath = dest / f"r0000101001001_wfi01_{i:02d}_cal.asdf"
        asdf.AsdfFile(tree).write_to(fpath)
        paths.append(fpath)

    truth = InjectedTruth(
        name="SYNTH-ROMAN-NEO-140M",
        x0_px=x0,
        y0_px=y0,
        vx_px_hr=vx_px_hr,
        vy_px_hr=vy_px_hr,
        ra0_deg=float(ra0),
        dec0_deg=float(dec0),
        diameter_m=140.0,
        flux_jy=0.0,
        single_frame_snr=8.5,
    )
    return paths, truth
