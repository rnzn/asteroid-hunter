"""Sequence alignment, DQ masking, static-sky median subtraction, and SNR map normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import mad_std
from scipy.ndimage import shift as ndi_shift

from asteroid_hunter.imaging.frames import SpaceFrame


@dataclass
class PreprocessedSequence:
    """Aligned, static-sky-subtracted residual cube ready for tracklet linking or shift-and-stack."""

    frames: list[SpaceFrame]
    ref_frame: SpaceFrame
    aligned_cube: np.ndarray  # (N, H, W) float32 aligned raw frames
    template: np.ndarray  # (H, W) float32 static sky median template
    residual_cube: np.ndarray  # (N, H, W) float32 static-sky-subtracted residuals
    snr_cube: np.ndarray  # (N, H, W) float32 normalized SNR residuals
    noise_sigma: np.ndarray  # (N,) per-frame noise sigma in data units
    dt_hours: np.ndarray  # (N,) elapsed time relative to first frame in hours
    shifts_yx: list[tuple[float, float]]


def _compute_wcs_shift_to_ref(frame: SpaceFrame, ref: SpaceFrame) -> tuple[float, float]:
    """Compute (dy, dx) shift needed to align `frame` onto `ref`'s pixel grid."""
    cy, cx = ref.data.shape[0] / 2.0, ref.data.shape[1] / 2.0
    try:
        ra_c, dec_c = ref.pixel_to_sky(cx, cy)
        x_in_frame, y_in_frame = frame.sky_to_pixel(ra_c, dec_c)
        dx = cx - x_in_frame
        dy = cy - y_in_frame
        if abs(dx) < ref.data.shape[1] * 0.4 and abs(dy) < ref.data.shape[0] * 0.4:
            return (float(dy), float(dx))
    except Exception:
        pass
    return (0.0, 0.0)


def preprocess_sequence(frames: list[SpaceFrame]) -> PreprocessedSequence:
    """Sort by epoch, mask bad DQ pixels, align onto reference frame, and subtract static sky.

    Stationary stars and galaxies vanish in the median template subtraction, while
    moving Solar System bodies remain cleanly visible in each residual frame.
    """
    if len(frames) < 2:
        raise ValueError("At least 2 exposures are required for moving-object preprocessing.")

    ordered = sorted(frames, key=lambda f: f.epoch_mjd)
    ref = ordered[0]
    h, w = ref.data.shape
    n = len(ordered)

    aligned = np.empty((n, h, w), dtype=np.float32)
    valid_masks = np.ones((n, h, w), dtype=bool)
    shifts_yx: list[tuple[float, float]] = []

    for i, fr in enumerate(ordered):
        arr = fr.data.astype(np.float32, copy=True)
        # Replace non-finite or DQ-flagged pixels with local frame median before shifting
        bad = ~np.isfinite(arr)
        if fr.dq is not None and fr.dq.shape == arr.shape:
            bad |= fr.dq != 0
        # Real JWST MIRI full-frame images (1024x1032) include coronagraphic masks at x < 340
        if "MIRI" in fr.instrument.upper() and arr.shape == (1024, 1032):
            bad[:, :340] = True
            bad[:16, :] = True
            bad[-16:, :] = True
            bad[:, -16:] = True
        med_val = float(np.nanmedian(arr[~bad])) if np.any(~bad) else 0.0
        arr[bad] = med_val

        # Crop/pad defensively if shapes differ slightly
        if arr.shape != (h, w):
            canvas = np.full((h, w), med_val, dtype=np.float32)
            ch, cw = min(h, arr.shape[0]), min(w, arr.shape[1])
            canvas[:ch, :cw] = arr[:ch, :cw]
            arr = canvas
            mask_canvas = np.zeros((h, w), dtype=bool)
            mask_canvas[:ch, :cw] = ~bad[:ch, :cw]
            good_mask = mask_canvas
        else:
            good_mask = ~bad

        dy, dx = (0.0, 0.0) if i == 0 else _compute_wcs_shift_to_ref(fr, ref)
        shifts_yx.append((dy, dx))

        if abs(dy) > 1e-3 or abs(dx) > 1e-3:
            shifted = ndi_shift(arr, shift=(dy, dx), order=3, mode="constant", cval=med_val)
            shifted_mask = ndi_shift(
                good_mask.astype(np.float32), shift=(dy, dx), order=0, mode="constant", cval=0.0
            ) > 0.5
        else:
            shifted = arr
            shifted_mask = good_mask

        # Subtract scalar sky pedestal so multi-epoch background levels match
        sky_bg = float(np.median(shifted[shifted_mask])) if np.any(shifted_mask) else 0.0
        aligned[i] = shifted - sky_bg
        valid_masks[i] = shifted_mask

    # Robust static-sky template via per-pixel median across frames
    masked_aligned = np.where(valid_masks, aligned, np.nan)
    with np.errstate(all="ignore"):
        template = np.nanmedian(masked_aligned, axis=0).astype(np.float32)
    template = np.where(np.isfinite(template), template, 0.0)

    # Mask cores + wings of bright stationary stars (>10 sigma in static template)
    from scipy.ndimage import binary_dilation

    tpl_sigma = float(mad_std(template)) if template.size > 16 else 1.0
    static_star_mask = template > (10.0 * max(tpl_sigma, 1e-9))
    if np.any(static_star_mask):
        static_star_mask = binary_dilation(static_star_mask, iterations=3)

    residual = np.where(
        valid_masks & (~static_star_mask[None, :, :]),
        aligned - template[None, :, :],
        0.0,
    ).astype(np.float32)

    # Normalize each residual frame to SNR using robust MAD standard deviation
    snr = np.zeros_like(residual, dtype=np.float32)
    sigmas = np.zeros(n, dtype=np.float32)
    for i in range(n):
        vals = residual[i][valid_masks[i]]
        sigma = float(mad_std(vals)) if vals.size > 16 else 1.0
        if sigma <= 1e-12:
            sigma = float(np.std(vals)) if vals.size > 16 else 1.0
        if sigma <= 1e-12:
            sigma = 1.0
        sigmas[i] = sigma
        snr[i] = residual[i] / sigma

    t0 = ordered[0].epoch_mjd
    dt_hours = np.array([(fr.epoch_mjd - t0) * 24.0 for fr in ordered], dtype=np.float64)

    return PreprocessedSequence(
        frames=ordered,
        ref_frame=ref,
        aligned_cube=aligned,
        template=template,
        residual_cube=residual,
        snr_cube=snr,
        noise_sigma=sigmas,
        dt_hours=dt_hours,
        shifts_yx=shifts_yx,
    )
