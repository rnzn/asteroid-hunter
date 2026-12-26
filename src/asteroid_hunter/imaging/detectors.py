"""Moving-object detectors: DifferenceTrackletDetector and CPU/GPU ShiftAndStackDetector."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, shift as ndi_shift

from asteroid_hunter.imaging.preprocess import PreprocessedSequence


@dataclass
class DetectedTracklet:
    """A moving-object candidate recovered from a sequence of calibrated space frames."""

    tracklet_id: str
    method: str  # "DIFF_LINK" or "SHIFT_STACK"
    x0_px: float
    y0_px: float
    vx_px_hr: float
    vy_px_hr: float
    ra0_deg: float
    dec0_deg: float
    dra_arcsec_hr: float
    ddec_arcsec_hr: float
    total_rate_arcsec_hr: float
    snr_stacked: float
    half_stack_consistent: bool
    n_obs: int
    arc_hours: float
    flux_jy: float | None = None
    epoch_positions: list[dict[str, Any]] = field(default_factory=list)
    cutout_paths: list[str] = field(default_factory=list)


def _aperture_flux_sum(img: np.ndarray, cx: float, cy: float, radius_px: float = 3.0) -> float:
    h, w = img.shape
    x0 = max(0, int(math.floor(cx - radius_px - 1)))
    x1 = min(w, int(math.ceil(cx + radius_px + 2)))
    y0 = max(0, int(math.floor(cy - radius_px - 1)))
    y1 = min(h, int(math.ceil(cy + radius_px + 2)))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius_px**2
    if not np.any(mask):
        return 0.0
    return float(np.sum(img[y0:y1, x0:x1][mask]))


def _to_grayscale_png(arr: np.ndarray, dest: Path, size: int = 128) -> str:
    """Save a 2D astronomical stamp using robust arcsinh/percentile stretching."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        norm = np.zeros_like(arr, dtype=np.uint8)
    else:
        lo, hi = np.percentile(finite, [5, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        stretched = np.arcsinh(scaled * 8.0) / np.arcsinh(8.0)
        norm = (stretched * 255.0).astype(np.uint8)
    # Flip vertically so North/up matches standard astronomical convention
    img = Image.fromarray(np.flipud(norm), mode="L").resize((size, size), Image.Resampling.NEAREST)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return str(dest)


def save_tracklet_cutouts(
    seq: PreprocessedSequence,
    tracklet: DetectedTracklet,
    out_dir: Path,
    *,
    half_box: int = 20,
) -> list[str]:
    """Generate blinkable per-epoch residual stamps, static template stamp, and shifted stack stamp."""
    h, w = seq.ref_frame.data.shape
    n = len(seq.frames)
    paths: list[str] = []
    tdir = out_dir / tracklet.tracklet_id
    tdir.mkdir(parents=True, exist_ok=True)

    # Mid-epoch position for fixed-frame blink box
    t_mid = 0.5 * float(seq.dt_hours[-1])
    cx_mid = tracklet.x0_px + tracklet.vx_px_hr * t_mid
    cy_mid = tracklet.y0_px + tracklet.vy_px_hr * t_mid

    x0 = max(0, int(round(cx_mid)) - half_box)
    x1 = min(w, int(round(cx_mid)) + half_box + 1)
    y0 = max(0, int(round(cy_mid)) - half_box)
    y1 = min(h, int(round(cy_mid)) + half_box + 1)

    # Save static template cutout
    tpl_path = _to_grayscale_png(seq.template[y0:y1, x0:x1], tdir / "template.png")
    paths.append(tpl_path)

    # Save shifted-and-stacked residual cutout centered on predicted track
    stack_stamps = []
    for i in range(n):
        xi = tracklet.x0_px + tracklet.vx_px_hr * float(seq.dt_hours[i])
        yi = tracklet.y0_px + tracklet.vy_px_hr * float(seq.dt_hours[i])
        # Extract centered box around (xi, yi) for stack
        sx0 = max(0, int(round(xi)) - half_box)
        sx1 = min(w, int(round(xi)) + half_box + 1)
        sy0 = max(0, int(round(yi)) - half_box)
        sy1 = min(h, int(round(yi)) + half_box + 1)
        patch = np.zeros((2 * half_box + 1, 2 * half_box + 1), dtype=np.float32)
        ph, pw = sy1 - sy0, sx1 - sx0
        if ph > 0 and pw > 0:
            patch[:ph, :pw] = seq.snr_cube[i, sy0:sy1, sx0:sx1]
        stack_stamps.append(patch)

        # Also save fixed-sky blink frame (up to 6 frames for lightweight HTML embedding)
        if i < 6:
            ep_path = _to_grayscale_png(
                seq.snr_cube[i, y0:y1, x0:x1], tdir / f"epoch_{i:02d}.png"
            )
            paths.append(ep_path)

    stacked_patch = np.mean(stack_stamps, axis=0) * math.sqrt(n)
    stack_path = _to_grayscale_png(stacked_patch, tdir / "stacked.png")
    paths.insert(0, stack_path)
    return paths


def _build_tracklet_from_vector(
    seq: PreprocessedSequence,
    *,
    tracklet_id: str,
    method: str,
    x0: float,
    y0: float,
    vx_px_hr: float,
    vy_px_hr: float,
    snr_stacked: float,
    half_consistent: bool,
    cutouts_dir: Path | None = None,
) -> DetectedTracklet:
    ref = seq.ref_frame
    n = len(seq.frames)
    arc_hours = float(seq.dt_hours[-1] - seq.dt_hours[0])

    ra0, dec0 = ref.pixel_to_sky(x0, y0)
    t_end = max(arc_hours, 1e-4)
    x_end = x0 + vx_px_hr * t_end
    y_end = y0 + vy_px_hr * t_end
    ra1, dec1 = ref.pixel_to_sky(x_end, y_end)

    # Handle RA wraparound across 0/360 deg
    dra_deg = ((ra1 - ra0 + 180.0) % 360.0) - 180.0
    dra_arcsec_hr = (dra_deg * math.cos(math.radians(dec0)) * 3600.0) / t_end
    ddec_arcsec_hr = ((dec1 - dec0) * 3600.0) / t_end
    total_rate = math.hypot(dra_arcsec_hr, ddec_arcsec_hr)

    # Measure mean aperture flux across epochs and convert to Jy
    fluxes_jy = []
    epoch_positions = []
    for i, fr in enumerate(seq.frames):
        xi = x0 + vx_px_hr * float(seq.dt_hours[i])
        yi = y0 + vy_px_hr * float(seq.dt_hours[i])
        rai, deci = ref.pixel_to_sky(xi, yi)
        ap_sum = _aperture_flux_sum(seq.residual_cube[i], xi, yi, radius_px=3.0)
        fjy = fr.aperture_sum_to_jy(ap_sum)
        if fjy is not None and fjy > 0:
            fluxes_jy.append(fjy)
        epoch_positions.append(
            {
                "frame_ref": fr.frame_ref,
                "epoch_mjd": round(fr.epoch_mjd, 6),
                "x_px": round(xi, 3),
                "y_px": round(yi, 3),
                "ra_deg": round(rai, 6),
                "dec_deg": round(deci, 6),
                "flux_jy": round(fjy, 8) if fjy is not None else None,
            }
        )

    med_flux_jy = float(np.median(fluxes_jy)) if fluxes_jy else None

    trk = DetectedTracklet(
        tracklet_id=tracklet_id,
        method=method,
        x0_px=round(x0, 3),
        y0_px=round(y0, 3),
        vx_px_hr=round(vx_px_hr, 4),
        vy_px_hr=round(vy_px_hr, 4),
        ra0_deg=round(ra0, 6),
        dec0_deg=round(dec0, 6),
        dra_arcsec_hr=round(dra_arcsec_hr, 3),
        ddec_arcsec_hr=round(ddec_arcsec_hr, 3),
        total_rate_arcsec_hr=round(total_rate, 3),
        snr_stacked=round(snr_stacked, 2),
        half_stack_consistent=half_consistent,
        n_obs=n,
        arc_hours=round(arc_hours, 4),
        flux_jy=round(med_flux_jy, 8) if med_flux_jy is not None else None,
        epoch_positions=epoch_positions,
    )
    if cutouts_dir is not None:
        trk.cutout_paths = save_tracklet_cutouts(seq, trk, cutouts_dir)
    return trk


class DifferenceTrackletDetector:
    """Fast multi-dither difference-image source detector + linear tracklet linker.

    Ideal for bright/fast NEO streaks and multi-dither Roman WFI or JWST exposures on CPU.
    """

    def __init__(
        self,
        *,
        single_frame_snr: float = 4.5,
        psf_sigma_px: float = 1.2,
        min_detections: int = 3,
        min_rate_px_hr: float = 1.5,
        max_rate_px_hr: float = 1200.0,
        link_tol_px: float = 2.5,
    ) -> None:
        self.single_frame_snr = single_frame_snr
        self.psf_sigma_px = psf_sigma_px
        self.min_detections = min_detections
        self.min_rate_px_hr = min_rate_px_hr
        self.max_rate_px_hr = max_rate_px_hr
        self.link_tol_px = link_tol_px

    def _find_peaks(self, snr_img: np.ndarray) -> list[tuple[float, float, float]]:
        from astropy.stats import mad_std

        # Matched Gaussian filter boosts point-source SNR and suppresses 1-pixel cosmic rays
        smoothed = gaussian_filter(snr_img, sigma=self.psf_sigma_px)
        # Empirical noise normalization handles correlated pixel noise from subpixel resampling
        nz = smoothed[np.abs(smoothed) > 1e-9]
        mf_sigma = float(mad_std(nz)) if nz.size > 64 else 1.0
        mf_snr = smoothed / max(mf_sigma, 1e-9)

        local_max = maximum_filter(mf_snr, size=7) == mf_snr
        mask = local_max & (mf_snr >= self.single_frame_snr)
        ys, xs = np.nonzero(mask)
        peaks: list[tuple[float, float, float]] = []
        h, w = snr_img.shape
        for y, x in zip(ys, xs):
            if y < 3 or y >= h - 3 or x < 3 or x >= w - 3:
                continue
            # Sub-pixel intensity-weighted centroid in 5x5 patch
            patch = np.maximum(snr_img[y - 2 : y + 3, x - 2 : x + 3], 0.0)
            total = float(np.sum(patch))
            if total <= 0:
                continue
            yy, xx = np.mgrid[y - 2 : y + 3, x - 2 : x + 3]
            cx = float(np.sum(xx * patch) / total)
            cy = float(np.sum(yy * patch) / total)
            # Reject single-pixel cosmic ray spikes (real JWST/Roman PSFs have peak/sum ~0.08-0.25)
            if float(np.max(patch)) / total > 0.35 and self.psf_sigma_px >= 0.8:
                continue
            peaks.append((cx, cy, float(mf_snr[y, x])))
        peaks.sort(key=lambda p: p[2], reverse=True)
        return peaks[:40]

    def detect(
        self,
        seq: PreprocessedSequence,
        *,
        cutouts_dir: Path | None = None,
        id_prefix: str = "diff",
    ) -> list[DetectedTracklet]:
        n = len(seq.frames)
        if n < self.min_detections:
            return []

        per_frame_peaks = [self._find_peaks(seq.snr_cube[i]) for i in range(n)]
        candidates: list[tuple[float, float, float, float, float, int]] = []

        # Form tracklet hypotheses from pairs of epochs (0, last) and (0, mid)
        anchor_pairs = [(0, n - 1)]
        if n >= 4:
            anchor_pairs.append((0, n // 2))
            anchor_pairs.append((1, n - 1))

        for i0, i1 in anchor_pairs:
            dt = float(seq.dt_hours[i1] - seq.dt_hours[i0])
            if dt <= 1e-6:
                continue
            for x0, y0, _ in per_frame_peaks[i0]:
                for x1, y1, _ in per_frame_peaks[i1]:
                    vx = (x1 - x0) / dt
                    vy = (y1 - y0) / dt
                    speed = math.hypot(vx, vy)
                    if not (self.min_rate_px_hr <= speed <= self.max_rate_px_hr):
                        continue

                    # Refit origin to t = dt_hours[0] = 0
                    x_start = x0 - vx * float(seq.dt_hours[i0])
                    y_start = y0 - vy * float(seq.dt_hours[i0])

                    matched_t = []
                    matched_x = []
                    matched_y = []
                    snr_sq = 0.0
                    for k in range(n):
                        px = x_start + vx * float(seq.dt_hours[k])
                        py = y_start + vy * float(seq.dt_hours[k])
                        best_d = self.link_tol_px
                        best_p = None
                        for cand_x, cand_y, cand_snr in per_frame_peaks[k]:
                            d = math.hypot(cand_x - px, cand_y - py)
                            if d <= best_d:
                                best_d = d
                                best_p = (cand_x, cand_y, cand_snr)
                        if best_p is not None:
                            matched_t.append(float(seq.dt_hours[k]))
                            matched_x.append(best_p[0])
                            matched_y.append(best_p[1])
                            snr_sq += best_p[2] ** 2

                    if len(matched_t) >= self.min_detections:
                        # Linear least-squares refinement
                        t_arr = np.array(matched_t)
                        slope_x, int_x = np.polyfit(t_arr, matched_x, 1)
                        slope_y, int_y = np.polyfit(t_arr, matched_y, 1)
                        candidates.append(
                            (
                                float(int_x),
                                float(int_y),
                                float(slope_x),
                                float(slope_y),
                                math.sqrt(snr_sq),
                                len(matched_t),
                            )
                        )

        # Deduplicate close tracklets by keeping highest SNR
        candidates.sort(key=lambda c: c[4], reverse=True)
        unique: list[tuple[float, float, float, float, float, int]] = []
        for cand in candidates:
            is_dup = any(
                math.hypot(cand[0] - u[0], cand[1] - u[1]) < 4.0
                and math.hypot(cand[2] - u[2], cand[3] - u[3]) < 5.0
                for u in unique
            )
            if not is_dup:
                unique.append(cand)

        tracklets: list[DetectedTracklet] = []
        for idx, (x0, y0, vx, vy, snr_tot, _n_matched) in enumerate(unique):
            tracklets.append(
                _build_tracklet_from_vector(
                    seq,
                    tracklet_id=f"{id_prefix}_{idx:03d}",
                    method="DIFF_LINK",
                    x0=x0,
                    y0=y0,
                    vx_px_hr=vx,
                    vy_px_hr=vy,
                    snr_stacked=snr_tot,
                    half_consistent=True,
                    cutouts_dir=cutouts_dir,
                )
            )
        return tracklets


class ShiftAndStackDetector:
    """Synthetic tracking (shift-and-stack) detector for faint sub-threshold decameter asteroids.

    Searches a 2D pixel-velocity grid (vx, vy) using either:
    - PyTorch GPU/MPS backend (when `torch` is installed and CUDA/MPS is available), or
    - Vectorized NumPy backend (fast tiled CPU execution).

    Applies split-half temporal consistency verification (first half vs second half of frames)
    to suppress single-frame cosmic rays, persistence, and unmasked hot pixels.
    """

    def __init__(
        self,
        *,
        snr_threshold: float = 6.5,
        psf_sigma_px: float = 1.2,
        min_half_snr: float = 3.0,
        backend: str = "auto",
        max_candidates: int = 10,
    ) -> None:
        self.snr_threshold = snr_threshold
        self.psf_sigma_px = psf_sigma_px
        self.min_half_snr = min_half_snr
        self.backend = backend
        self.max_candidates = max_candidates

    def _resolve_backend(self) -> tuple[str, Any]:
        if self.backend in ("auto", "torch"):
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    return "torch", torch.device("cuda")
                if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    return "torch", torch.device("mps")
                if self.backend == "torch":
                    return "torch", torch.device("cpu")
            except ImportError:
                pass
        return "numpy", None

    def _shift_stack_numpy(
        self, mf_cube: np.ndarray, dt_hours: np.ndarray, vx: float, vy: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Shift each frame by (-vy*dt, -vx*dt) and return (full_snr, first_half_snr, second_half_snr)."""
        n, h, w = mf_cube.shape
        shifted = np.empty_like(mf_cube)
        for i in range(n):
            dy = -vy * float(dt_hours[i])
            dx = -vx * float(dt_hours[i])
            # Integer roll + edge zeroing is ~20x faster than spline interpolation on CPU
            # and accurate to <=0.5 px (well inside PSF FWHM ~2.8 px)
            iy = int(round(dy))
            ix = int(round(dx))
            frame = mf_cube[i]
            out = np.zeros_like(frame)
            src_y0 = max(0, -iy)
            src_y1 = min(h, h - iy)
            src_x0 = max(0, -ix)
            src_x1 = min(w, w - ix)
            dst_y0 = max(0, iy)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = max(0, ix)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            if src_y1 > src_y0 and src_x1 > src_x0:
                out[dst_y0:dst_y1, dst_x0:dst_x1] = frame[src_y0:src_y1, src_x0:src_x1]
            shifted[i] = out

        mid = n // 2
        # Clip extreme single-frame cosmic-ray spikes (>6 sigma) before stacking
        clipped = np.clip(shifted, -5.0, 6.0)
        full = np.sum(clipped, axis=0) / math.sqrt(n)
        half1 = np.sum(clipped[:mid], axis=0) / math.sqrt(max(1, mid))
        half2 = np.sum(clipped[mid:], axis=0) / math.sqrt(max(1, n - mid))
        return full, half1, half2

    def _shift_stack_torch(
        self, mf_tensor: Any, dt_hours: np.ndarray, vx: float, vy: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch  # type: ignore

        n, h, w = mf_tensor.shape
        shifted = torch.zeros_like(mf_tensor)
        for i in range(n):
            iy = int(round(-vy * float(dt_hours[i])))
            ix = int(round(-vx * float(dt_hours[i])))
            src_y0 = max(0, -iy)
            src_y1 = min(h, h - iy)
            src_x0 = max(0, -ix)
            src_x1 = min(w, w - ix)
            dst_y0 = max(0, iy)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = max(0, ix)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            if src_y1 > src_y0 and src_x1 > src_x0:
                shifted[i, dst_y0:dst_y1, dst_x0:dst_x1] = mf_tensor[
                    i, src_y0:src_y1, src_x0:src_x1
                ]

        mid = n // 2
        clipped = torch.clamp(shifted, -5.0, 6.0)
        full = (torch.sum(clipped, dim=0) / math.sqrt(n)).detach().cpu().numpy()
        half1 = (torch.sum(clipped[:mid], dim=0) / math.sqrt(max(1, mid))).detach().cpu().numpy()
        half2 = (
            torch.sum(clipped[mid:], dim=0) / math.sqrt(max(1, n - mid))
        ).detach().cpu().numpy()
        return full, half1, half2

    def detect(
        self,
        seq: PreprocessedSequence,
        *,
        vx_grid_px_hr: np.ndarray | None = None,
        vy_grid_px_hr: np.ndarray | None = None,
        min_speed_px_hr: float = 2.0,
        cutouts_dir: Path | None = None,
        id_prefix: str = "sstack",
    ) -> list[DetectedTracklet]:
        """Run blind synthetic tracking across (vx, vy) velocity grid and return vetted detections."""
        n, h, w = seq.snr_cube.shape
        if n < 4:
            return []

        arc_hr = max(float(seq.dt_hours[-1]), 1e-4)
        # Default velocity step ensures <= 1.2 px smear over full arc
        default_step = max(1.0, 1.2 / arc_hr)
        if vx_grid_px_hr is None:
            vx_grid_px_hr = np.arange(-25.0, 25.0 + default_step * 0.5, default_step)
        if vy_grid_px_hr is None:
            vy_grid_px_hr = np.arange(-25.0, 25.0 + default_step * 0.5, default_step)

        # Pre-apply PSF matched filter with empirical noise normalization per frame
        from astropy.stats import mad_std

        mf_cube = np.empty_like(seq.snr_cube, dtype=np.float32)
        for i in range(n):
            sm = gaussian_filter(seq.snr_cube[i], sigma=self.psf_sigma_px)
            nz = sm[np.abs(sm) > 1e-9]
            mf_sigma = float(mad_std(nz)) if nz.size > 64 else 1.0
            mf_cube[i] = sm / max(mf_sigma, 1e-9)

        backend_name, device = self._resolve_backend()
        mf_tensor = None
        if backend_name == "torch":
            import torch  # type: ignore

            mf_tensor = torch.from_numpy(mf_cube).to(device)

        raw_hits: list[tuple[float, float, float, float, float, bool]] = []
        margin = 4

        for vy in vy_grid_px_hr:
            for vx in vx_grid_px_hr:
                if math.hypot(float(vx), float(vy)) < min_speed_px_hr:
                    continue
                if backend_name == "torch" and mf_tensor is not None:
                    full, half1, half2 = self._shift_stack_torch(
                        mf_tensor, seq.dt_hours, float(vx), float(vy)
                    )
                else:
                    full, half1, half2 = self._shift_stack_numpy(
                        mf_cube, seq.dt_hours, float(vx), float(vy)
                    )

                peak_val = float(np.max(full[margin : h - margin, margin : w - margin]))
                if peak_val < self.snr_threshold:
                    continue

                local_max = maximum_filter(full, size=9) == full
                ys, xs = np.nonzero(local_max & (full >= self.snr_threshold))
                for y, x in zip(ys, xs):
                    if y < margin or y >= h - margin or x < margin or x >= w - margin:
                        continue
                    # Split-half consistency check eliminates single-frame cosmic rays!
                    h1_local = float(np.max(half1[y - 1 : y + 2, x - 1 : x + 2]))
                    h2_local = float(np.max(half2[y - 1 : y + 2, x - 1 : x + 2]))
                    consistent = (h1_local >= self.min_half_snr) and (h2_local >= self.min_half_snr)
                    if not consistent:
                        continue

                    # Ensure trajectory remains inside detector over the arc
                    x_end = float(x) + float(vx) * arc_hr
                    y_end = float(y) + float(vy) * arc_hr
                    if not (2 <= x_end < w - 2 and 2 <= y_end < h - 2):
                        continue

                    raw_hits.append(
                        (float(x), float(y), float(vx), float(vy), float(full[y, x]), consistent)
                    )

        # Non-maximum suppression across (x, y, vx, vy)
        raw_hits.sort(key=lambda r: r[4], reverse=True)
        selected: list[tuple[float, float, float, float, float, bool]] = []
        for hit in raw_hits:
            if len(selected) >= self.max_candidates:
                break
            is_dup = any(
                math.hypot(hit[0] - s[0], hit[1] - s[1]) < 6.0
                and math.hypot(hit[2] - s[2], hit[3] - s[3]) < max(4.0, 2.5 * default_step)
                for s in selected
            )
            if not is_dup:
                selected.append(hit)

        # Sub-pixel centroid refinement on the winning shifted stacks
        results: list[DetectedTracklet] = []
        for idx, (x0, y0, vx, vy, snr_val, consistent) in enumerate(selected):
            # Fine spline shift stack for exact centroid & flux
            fine_stack = np.zeros((h, w), dtype=np.float32)
            for i in range(n):
                fine_stack += ndi_shift(
                    seq.snr_cube[i],
                    shift=(-vy * float(seq.dt_hours[i]), -vx * float(seq.dt_hours[i])),
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
            fine_stack /= math.sqrt(n)
            ix, iy = int(round(x0)), int(round(y0))
            patch = np.maximum(fine_stack[iy - 2 : iy + 3, ix - 2 : ix + 3], 0.0)
            tot = float(np.sum(patch))
            if tot > 0:
                yy, xx = np.mgrid[iy - 2 : iy + 3, ix - 2 : ix + 3]
                x0 = float(np.sum(xx * patch) / tot)
                y0 = float(np.sum(yy * patch) / tot)

            results.append(
                _build_tracklet_from_vector(
                    seq,
                    tracklet_id=f"{id_prefix}_{idx:03d}",
                    method="SHIFT_STACK",
                    x0=x0,
                    y0=y0,
                    vx_px_hr=vx,
                    vy_px_hr=vy,
                    snr_stacked=snr_val,
                    half_consistent=consistent,
                    cutouts_dir=cutouts_dir,
                )
            )
        return results
