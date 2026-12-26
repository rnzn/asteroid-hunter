"""Synthetic injection-recovery tests for JWST MIRI (FITS) shift-and-stack & Roman WFI (ASDF/gwcs)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from asteroid_hunter.config import Settings
from asteroid_hunter.imaging.detectors import (
    DifferenceTrackletDetector,
    ShiftAndStackDetector,
)
from asteroid_hunter.imaging.frames import load_space_frame
from asteroid_hunter.imaging.preprocess import preprocess_sequence
from asteroid_hunter.imaging.synthetic import (
    generate_synthetic_jwst_miri_sequence,
    generate_synthetic_roman_wfi_sequence,
)
from asteroid_hunter.pipeline import run_image_detection
from asteroid_hunter.storage.catalog import CatalogStore


def test_jwst_miri_shift_and_stack_recovers_faint_decameter_neo(tmp_path: Path) -> None:
    fits_paths, truth = generate_synthetic_jwst_miri_sequence(
        tmp_path / "jwst_miri",
        n_frames=10,
        size=128,
        asteroid_diameter_m=85.0,
        vx_px_hr=14.0,
        vy_px_hr=-6.0,
    )
    frames = [load_space_frame(p) for p in fits_paths]
    seq = preprocess_sequence(frames)

    detector = ShiftAndStackDetector(snr_threshold=5.5, min_half_snr=2.3, backend="numpy")
    vx_grid = np.arange(4.0, 24.0, 1.0)
    vy_grid = np.arange(-14.0, 4.0, 1.0)
    hits = detector.detect(
        seq,
        vx_grid_px_hr=vx_grid,
        vy_grid_px_hr=vy_grid,
        cutouts_dir=tmp_path / "cutouts",
        id_prefix="jwst_test",
    )

    assert len(hits) >= 1
    top = hits[0]
    pos_err = math.hypot(top.x0_px - truth.x0_px, top.y0_px - truth.y0_px)
    vel_err = math.hypot(top.vx_px_hr - truth.vx_px_hr, top.vy_px_hr - truth.vy_px_hr)

    assert top.snr_stacked >= 6.0
    assert top.half_stack_consistent is True
    assert pos_err < 2.0, f"Position error too large: {pos_err:.2f} px"
    assert vel_err < 2.5, f"Velocity error too large: {vel_err:.2f} px/hr"
    assert len(top.cutout_paths) >= 3

    # Verify full end-to-end Track 2 pipeline recovers NEATM diameter within ~25%
    settings = Settings(data_dir=tmp_path / "data")
    with CatalogStore(settings.db_path) as store:
        cands = run_image_detection(
            fits_paths,
            settings,
            store,
            method="shift_stack",
            xmatch=False,
            vx_range_px_hr=(4.0, 24.0),
            vy_range_px_hr=(-14.0, 4.0),
            id_prefix="jwst_e2e",
        )
    assert len(cands) >= 1
    assert cands[0].size_method == "NEATM"
    assert cands[0].diam_nom_m is not None
    assert 60.0 <= cands[0].diam_nom_m <= 115.0


def test_roman_wfi_asdf_gwcs_difference_linker_recovers_fast_neo(tmp_path: Path) -> None:
    asdf_paths, truth = generate_synthetic_roman_wfi_sequence(
        tmp_path / "roman_wfi",
        n_frames=5,
        size=160,
        vx_px_hr=36.0,
        vy_px_hr=18.0,
    )
    frames = [load_space_frame(p) for p in asdf_paths]
    assert frames[0].mission == "SYNTHETIC_ROMAN"
    assert frames[0].filter_name == "F146"

    seq = preprocess_sequence(frames)
    detector = DifferenceTrackletDetector(single_frame_snr=4.5, min_detections=3)
    hits = detector.detect(seq, cutouts_dir=tmp_path / "roman_cutouts", id_prefix="roman_test")

    assert len(hits) >= 1
    top = hits[0]
    pos_err = math.hypot(top.x0_px - truth.x0_px, top.y0_px - truth.y0_px)
    vel_err = math.hypot(top.vx_px_hr - truth.vx_px_hr, top.vy_px_hr - truth.vy_px_hr)

    assert pos_err < 1.5, f"Roman ASDF position error too large: {pos_err:.2f} px"
    assert vel_err < 2.5, f"Roman ASDF velocity error too large: {vel_err:.2f} px/hr"
    assert top.total_rate_arcsec_hr > 3.0
    assert len(top.cutout_paths) >= 3
