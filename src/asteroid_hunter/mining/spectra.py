"""Real 1D asteroid reflectance spectroscopy (MIT SMASS/MITHNEOS + JWST x1d) and diagnostic band fitting."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from asteroid_hunter.config import Settings

SMASS_BASE_URL = "http://smass.mit.edu/"
SMASS_CATALOG_URL = "http://smass.mit.edu/catalog.php"


@dataclass
class SpectralAnalysis:
    """Quantitative 1D reflectance diagnostics for composition verification."""

    designation: str
    instrument: str
    source_url: str
    wavelength_um: list[float]
    reflectance: list[float]
    wl_min_um: float
    wl_max_um: float
    slope_pct_per_um: float | None
    band_07um_depth_pct: float | None  # 0.7 um hydrated phyllosilicate band
    band_1um_depth_pct: float | None  # 0.9-1.05 um olivine/pyroxene Band I
    band_2um_depth_pct: float | None  # 1.85-2.05 um pyroxene Band II
    band_3um_depth_pct: float | None  # 2.8-3.1 um OH/H2O hydration band (JWST/IRTF L-band)
    spectral_verdict: str


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _measure_band_depth(
    wl: np.ndarray,
    refl: np.ndarray,
    left_win: tuple[float, float],
    band_win: tuple[float, float],
    right_win: tuple[float, float],
) -> float | None:
    """Measure absorption band depth (%) relative to linear continuum connecting left & right shoulders."""
    m_l = (wl >= left_win[0]) & (wl <= left_win[1])
    m_b = (wl >= band_win[0]) & (wl <= band_win[1])
    m_r = (wl >= right_win[0]) & (wl <= right_win[1])
    if np.count_nonzero(m_l) < 2 or np.count_nonzero(m_b) < 2 or np.count_nonzero(m_r) < 2:
        return None
    wl_l, r_l = float(np.median(wl[m_l])), float(np.median(refl[m_l]))
    wl_r, r_r = float(np.median(wl[m_r])), float(np.median(refl[m_r]))
    if wl_r <= wl_l or r_l <= 0 or r_r <= 0:
        return None

    # Use 20th percentile in the band core to resist single-channel noise spikes
    wl_b = wl[m_b]
    r_b = refl[m_b]
    cont_b = r_l + (r_r - r_l) * (wl_b - wl_l) / (wl_r - wl_l)
    valid = cont_b > 0.05
    if np.count_nonzero(valid) < 2:
        return None
    ratios = r_b[valid] / cont_b[valid]
    depth = (1.0 - float(np.percentile(ratios, 20))) * 100.0
    return round(max(-15.0, min(85.0, depth)), 2)


def analyze_reflectance_spectrum(
    designation: str,
    wavelength_um: list[float] | np.ndarray,
    reflectance: list[float] | np.ndarray,
    *,
    instrument: str = "IRTF/SpeX",
    source_url: str = "",
    max_points: int = 110,
) -> SpectralAnalysis | None:
    """Clean, normalize, fit diagnostic absorption bands (0.7/1/2/3 um), and summarize a 1D spectrum."""
    wl = np.asarray(wavelength_um, dtype=np.float64)
    rf = np.asarray(reflectance, dtype=np.float64)
    mask = np.isfinite(wl) & np.isfinite(rf) & (wl >= 0.35) & (wl <= 6.0) & (rf > 0.05) & (rf < 5.0)
    wl, rf = wl[mask], rf[mask]
    if wl.size < 12:
        return None

    order = np.argsort(wl)
    wl, rf = wl[order], rf[order]

    # Normalize reflectance to 1.0 around 1.25 um (NIR) or 0.55 um (visible)
    ref_mask = (wl >= 1.20) & (wl <= 1.32)
    if np.count_nonzero(ref_mask) < 2:
        ref_mask = (wl >= 0.53) & (wl <= 0.58)
    norm_val = float(np.median(rf[ref_mask])) if np.count_nonzero(ref_mask) >= 2 else float(np.median(rf))
    if norm_val <= 0:
        return None
    rf = rf / norm_val

    # Remove extreme telluric / outlier spikes (> 5 MAD from local median)
    med_all = float(np.median(rf))
    mad = float(np.median(np.abs(rf - med_all))) + 1e-4
    inlier = np.abs(rf - med_all) <= max(0.8, 6.0 * 1.4826 * mad)
    wl, rf = wl[inlier], rf[inlier]
    if wl.size < 10:
        return None

    # Measure spectral continuum slope (%/um)
    slope_mask = (wl >= 0.85) & (wl <= 2.25)
    if np.count_nonzero(slope_mask) < 6:
        slope_mask = (wl >= 0.48) & (wl <= 0.90)
    slope_pct: float | None = None
    if np.count_nonzero(slope_mask) >= 5:
        coeffs = np.polyfit(wl[slope_mask], rf[slope_mask], 1)
        slope_pct = round(float(coeffs[0]) * 100.0, 1)

    # Diagnostic absorption band depths (%)
    b07 = _measure_band_depth(wl, rf, (0.54, 0.61), (0.66, 0.74), (0.81, 0.89))
    b1 = _measure_band_depth(wl, rf, (0.76, 0.86), (0.90, 1.08), (1.30, 1.55))
    b2 = _measure_band_depth(wl, rf, (1.48, 1.65), (1.82, 2.08), (2.25, 2.42))
    b3 = _measure_band_depth(wl, rf, (2.45, 2.65), (2.75, 3.12), (3.40, 3.65))

    # Interpretive physical verdict (note: 1.85-2.0 um ground SpeX data can carry ~4-6% telluric H2O residuals,
    # so require strong Band I >= 6.0% or paired Band I >= 4.0% + Band II >= 8.0% to declare stony silicate)
    if b3 is not None and b3 >= 4.0:
        verdict = f"3.0 μm OH/H2O hydration band detected ({b3:.1f}% depth — bound water confirmed)"
    elif b07 is not None and b07 >= 2.5 and (b1 is None or b1 < 5.0):
        verdict = f"0.7 μm phyllosilicate band detected ({b07:.1f}% depth — hydrated carbonaceous)"
    elif b1 is not None and b1 >= 6.0:
        b2_txt = f", Band II {b2:.1f}%" if b2 is not None else ""
        verdict = f"Strong 1 μm silicate absorption (Band I {b1:.1f}%{b2_txt} — stony olivine/pyroxene)"
    elif b1 is not None and b1 >= 4.0 and (slope_pct is not None and slope_pct > 5.0):
        verdict = f"Red continuum (+{slope_pct:.1f}%/μm) with subtle 0.9 μm pyroxene dip ({b1:.1f}% — metal-silicate M/Xk)"
    elif b1 is None or b1 < 4.5:
        if slope_pct is not None and slope_pct >= 12.0:
            verdict = f"Featureless red continuum (+{slope_pct:.1f}%/μm — classic metallic M/X)"
        elif slope_pct is not None and slope_pct <= -1.5:
            verdict = f"Featureless blue-sloped continuum ({slope_pct:.1f}%/μm — B-type carbonaceous)"
        else:
            sl_txt = f"{slope_pct:+.1f}%/μm" if slope_pct is not None else "flat"
            verdict = f"Flat featureless continuum ({sl_txt} — carbonaceous C/B/P or neutral X)"
    else:
        verdict = f"Moderate Band I ({b1 or 0:.1f}%, slope {slope_pct or 0:+.1f}%/μm)"

    # Downsample cleanly for storage & inline SVG rendering
    if wl.size > max_points:
        idx = np.linspace(0, wl.size - 1, max_points).astype(int)
        wl_out = [round(float(x), 4) for x in wl[idx]]
        rf_out = [round(float(y), 4) for y in rf[idx]]
    else:
        wl_out = [round(float(x), 4) for x in wl]
        rf_out = [round(float(y), 4) for y in rf]

    return SpectralAnalysis(
        designation=designation,
        instrument=instrument,
        source_url=source_url,
        wavelength_um=wl_out,
        reflectance=rf_out,
        wl_min_um=round(float(wl[0]), 3),
        wl_max_um=round(float(wl[-1]), 3),
        slope_pct_per_um=slope_pct,
        band_07um_depth_pct=b07,
        band_1um_depth_pct=b1,
        band_2um_depth_pct=b2,
        band_3um_depth_pct=b3,
        spectral_verdict=verdict,
    )


def parse_smass_txt(text: str) -> tuple[list[float], list[float]]:
    """Parse standard 2-, 3-, or 4-column ASCII reflectance spectrum from MIT SMASS / MITHNEOS."""
    wls: list[float] = []
    rfs: list[float] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "!", ";")):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        try:
            w = float(parts[0])
            r = float(parts[1])
            if 0.35 <= w <= 6.0 and 0.05 < r < 5.0:
                wls.append(w)
                rfs.append(r)
        except ValueError:
            continue
    return wls, rfs


class SMASSCatalogClient:
    """Indexes and fetches real 1D visible + IRTF SpeX NIR spectra from MIT SMASS / MITHNEOS."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.cache_index_path = self.settings.cache_dir / "smass_catalog_index.json"
        self._index: dict[str, list[str]] | None = None

    def load_index(self, force_refresh: bool = False) -> dict[str, list[str]]:
        if self._index is not None and not force_refresh:
            return self._index

        if self.cache_index_path.exists() and not force_refresh:
            try:
                self._index = json.loads(self.cache_index_path.read_text(encoding="utf-8"))
                return self._index
            except Exception:
                pass

        index: dict[str, list[str]] = {}
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                resp = client.get(SMASS_CATALOG_URL)
                resp.raise_for_status()
                html = resp.text
        except Exception:
            self._index = {}
            return self._index

        links = re.findall(r"href=[\"\'](data/[^\"\']+\.txt)[\"\']", html)
        for rel in links:
            if "readme" in rel.lower():
                continue
            fname = Path(rel).name.lower()
            # Numbered asteroid pattern: a006178.sp42.txt -> key "6178"
            m_num = re.match(r"^a(\d{6})", fname)
            if m_num:
                key = str(int(m_num.group(1)))
                index.setdefault(key, []).append(rel)
                continue
            # Unnumbered provisional pattern: au2000co101.sp... or au1999rq36...
            m_prov = re.match(r"^au([a-z0-9]+)\.", fname)
            if m_prov:
                key = _norm_key(m_prov.group(1))
                index.setdefault(key, []).append(rel)

        try:
            self.cache_index_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_index_path.write_text(json.dumps(index), encoding="utf-8")
        except Exception:
            pass
        self._index = index
        return index

    def _pick_best_urls(self, urls: list[str]) -> list[str]:
        """Prefer combined vis+IR (visir), then IRTF SpeX NIR (spex/sp*), then SMASS visible."""
        def _rank(u: str) -> tuple[int, str]:
            low = u.lower()
            if "visir" in low:
                return (0, u)
            if "data/spex/sp" in low and "subm" not in low:
                return (1, u)
            if "data/spex/" in low:
                return (2, u)
            if "smass" in low and "spfit" not in low:
                return (3, u)
            return (4, u)

        ranked = sorted(dict.fromkeys(urls), key=_rank)
        # Keep the single best NIR/visir spectrum (and optionally best visible if first is NIR-only)
        chosen = [ranked[0]]
        if "spex" in ranked[0].lower():
            for u in ranked[1:]:
                if "smass" in u.lower() and "spfit" not in u.lower():
                    chosen.append(u)
                    break
        return chosen

    def fetch_best_spectrum(
        self, designation: str, provisional: str | None = None
    ) -> SpectralAnalysis | None:
        """Download and analyze the best available MIT SMASS / MITHNEOS 1D spectrum for one asteroid."""
        idx = self.load_index()
        candidates: list[str] = []
        clean_des = designation.strip()
        if clean_des in idx:
            candidates.extend(idx[clean_des])
        nk = _norm_key(clean_des)
        if nk in idx and nk != clean_des:
            candidates.extend(idx[nk])
        if provisional:
            pk = _norm_key(provisional)
            if pk in idx:
                candidates.extend(idx[pk])
        if not candidates:
            return None

        chosen_rels = self._pick_best_urls(candidates)
        all_wls: list[float] = []
        all_rfs: list[float] = []
        primary_url = SMASS_BASE_URL + chosen_rels[0].lstrip("/")
        inst_parts: list[str] = []

        # Fetch up to 2 complementary spectra (e.g., SMASS visible + IRTF SpeX NIR) and stitch at ~0.85 um
        fetched_segments: list[tuple[str, list[float], list[float]]] = []
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            for rel in chosen_rels[:2]:
                url = SMASS_BASE_URL + rel.lstrip("/")
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        continue
                    wls, rfs = parse_smass_txt(resp.text)
                    if len(wls) >= 12:
                        fetched_segments.append((rel, wls, rfs))
                except Exception:
                    continue

        if not fetched_segments:
            return None

        if len(fetched_segments) == 1:
            rel, all_wls, all_rfs = fetched_segments[0]
            inst = "MIT-Hawaii IRTF/SpeX (MITHNEOS)" if "spex" in rel.lower() else "MIT SMASS Visible/NIR"
            return analyze_reflectance_spectrum(
                designation, all_wls, all_rfs, instrument=inst, source_url=primary_url
            )

        # Stitch NIR + Visible cleanly across their 0.82-0.90 um overlap
        (rel_a, wl_a, rf_a), (rel_b, wl_b, rf_b) = fetched_segments[0], fetched_segments[1]
        arr_wa, arr_ra = np.asarray(wl_a), np.asarray(rf_a)
        arr_wb, arr_rb = np.asarray(wl_b), np.asarray(rf_b)
        ov_a = (arr_wa >= 0.80) & (arr_wa <= 0.92)
        ov_b = (arr_wb >= 0.80) & (arr_wb <= 0.92)
        if np.count_nonzero(ov_a) >= 2 and np.count_nonzero(ov_b) >= 2:
            scale = float(np.median(arr_ra[ov_a])) / max(1e-6, float(np.median(arr_rb[ov_b])))
            # Keep non-overlapping visible (< 0.84 um) + full NIR
            vis_keep = arr_wb < 0.84
            all_wls = np.concatenate([arr_wb[vis_keep], arr_wa]).tolist()
            all_rfs = np.concatenate([arr_rb[vis_keep] * scale, arr_ra]).tolist()
            inst_parts = ["MIT SMASS Visible + IRTF/SpeX NIR"]
        else:
            all_wls, all_rfs = wl_a, rf_a
            inst_parts = ["MIT-Hawaii IRTF/SpeX (MITHNEOS)" if "spex" in rel_a.lower() else "MIT SMASS"]

        return analyze_reflectance_spectrum(
            designation,
            all_wls,
            all_rfs,
            instrument=inst_parts[0],
            source_url=primary_url,
        )
