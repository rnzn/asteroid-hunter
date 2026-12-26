"""Angular-rate NEO/MBA classification, impact-energy estimation, and city-killer priority scoring."""

from __future__ import annotations

import math

from asteroid_hunter.storage.schema import OrbitClass

EARTH_ESCAPE_VEL_KM_S = 11.186
JOULES_PER_MEGATON_TNT = 4.184e15


def classify_angular_rate(
    total_rate_arcsec_hr: float | None,
    *,
    q_au: float | None = None,
    earth_moid_au: float | None = None,
    neo_score: float | None = None,
    pha_score: float | None = None,
    diam_nom_m: float | None = None,
) -> OrbitClass:
    """Classify a detection or catalog object into PHA / NEO / MBA / UNKNOWN.

    Uses orbital elements & JPL Scout scores when available, falling back to
    sky-plane angular motion (arcsec/hr):
    - Typical opposition Main-Belt asteroids move ~20-45 arcsec/hr (up to ~60 arcsec/hr
      for inner-belt Hungarias).
    - Objects moving faster than ~75 arcsec/hr (or >0.5 deg/day) are strong NEO candidates.
    """
    if pha_score is not None and pha_score >= 50:
        return OrbitClass.PHA_CANDIDATE
    if (
        earth_moid_au is not None
        and earth_moid_au <= 0.05
        and (diam_nom_m is None or diam_nom_m >= 100.0)
    ):
        return OrbitClass.PHA_CANDIDATE
    if q_au is not None and q_au < 1.3:
        return OrbitClass.NEO_CANDIDATE
    if neo_score is not None and neo_score >= 50:
        return OrbitClass.NEO_CANDIDATE

    if total_rate_arcsec_hr is not None:
        if total_rate_arcsec_hr >= 75.0:
            return OrbitClass.NEO_CANDIDATE
        if 5.0 <= total_rate_arcsec_hr < 75.0:
            return OrbitClass.MBA_CANDIDATE

    return OrbitClass.UNKNOWN


def estimate_impact_energy_mt(
    diameter_m: float | None,
    *,
    v_inf_km_s: float | None = None,
    density_kg_m3: float = 2600.0,
) -> float | None:
    """Estimate atmospheric/surface kinetic impact energy in megatons of TNT.

    Uses nominal stony asteroid density (2600 kg/m^3) and v_imp = sqrt(v_inf^2 + v_esc^2).
    If v_inf is unknown, assumes typical NEO encounter v_inf = 14.0 km/s (~17.9 km/s impact).
    """
    if diameter_m is None or diameter_m <= 0.0:
        return None
    v_inf = v_inf_km_s if (v_inf_km_s is not None and v_inf_km_s >= 0.0) else 14.0
    v_imp_m_s = math.sqrt(v_inf**2 + EARTH_ESCAPE_VEL_KM_S**2) * 1000.0
    volume_m3 = (math.pi / 6.0) * (diameter_m**3)
    mass_kg = density_kg_m3 * volume_m3
    energy_j = 0.5 * mass_kg * (v_imp_m_s**2)
    return round(energy_j / JOULES_PER_MEGATON_TNT, 3)


def compute_city_killer_score(
    *,
    diam_nom_m: float | None,
    orbit_class: OrbitClass | str,
    earth_moid_au: float | None = None,
    neo_score: float | None = None,
    pha_score: float | None = None,
    is_known: bool = False,
    arc_hours: float = 0.0,
    snr_stacked: float | None = None,
    half_stack_consistent: bool | None = None,
    min_band_m: float = 40.0,
    max_band_m: float = 300.0,
) -> float:
    """Compute a 0-100 planetary-defense priority score targeting the 40-300 m city-killer blind spot.

    Weight breakdown (max 100):
    - Size match to 40-300 m blind spot: up to 35 pts
    - Earth proximity / NEO / PHA likelihood: up to 35 pts
    - Discovery novelty & follow-up urgency: up to 20 pts
    - Detection quality / SNR & temporal consistency: up to 10 pts
    """
    score = 0.0
    oc = orbit_class.value if isinstance(orbit_class, OrbitClass) else str(orbit_class)

    # 1. Size match (0-35 pts): peak inside [40 m, 300 m], tapered outside
    if diam_nom_m is not None and diam_nom_m > 0:
        if min_band_m <= diam_nom_m <= max_band_m:
            # Peak around 140 m (NASA planetary defense mandate threshold)
            center_bonus = 5.0 * math.exp(-0.5 * ((math.log10(diam_nom_m / 140.0)) / 0.35) ** 2)
            score += 30.0 + center_bonus
        elif 20.0 <= diam_nom_m < min_band_m:
            score += 18.0 * (diam_nom_m - 15.0) / (min_band_m - 15.0)
        elif max_band_m < diam_nom_m <= 1000.0:
            score += 24.0
        elif diam_nom_m > 1000.0:
            score += 18.0  # Still hazardous, though largely already cataloged
        else:
            score += 6.0  # <20 m decameter (good for detector validation)
    else:
        score += 12.0  # Unknown size -> moderate prior

    # 2. Earth proximity / NEO / PHA hazard (0-35 pts)
    prox_pts = 0.0
    if earth_moid_au is not None:
        if earth_moid_au <= 0.01:
            prox_pts = 35.0
        elif earth_moid_au <= 0.05:
            prox_pts = 28.0 + 7.0 * (0.05 - earth_moid_au) / 0.04
        elif earth_moid_au <= 0.15:
            prox_pts = 18.0 + 10.0 * (0.15 - earth_moid_au) / 0.10
        elif earth_moid_au <= 0.30:
            prox_pts = 10.0
        else:
            prox_pts = 4.0
    else:
        if oc == OrbitClass.PHA_CANDIDATE.value:
            prox_pts = 32.0
        elif oc == OrbitClass.NEO_CANDIDATE.value:
            prox_pts = 24.0
        elif oc == OrbitClass.MBA_CANDIDATE.value:
            prox_pts = 6.0
        else:
            prox_pts = 10.0

    if pha_score is not None:
        prox_pts = max(prox_pts, 0.35 * min(100.0, pha_score))
    elif neo_score is not None and earth_moid_au is None:
        prox_pts = max(prox_pts, 0.25 * min(100.0, neo_score))
    score += min(35.0, prox_pts)

    # 3. Novelty & follow-up urgency (0-20 pts)
    if not is_known:
        # Uncataloged or unconfirmed NEOCP / orphan tracklet -> highest urgency
        if arc_hours <= 48.0:
            score += 20.0
        elif arc_hours <= 168.0:
            score += 16.0
        else:
            score += 12.0
    else:
        score += 5.0  # Known object (still tracked for close-approach / validation)

    # 4. Detection quality & temporal consistency (0-10 pts)
    if snr_stacked is not None:
        q_pts = min(10.0, max(0.0, (snr_stacked - 4.0) * 2.0))
        if half_stack_consistent is False:
            q_pts *= 0.25
        score += q_pts
    else:
        score += 7.0  # Catalog/broker multi-observation record

    return round(min(100.0, max(0.0, score)), 2)
