"""Credible asteroid composition classification, planetary radar disambiguation, and PGM/water assay estimation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum


class ResourceTier(str, Enum):
    WATER_VOLATILES = "WATER_VOLATILES"  # C/B/Ch/Cgh/D/P hydrated carbonaceous (propellant depots)
    METALS_PGM = "METALS_PGM"  # Verified M-type / radar-metallic / moderate-albedo Xk (Fe/Ni/Co/PGMs)
    SILICATE_ISRU = "SILICATE_ISRU"  # S/Q/V/L/K/E stony (bulk shielding + magnetic Fe-Ni grains)
    NEEDS_RECON = "NEEDS_RECON"  # Accessible, but lacks credible composition data


# Carbonaceous classes rich in hydrated phyllosilicates / volatiles
HYDRATED_CLASSES = {"CH", "CGH"}  # Explicit 0.7 um phyllosilicate hydration band!
CARBONACEOUS_CLASSES = {"C", "CB", "CG", "CH", "CGH", "B", "D", "P", "F", "G", "T"}
METALLIC_EXPLICIT_CLASSES = {"M"}
X_COMPLEX_CLASSES = {"X", "XC", "XK", "XE", "EMP"}
SILICATE_CLASSES = {"S", "SA", "SQ", "SR", "SV", "SW", "SK", "SL", "Q", "V", "A", "K", "L", "LD", "O", "R", "E"}


@dataclass
class CompositionAssessment:
    """Credibility-weighted composition, planetary radar check, and mining resource profile."""

    tax_class: str  # Normalized primary taxonomic label (or "UNCHARACTERIZED")
    resource_tier: ResourceTier
    composition_confidence: float  # 0-100: strength of independent physical measurements
    resource_value_score: float  # 0-100: balanced intrinsic resource attractiveness
    metal_value_score: float  # 0-100: dedicated Fe-Ni-Co & PGM ore attractiveness
    water_value_score: float  # 0-100: dedicated bound-water / propellant depot attractiveness
    estimated_density_kg_m3: float
    water_mass_frac_pct: float  # Estimated recoverable bound water (wt%)
    metal_mass_frac_pct: float  # Estimated metallic Fe-Ni-Co phase (wt%)
    pgm_ppm_nom: float  # Nominal bulk platinum-group metals grade (Pt+Pd+Ir+Rh+Ru+Os, ppm)
    pgm_ppm_low: float  # Conservative lower-bound PGM grade (ppm)
    pgm_ppm_high: float  # Optimistic upper-bound PGM grade (ppm)
    radar_metal_confirmed: bool  # True when radar albedo >= 0.28 (or >=0.38) with low CPR <= 0.35
    total_mass_tonnes: float | None
    est_water_tonnes: float | None
    est_metal_tonnes: float | None
    est_nickel_tonnes: float | None
    est_cobalt_tonnes: float | None
    est_pgm_tonnes: float | None
    spin_feasibility: str  # "BENIGN", "FAST_MONOLITH", "SLOW_TUMBLER", "UNKNOWN"
    evidence_summary: str
    caveats: list[str] = field(default_factory=list)


def _normalize_tax(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\([^)]*\)", "", raw).strip().split("/")[0].split(":")[0].strip()
    if not cleaned or cleaned.lower() in {"null", "none", "unknown", "u"}:
        return None
    return cleaned


def compute_radar_albedo(radar_oc_m2: float | None, diameter_m: float | None) -> float | None:
    """Compute planetary radar albedo sigma_hat_OC = OC / (pi/4 * D^2) when both are measured."""
    if radar_oc_m2 is None or diameter_m is None or radar_oc_m2 <= 0 or diameter_m <= 0:
        return None
    area_m2 = (math.pi / 4.0) * (diameter_m**2)
    alb = radar_oc_m2 / area_m2
    if not (0.005 <= alb <= 1.25):
        return None
    return round(alb, 3)


def assess_composition(
    *,
    tax_class: str | None = None,
    albedo_pv: float | None = None,
    diameter_m: float | None = None,
    density_kg_m3: float | None = None,
    rot_period_hr: float | None = None,
    radar_albedo: float | None = None,
    radar_cpr: float | None = None,
    has_jwst_spectrum: bool = False,
    n_literature_refs: int = 0,
    orbit_condition_code: int | None = None,
) -> CompositionAssessment:
    """Classify an asteroid's mining resource tier, radar metal status, and PGM/water assays.

    Explicitly separates what is *measured* from what is *inferred*:
    - Planetary radar albedo (sigma_hat_OC) + circular polarization ratio (mu_c / CPR) cleanly
      separates metallic M-cores (high sigma_hat_OC >= 0.28, low mu_c <= 0.35) from high-albedo
      E-type enstatites (high mu_c >= 0.55 via coherent backscatter, e.g. 3103 Eger).
    - Optical albedo p_V disambiguates X-complex into P (<0.085), M-candidate (0.085-0.30), E (>0.30).
    - Meteorite-calibrated PGM grades (ppm) reflect iron meteorite & chondrite geochemistry.
    """
    norm_tax = _normalize_tax(tax_class)
    tax_up = norm_tax.upper() if norm_tax else ""
    caveats: list[str] = []
    evidence_bits: list[str] = []

    # Radar diagnostic flags
    high_cpr_enstatite = radar_cpr is not None and radar_cpr >= 0.55
    cpr_allows_metal = radar_cpr is None or radar_cpr <= 0.35
    radar_metal_confirmed = False

    # 1. Determine Resource Tier + material fractions + meteorite-calibrated PGM grade (ppm)
    tier = ResourceTier.NEEDS_RECON
    water_pct = 0.0
    metal_pct = 0.0
    pgm_nom, pgm_lo, pgm_hi = 0.0, 0.0, 0.0
    est_rho = density_kg_m3 if (density_kg_m3 and density_kg_m3 > 200) else 2000.0
    val_score = 20.0
    metal_score_val = 15.0
    water_score_val = 15.0
    resolved_label = norm_tax or "UNCHARACTERIZED"

    # Strong planetary radar override: high radar albedo + low CPR confirms metal on M/X-complex or untyped bodies
    # (Explicit S-types with olivine/pyroxene bands can show high apparent sigma_hat_OC ~ 0.35-0.45 when elongated/broadside)
    if (
        radar_albedo is not None
        and radar_albedo >= 0.38
        and cpr_allows_metal
        and tax_up not in CARBONACEOUS_CLASSES
        and tax_up not in SILICATE_CLASSES
    ):
        tier = ResourceTier.METALS_PGM
        radar_metal_confirmed = True
        base_lbl = norm_tax or "Radar-M"
        resolved_label = f"{base_lbl} (Radar-Confirmed Metal)"
        water_pct, metal_pct = 0.1, 80.0
        pgm_nom, pgm_lo, pgm_hi = 18.0, 5.0, 38.0
        est_rho = density_kg_m3 or 5000.0
        val_score = 96.0
        metal_score_val = 98.0
        water_score_val = 8.0
        evidence_bits.append(
            f"Radar-confirmed metallic surface (radar albedo {radar_albedo:.2f}"
            + (f", CPR={radar_cpr:.2f})" if radar_cpr is not None else ")")
        )
    elif tax_up in HYDRATED_CLASSES:
        tier = ResourceTier.WATER_VOLATILES
        water_pct, metal_pct = 9.0, 1.0
        pgm_nom, pgm_lo, pgm_hi = 0.4, 0.1, 1.0
        est_rho = density_kg_m3 or 1400.0
        val_score = 96.0
        water_score_val = 98.0
        metal_score_val = 10.0
        evidence_bits.append(f"Hydrated carbonaceous {norm_tax} (0.7um phyllosilicate band)")
    elif tax_up in CARBONACEOUS_CLASSES:
        tier = ResourceTier.WATER_VOLATILES
        water_pct = 6.0 if tax_up in {"C", "B", "CB", "CG", "G", "F"} else 3.5
        metal_pct = 1.0
        pgm_nom, pgm_lo, pgm_hi = 0.4, 0.1, 1.0
        est_rho = density_kg_m3 or 1450.0
        val_score = 88.0 if tax_up in {"C", "B", "CB", "CG", "G"} else 76.0
        water_score_val = 90.0 if tax_up in {"C", "B", "CB", "CG", "G"} else 76.0
        metal_score_val = 10.0
        evidence_bits.append(f"Carbonaceous {norm_tax}-type spectrum")
        if albedo_pv is not None and albedo_pv > 0.16:
            caveats.append(f"Albedo p_V={albedo_pv:.2f} is unusually bright for C-complex; verify spectrum.")
    elif tax_up in METALLIC_EXPLICIT_CLASSES:
        if high_cpr_enstatite:
            tier = ResourceTier.SILICATE_ISRU
            resolved_label = f"{norm_tax} (E-enstatite via CPR={radar_cpr:.2f})"
            water_pct, metal_pct = 0.1, 8.0
            pgm_nom, pgm_lo, pgm_hi = 1.0, 0.2, 3.0
            est_rho = density_kg_m3 or 2900.0
            val_score, metal_score_val, water_score_val = 50.0, 28.0, 6.0
            evidence_bits.append(f"High radar CPR={radar_cpr:.2f} rules out metallic core -> E-type enstatite")
        else:
            tier = ResourceTier.METALS_PGM
            water_pct, metal_pct = 0.1, 75.0
            pgm_nom, pgm_lo, pgm_hi = 16.0, 5.0, 35.0
            est_rho = density_kg_m3 or 4800.0
            val_score = 94.0
            metal_score_val = 94.0
            water_score_val = 8.0
            if radar_albedo is not None and radar_albedo >= 0.28 and cpr_allows_metal:
                radar_metal_confirmed = True
                metal_score_val = 98.0
                val_score = 96.0
                resolved_label = "M (Radar-Confirmed Metal)"
                evidence_bits.append(f"Explicit M-type confirmed by high radar albedo ({radar_albedo:.2f})")
            else:
                evidence_bits.append("Explicit metallic M-type literature consensus")
                if radar_albedo is not None and radar_albedo <= 0.18:
                    caveats.append(
                        f"Low radar albedo ({radar_albedo:.2f}) argues against a pure iron core; may be porous metal-silicate or hydrated M."
                    )
                elif radar_albedo is None and density_kg_m3 is None:
                    caveats.append("M-type taxonomy benefits from radar albedo or bulk density to quantify metal vs. silicate fraction.")
    elif tax_up in X_COMPLEX_CLASSES:
        # Planetary-science disambiguation: radar CPR & albedo first, then optical geometric albedo p_V
        if high_cpr_enstatite:
            tier = ResourceTier.SILICATE_ISRU
            resolved_label = f"{norm_tax} (E-enstatite, CPR={radar_cpr:.2f})"
            water_pct, metal_pct = 0.1, 6.0
            pgm_nom, pgm_lo, pgm_hi = 0.8, 0.2, 2.5
            est_rho = density_kg_m3 or 2900.0
            val_score, metal_score_val, water_score_val = 48.0, 24.0, 6.0
            evidence_bits.append(f"{norm_tax}-type with high radar CPR={radar_cpr:.2f} (coherent backscatter -> E-enstatite)")
        elif radar_albedo is not None and radar_albedo >= 0.28 and cpr_allows_metal:
            tier = ResourceTier.METALS_PGM
            radar_metal_confirmed = True
            resolved_label = f"{norm_tax} (Radar-Confirmed Metal)"
            water_pct, metal_pct = 0.2, 70.0
            pgm_nom, pgm_lo, pgm_hi = 15.0, 4.0, 32.0
            est_rho = density_kg_m3 or 4500.0
            val_score, metal_score_val, water_score_val = 93.0, 95.0, 8.0
            evidence_bits.append(f"{norm_tax}-type confirmed metallic by radar albedo ({radar_albedo:.2f})")
        elif albedo_pv is not None:
            if albedo_pv < 0.085 or (tax_up == "XC" and albedo_pv <= 0.14):
                tier = ResourceTier.WATER_VOLATILES
                resolved_label = f"{norm_tax} (P/C-carbonaceous, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 4.0, 2.0
                pgm_nom, pgm_lo, pgm_hi = 0.5, 0.1, 1.2
                est_rho = density_kg_m3 or 1500.0
                val_score, water_score_val, metal_score_val = 78.0, 78.0, 14.0
                evidence_bits.append(f"Dark {norm_tax}-type (p_V={albedo_pv:.2f} -> carbonaceous P/C-type)")
            elif 0.085 <= albedo_pv <= 0.30:
                tier = ResourceTier.METALS_PGM
                resolved_label = f"{norm_tax} (M-candidate, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 0.2, 55.0
                pgm_nom, pgm_lo, pgm_hi = 10.0, 2.0, 25.0
                est_rho = density_kg_m3 or 3800.0
                val_score, metal_score_val, water_score_val = 84.0, 82.0, 8.0
                evidence_bits.append(f"Moderate-albedo {norm_tax}-type (p_V={albedo_pv:.2f} -> M-type candidate)")
                if radar_albedo is not None and radar_albedo <= 0.18:
                    caveats.append(
                        f"Measured radar albedo ({radar_albedo:.2f}) is low for solid metal; may be enstatite chondrite or high-porosity regolith."
                    )
                    metal_score_val = 58.0
                elif radar_albedo is None and density_kg_m3 is None:
                    caveats.append("Moderate-albedo X-type requires radar albedo or bulk density to rule out enstatite chondrite.")
            else:
                tier = ResourceTier.SILICATE_ISRU
                resolved_label = f"{norm_tax} (E-enstatite, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 0.1, 5.0
                pgm_nom, pgm_lo, pgm_hi = 0.8, 0.2, 2.0
                est_rho = density_kg_m3 or 2900.0
                val_score, metal_score_val, water_score_val = 48.0, 22.0, 6.0
                evidence_bits.append(f"High-albedo {norm_tax}-type (p_V={albedo_pv:.2f} -> enstatite E-type)")
        else:
            tier = ResourceTier.NEEDS_RECON
            resolved_label = f"{norm_tax} (albedo-ambiguous)"
            water_pct, metal_pct = 1.5, 20.0
            pgm_nom, pgm_lo, pgm_hi = 3.0, 0.5, 15.0
            val_score, metal_score_val, water_score_val = 52.0, 44.0, 28.0
            evidence_bits.append(f"{norm_tax}-complex spectrum without albedo")
            caveats.append("Bare X-complex cannot distinguish dark carbonaceous P-type from metallic M-type without albedo or radar.")
    elif tax_up in SILICATE_CLASSES:
        tier = ResourceTier.SILICATE_ISRU
        water_pct = 0.3
        # Ordinary chondrites (S/Sq/Q/K) contain ~8-18 wt% free metallic Fe-Ni grains with ~2 ppm PGMs
        metal_pct = 14.0 if tax_up in {"S", "SQ", "Q", "SR", "SK", "K"} else 8.0
        pgm_nom, pgm_lo, pgm_hi = (2.2, 1.0, 4.5) if metal_pct >= 12.0 else (1.0, 0.3, 2.5)
        est_rho = density_kg_m3 or 2700.0
        val_score = 50.0
        metal_score_val = 44.0 if metal_pct >= 12.0 else 28.0
        water_score_val = 10.0
        evidence_bits.append(f"Silicate {norm_tax}-type (ordinary chondrite: ~{metal_pct:.0f}% free Fe-Ni metal grains)")
    elif albedo_pv is not None:
        if albedo_pv <= 0.085:
            tier = ResourceTier.WATER_VOLATILES
            resolved_label = f"Dark-Albedo Prior (p_V={albedo_pv:.2f})"
            water_pct, metal_pct = 4.5, 1.0
            pgm_nom, pgm_lo, pgm_hi = 0.4, 0.1, 1.0
            est_rho = density_kg_m3 or 1500.0
            val_score, water_score_val, metal_score_val = 68.0, 68.0, 10.0
            evidence_bits.append(f"Low geometric albedo p_V={albedo_pv:.2f} (carbonaceous prior)")
            caveats.append("Inferred from albedo alone; precursor NIR spectroscopy needed to confirm hydration.")
        else:
            tier = ResourceTier.SILICATE_ISRU
            resolved_label = f"Mod/Bright-Albedo Prior (p_V={albedo_pv:.2f})"
            water_pct, metal_pct = 0.3, 12.0
            pgm_nom, pgm_lo, pgm_hi = 1.8, 0.5, 4.0
            est_rho = density_kg_m3 or 2600.0
            val_score, metal_score_val, water_score_val = 42.0, 36.0, 8.0
            evidence_bits.append(f"Moderate/high albedo p_V={albedo_pv:.2f} (stony/possible M prior)")
            caveats.append("No reflectance spectrum recorded yet; precursor spectroscopy + radar required.")
    else:
        caveats.append("No measured taxonomy, albedo, or radar data — precursor reconnaissance required before mining commitment.")

    # 2. Composition Credibility Score (0-100): measures strength of independent evidence
    conf = 0.0
    if norm_tax:
        conf += 35.0
        if tax_up in HYDRATED_CLASSES:
            conf += 10.0
    if albedo_pv is not None:
        conf += 20.0
        evidence_bits.append(f"albedo p_V={albedo_pv:.3f}")
    if density_kg_m3 is not None:
        conf += 18.0
        evidence_bits.append(f"density={density_kg_m3:.0f} kg/m3")
    if radar_albedo is not None:
        conf += 24.0 if radar_metal_confirmed else 18.0
        evidence_bits.append(
            f"radar albedo={radar_albedo:.2f}" + (f", CPR={radar_cpr:.2f}" if radar_cpr is not None else "")
        )
    elif radar_cpr is not None:
        conf += 10.0
        evidence_bits.append(f"radar CPR={radar_cpr:.2f}")
    if has_jwst_spectrum:
        conf += 20.0
        evidence_bits.append("public JWST archive spectrum")
    if n_literature_refs >= 2:
        conf += 8.0
    elif n_literature_refs == 1:
        conf += 4.0
    if orbit_condition_code is not None and orbit_condition_code <= 1:
        conf += 5.0
    elif orbit_condition_code is not None and orbit_condition_code >= 5:
        conf -= 8.0
        caveats.append(f"Uncertain orbit (condition code {orbit_condition_code}); follow-up astrometry needed.")

    # Penalize un-disambiguated bare X-complex
    if tier == ResourceTier.NEEDS_RECON and tax_up in X_COMPLEX_CLASSES:
        conf = min(conf, 40.0)
    conf = round(max(0.0, min(100.0, conf)), 1)

    # 3. Mass & Resource Tonnage Estimates (bound water, Fe-Ni metal, Nickel, Cobalt, PGMs)
    total_mass_t = est_water_t = est_metal_t = est_ni_t = est_co_t = est_pgm_t = None
    if diameter_m is not None and diameter_m > 0:
        vol_m3 = (math.pi / 6.0) * (diameter_m**3)
        total_mass_t = round((vol_m3 * est_rho) / 1000.0, 1)
        est_water_t = round(total_mass_t * (water_pct / 100.0), 1)
        est_metal_t = round(total_mass_t * (metal_pct / 100.0), 1)
        # Iron meteorite metal phase averages ~8% Ni and ~0.5% Co
        est_ni_t = round(est_metal_t * 0.08, 1)
        est_co_t = round(est_metal_t * 0.005, 1)
        # pgm_nom is bulk ppm (grams per tonne = 1e-6 tonnes per tonne)
        est_pgm_t = round(total_mass_t * (pgm_nom * 1e-6), 2)

    # 4. Spin & Structural Feasibility
    if rot_period_hr is None or rot_period_hr <= 0:
        spin_status = "UNKNOWN"
    elif rot_period_hr < 2.2:
        spin_status = "FAST_MONOLITH"
        caveats.append(
            f"Fast rotator (P={rot_period_hr:.2f} hr < 2.2 hr spin barrier): likely coherent monolith with challenging proximity ops."
        )
    elif rot_period_hr > 48.0:
        spin_status = "SLOW_TUMBLER"
    else:
        spin_status = "BENIGN"

    return CompositionAssessment(
        tax_class=resolved_label,
        resource_tier=tier,
        composition_confidence=conf,
        resource_value_score=round(val_score, 1),
        metal_value_score=round(metal_score_val, 1),
        water_value_score=round(water_score_val, 1),
        estimated_density_kg_m3=round(est_rho, 1),
        water_mass_frac_pct=water_pct,
        metal_mass_frac_pct=metal_pct,
        pgm_ppm_nom=pgm_nom,
        pgm_ppm_low=pgm_lo,
        pgm_ppm_high=pgm_hi,
        radar_metal_confirmed=radar_metal_confirmed,
        total_mass_tonnes=total_mass_t,
        est_water_tonnes=est_water_t,
        est_metal_tonnes=est_metal_t,
        est_nickel_tonnes=est_ni_t,
        est_cobalt_tonnes=est_co_t,
        est_pgm_tonnes=est_pgm_t,
        spin_feasibility=spin_status,
        evidence_summary="; ".join(evidence_bits) if evidence_bits else "No spectroscopic, radar, or albedo measurements",
        caveats=caveats,
    )
