"""Credible asteroid composition classification, X-complex albedo disambiguation, and resource estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class ResourceTier(str, Enum):
    WATER_VOLATILES = "WATER_VOLATILES"  # C/B/Ch/Cgh/D/P hydrated carbonaceous (propellant depots)
    METALS_PGM = "METALS_PGM"  # Verified M-type / metallic Xk (Fe/Ni/Co/PGMs)
    SILICATE_ISRU = "SILICATE_ISRU"  # S/Q/V/L/K/E stony (construction/shielding regolith)
    NEEDS_RECON = "NEEDS_RECON"  # Accessible, but lacks credible composition data


# Carbonaceous classes rich in hydrated phyllosilicates / volatiles
HYDRATED_CLASSES = {"CH", "CGH"}  # Explicit 0.7 um phyllosilicate hydration band!
CARBONACEOUS_CLASSES = {"C", "CB", "CG", "CH", "CGH", "B", "D", "P", "F", "G", "T"}
METALLIC_EXPLICIT_CLASSES = {"M"}
X_COMPLEX_CLASSES = {"X", "XC", "XK", "XE", "EMP"}
SILICATE_CLASSES = {"S", "SA", "SQ", "SR", "SV", "SW", "Q", "V", "A", "K", "L", "LD", "O", "R", "E"}


@dataclass
class CompositionAssessment:
    """Credibility-weighted composition and mining resource profile for one asteroid."""

    tax_class: str  # Normalized primary taxonomic label (or "UNCHARACTERIZED")
    resource_tier: ResourceTier
    composition_confidence: float  # 0-100: how credible the composition evidence actually is
    resource_value_score: float  # 0-100: intrinsic resource attractiveness (water/metals)
    estimated_density_kg_m3: float
    water_mass_frac_pct: float  # Estimated recoverable bound water (wt%)
    metal_mass_frac_pct: float  # Estimated metallic Fe-Ni-Co + PGM-bearing phase (wt%)
    total_mass_tonnes: float | None
    est_water_tonnes: float | None
    est_metal_tonnes: float | None
    spin_feasibility: str  # "BENIGN", "FAST_MONOLITH", "SLOW_TUMBLER", "UNKNOWN"
    evidence_summary: str
    caveats: list[str] = field(default_factory=list)


def _normalize_tax(raw: str | None) -> str | None:
    if not raw:
        return None
    import re

    cleaned = re.sub(r"\([^)]*\)", "", raw).strip().split("/")[0].split(":")[0].strip()
    if not cleaned or cleaned.lower() in {"null", "none", "unknown", "u"}:
        return None
    return cleaned


def assess_composition(
    *,
    tax_class: str | None = None,
    albedo_pv: float | None = None,
    diameter_m: float | None = None,
    density_kg_m3: float | None = None,
    rot_period_hr: float | None = None,
    radar_albedo: float | None = None,
    has_jwst_spectrum: bool = False,
    n_literature_refs: int = 0,
    orbit_condition_code: int | None = None,
) -> CompositionAssessment:
    """Classify an asteroid's mining resource tier and quantify composition credibility (0-100).

    Explicitly separates what is *measured* from what is *inferred*, including:
    - Disambiguating the spectral X-complex using geometric albedo p_V (P vs M vs E).
    - Flagging uncharacterized low-delta-v NEOs honestly as NEEDS_RECON.
    """
    norm_tax = _normalize_tax(tax_class)
    tax_up = norm_tax.upper() if norm_tax else ""
    caveats: list[str] = []
    evidence_bits: list[str] = []

    # 1. Determine Resource Tier + material fractions
    tier = ResourceTier.NEEDS_RECON
    water_pct = 0.0
    metal_pct = 0.0
    est_rho = density_kg_m3 if (density_kg_m3 and density_kg_m3 > 200) else 2000.0
    val_score = 20.0
    resolved_label = norm_tax or "UNCHARACTERIZED"

    if tax_up in HYDRATED_CLASSES:
        tier = ResourceTier.WATER_VOLATILES
        water_pct = 9.0
        metal_pct = 1.0
        est_rho = density_kg_m3 or 1400.0
        val_score = 96.0
        evidence_bits.append(f"Hydrated carbonaceous {norm_tax} (0.7um phyllosilicate band)")
    elif tax_up in CARBONACEOUS_CLASSES:
        tier = ResourceTier.WATER_VOLATILES
        water_pct = 6.0 if tax_up in {"C", "B", "CB", "CG", "G", "F"} else 3.5
        metal_pct = 1.0
        est_rho = density_kg_m3 or 1450.0
        val_score = 88.0 if tax_up in {"C", "B", "CB", "CG", "G"} else 76.0
        evidence_bits.append(f"Carbonaceous {norm_tax}-type spectrum")
        if albedo_pv is not None and albedo_pv > 0.16:
            caveats.append(f"Albedo p_V={albedo_pv:.2f} is unusually bright for C-complex; verify spectrum.")
    elif tax_up in METALLIC_EXPLICIT_CLASSES:
        tier = ResourceTier.METALS_PGM
        water_pct = 0.1
        metal_pct = 75.0
        est_rho = density_kg_m3 or 4800.0
        val_score = 94.0
        evidence_bits.append("Explicit metallic M-type classification")
    elif tax_up in X_COMPLEX_CLASSES:
        # Critical planetary-science disambiguation: X-complex splits into P (dark), M (moderate), E (bright)
        if radar_albedo is not None and radar_albedo >= 0.30:
            tier = ResourceTier.METALS_PGM
            resolved_label = f"{norm_tax} (M-metallic via radar)"
            water_pct, metal_pct = 0.2, 70.0
            est_rho = density_kg_m3 or 4500.0
            val_score = 92.0
            evidence_bits.append(f"{norm_tax}-type with high radar albedo ({radar_albedo:.2f})")
        elif albedo_pv is not None:
            if albedo_pv < 0.085 or (tax_up == "XC" and albedo_pv <= 0.14):
                tier = ResourceTier.WATER_VOLATILES
                resolved_label = f"{norm_tax} (P/C-carbonaceous, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 4.0, 2.0
                est_rho = density_kg_m3 or 1500.0
                val_score = 78.0
                evidence_bits.append(f"Dark {norm_tax}-type (p_V={albedo_pv:.2f} -> carbonaceous P/C-type)")
            elif 0.085 <= albedo_pv <= 0.30:
                tier = ResourceTier.METALS_PGM
                resolved_label = f"{norm_tax} (M-candidate, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 0.2, 55.0
                est_rho = density_kg_m3 or 3800.0
                val_score = 84.0
                evidence_bits.append(f"Moderate-albedo {norm_tax}-type (p_V={albedo_pv:.2f} -> M-type candidate)")
                if radar_albedo is None and density_kg_m3 is None:
                    caveats.append("Moderate-albedo X-type requires radar albedo or bulk density to rule out enstatite chondrite.")
            else:
                tier = ResourceTier.SILICATE_ISRU
                resolved_label = f"{norm_tax} (E-enstatite, p_V={albedo_pv:.2f})"
                water_pct, metal_pct = 0.1, 5.0
                est_rho = density_kg_m3 or 2900.0
                val_score = 48.0
                evidence_bits.append(f"High-albedo {norm_tax}-type (p_V={albedo_pv:.2f} -> enstatite E-type)")
        else:
            tier = ResourceTier.NEEDS_RECON
            resolved_label = f"{norm_tax} (albedo-ambiguous)"
            water_pct, metal_pct = 1.5, 20.0
            val_score = 52.0
            evidence_bits.append(f"{norm_tax}-complex spectrum without albedo")
            caveats.append("Bare X-complex cannot distinguish dark carbonaceous P-type from metallic M-type without albedo or radar.")
    elif tax_up in SILICATE_CLASSES:
        tier = ResourceTier.SILICATE_ISRU
        water_pct = 0.3
        metal_pct = 12.0
        est_rho = density_kg_m3 or 2700.0
        val_score = 50.0
        evidence_bits.append(f"Silicate {norm_tax}-type (ordinary chondrite / stony)")
    elif albedo_pv is not None:
        # No spectral class, but thermal-IR/NEOWISE albedo gives a first-order prior
        if albedo_pv <= 0.09:
            tier = ResourceTier.WATER_VOLATILES
            resolved_label = f"Dark-Albedo Prior (p_V={albedo_pv:.2f})"
            water_pct, metal_pct = 4.5, 1.0
            est_rho = density_kg_m3 or 1500.0
            val_score = 68.0
            evidence_bits.append(f"Low geometric albedo p_V={albedo_pv:.2f} (carbonaceous prior)")
            caveats.append("Inferred from albedo alone; precursor NIR spectroscopy needed to confirm hydration.")
        else:
            tier = ResourceTier.SILICATE_ISRU
            resolved_label = f"Bright-Albedo Prior (p_V={albedo_pv:.2f})"
            water_pct, metal_pct = 0.3, 10.0
            est_rho = density_kg_m3 or 2600.0
            val_score = 42.0
            evidence_bits.append(f"Moderate/high albedo p_V={albedo_pv:.2f} (stony/M prior)")
            caveats.append("No reflectance spectrum recorded yet; precursor spectroscopy required.")
    else:
        caveats.append("No measured taxonomy, albedo, or radar data — precursor reconnaissance required before mining commitment.")

    # 2. Composition Credibility Score (0-100): measures strength of independent evidence
    conf = 0.0
    if norm_tax:
        conf += 35.0
        if tax_up in HYDRATED_CLASSES:
            conf += 10.0
    if albedo_pv is not None:
        conf += 22.0
        evidence_bits.append(f"albedo p_V={albedo_pv:.3f}")
    if density_kg_m3 is not None:
        conf += 18.0
        evidence_bits.append(f"density={density_kg_m3:.0f} kg/m3")
    if radar_albedo is not None:
        conf += 18.0
    if has_jwst_spectrum:
        conf += 20.0
        evidence_bits.append("public JWST NIRSpec archive spectrum")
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

    # 3. Mass & Resource Tonnage Estimates
    total_mass_t = est_water_t = est_metal_t = None
    if diameter_m is not None and diameter_m > 0:
        vol_m3 = (math.pi / 6.0) * (diameter_m**3)
        total_mass_t = round((vol_m3 * est_rho) / 1000.0, 1)
        est_water_t = round(total_mass_t * (water_pct / 100.0), 1)
        est_metal_t = round(total_mass_t * (metal_pct / 100.0), 1)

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
        estimated_density_kg_m3=round(est_rho, 1),
        water_mass_frac_pct=water_pct,
        metal_mass_frac_pct=metal_pct,
        total_mass_tonnes=total_mass_t,
        est_water_tonnes=est_water_t,
        est_metal_tonnes=est_metal_t,
        spin_feasibility=spin_status,
        evidence_summary="; ".join(evidence_bits) if evidence_bits else "No spectroscopic or albedo measurements",
        caveats=caveats,
    )
