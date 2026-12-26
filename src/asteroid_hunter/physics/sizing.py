"""Asteroid diameter estimation: optical/NIR H-magnitude albedo bounds + JWST MIRI NEATM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Physical constants (SI)
H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m / s
K_BOLTZMANN = 1.380649e-23  # J / K
SIGMA_SB = 5.670374419e-8  # W m^-2 K^-4
SOLAR_CONST_1AU = 1361.0  # W m^-2
AU_METERS = 1.495978707e11  # m
JY_TO_W_M2_HZ = 1.0e-26


@dataclass(frozen=True)
class DiameterEstimate:
    """Estimated asteroid diameter bounds (meters)."""

    min_m: float
    nom_m: float
    max_m: float
    method: str
    assumptions: str = ""


def diameter_from_h_mag(
    h_mag: float,
    *,
    p_v_dark: float = 0.04,
    p_v_nom: float = 0.14,
    p_v_bright: float = 0.25,
) -> DiameterEstimate:
    """Compute asteroid diameter bounds (in meters) from absolute magnitude H.

    Uses the standard relation D(km) = (1329 / sqrt(p_V)) * 10^(-0.2 * H).
    Darker albedo (p_V = 0.04) yields the upper diameter bound; brighter albedo
    (p_V = 0.25) yields the lower diameter bound.
    """
    scale = 1329.0 * (10.0 ** (-0.2 * h_mag)) * 1000.0  # meters
    d_min = scale / math.sqrt(p_v_bright)
    d_nom = scale / math.sqrt(p_v_nom)
    d_max = scale / math.sqrt(p_v_dark)
    return DiameterEstimate(
        min_m=round(d_min, 2),
        nom_m=round(d_nom, 2),
        max_m=round(d_max, 2),
        method="H_MAG_ALBEDO",
        assumptions=f"p_V in [{p_v_dark:.2f}, {p_v_nom:.2f}, {p_v_bright:.2f}]",
    )


def _planck_b_nu(wavelength_um: float, temp_k: np.ndarray) -> np.ndarray:
    """Planck spectral radiance B_nu(lambda, T) in W m^-2 Hz^-1 sr^-1."""
    lam_m = wavelength_um * 1.0e-6
    nu = C_LIGHT / lam_m
    out = np.zeros_like(temp_k, dtype=np.float64)
    pos = temp_k > 1.0
    if not np.any(pos):
        return out
    x = (H_PLANCK * nu) / (K_BOLTZMANN * temp_k[pos])
    # Clamp exponent to avoid overflow on cold nightside elements
    x = np.clip(x, 1e-8, 700.0)
    out[pos] = (2.0 * H_PLANCK * (nu**3) / (C_LIGHT**2)) / np.expm1(x)
    return out


def neatm_flux_jy(
    diameter_m: float,
    wavelength_um: float,
    r_helio_au: float,
    delta_obs_au: float,
    phase_angle_deg: float = 20.0,
    *,
    p_v: float = 0.14,
    slope_g: float = 0.15,
    eta: float = 1.0,
    emissivity: float = 0.9,
    n_grid: int = 48,
) -> float:
    """Predict thermal infrared flux density F_nu (Jy) under Harris (1998) NEATM.

    Integrates thermal emission across the visible sunlit hemisphere on a
    latitude/longitude spherical grid (phi, theta) as viewed from phase angle alpha.
    """
    alpha = math.radians(max(0.0, min(179.0, phase_angle_deg)))
    # Bond albedo A = q * p_V, phase integral q = 0.290 + 0.684 * G
    q_phase = 0.290 + 0.684 * slope_g
    bond_albedo = min(0.95, max(0.0, q_phase * p_v))

    # Sub-solar temperature T_ss
    t_ss = (
        ((1.0 - bond_albedo) * SOLAR_CONST_1AU)
        / (eta * emissivity * SIGMA_SB * (r_helio_au**2))
    ) ** 0.25

    # Spherical integration over observer-facing hemisphere:
    # lon phi in [-pi/2, +pi/2] relative to sub-observer point;
    # lat theta in [-pi/2, +pi/2]. Sub-solar point is at (lon=alpha, lat=0).
    phi = np.linspace(-math.pi / 2.0, math.pi / 2.0, n_grid)
    theta = np.linspace(-math.pi / 2.0, math.pi / 2.0, n_grid)
    dphi = phi[1] - phi[0]
    dtheta = theta[1] - theta[0]
    PHI, THETA = np.meshgrid(phi, theta)

    # Cosine of solar incidence angle (sunlit where > 0)
    cos_inc = np.cos(THETA) * np.cos(PHI - alpha)
    sunlit = cos_inc > 0.0
    temp = np.zeros_like(PHI)
    temp[sunlit] = t_ss * (cos_inc[sunlit] ** 0.25)

    # Projected area element toward observer: R^2 * cos^2(theta) * cos(phi) dphi dtheta
    # Since cos(phi) >= 0 and cos(theta) >= 0 on the observer hemisphere:
    b_nu = _planck_b_nu(wavelength_um, temp)
    proj_weight = (np.cos(THETA) ** 2) * np.cos(PHI) * dphi * dtheta
    integral = float(np.sum(b_nu * proj_weight))

    radius_m = 0.5 * diameter_m
    delta_m = delta_obs_au * AU_METERS
    flux_w_m2_hz = emissivity * ((radius_m / delta_m) ** 2) * integral
    return flux_w_m2_hz / JY_TO_W_M2_HZ


def neatm_diameter_from_flux_jy(
    flux_jy: float,
    wavelength_um: float,
    r_helio_au: float,
    delta_obs_au: float,
    phase_angle_deg: float = 20.0,
    *,
    p_v: float = 0.14,
    eta_nom: float = 1.0,
    eta_low: float = 0.75,
    eta_high: float = 1.4,
    emissivity: float = 0.9,
) -> DiameterEstimate:
    """Invert Harris (1998) NEATM to solve for asteroid diameter (meters) from MIRI flux (Jy).

    Because thermal flux scales exactly with D^2 at fixed (r_h, delta, alpha, eta),
    inverting D is exact and analytical once the unit-diameter flux F_nu(D=1m) is evaluated.
    Uncertainties in the beaming parameter eta in [0.75, 1.4] give realistic min/max bounds.
    """
    if flux_jy <= 0.0:
        raise ValueError("Observed flux_jy must be positive.")

    def _solve_for_eta(eta: float) -> float:
        f_unit = neatm_flux_jy(
            diameter_m=1.0,
            wavelength_um=wavelength_um,
            r_helio_au=r_helio_au,
            delta_obs_au=delta_obs_au,
            phase_angle_deg=phase_angle_deg,
            p_v=p_v,
            eta=eta,
            emissivity=emissivity,
        )
        if f_unit <= 0.0:
            raise ValueError("NEATM unit flux underflowed (check distance or wavelength).")
        return math.sqrt(flux_jy / f_unit)

    d_low_eta = _solve_for_eta(eta_low)  # hotter surface -> smaller diameter
    d_nom = _solve_for_eta(eta_nom)
    d_high_eta = _solve_for_eta(eta_high)  # cooler surface -> larger diameter

    return DiameterEstimate(
        min_m=round(min(d_low_eta, d_high_eta), 2),
        nom_m=round(d_nom, 2),
        max_m=round(max(d_low_eta, d_high_eta), 2),
        method="NEATM",
        assumptions=(
            f"lambda={wavelength_um:.2f}um, r_h={r_helio_au:.2f}AU, "
            f"delta={delta_obs_au:.2f}AU, alpha={phase_angle_deg:.1f}deg, "
            f"eta in [{eta_low}, {eta_nom}, {eta_high}]"
        ),
    )
