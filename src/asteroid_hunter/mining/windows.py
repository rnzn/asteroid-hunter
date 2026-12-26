"""Astrodynamics: 2-body Kepler propagator, universal-variable Lambert solver, and 2027-2036 launch windows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.time import Time
from scipy.optimize import brentq

# Heliocentric & Earth constants (km, s)
MU_SUN = 1.32712440018e11  # km^3 / s^2
MU_EARTH = 398600.4418  # km^3 / s^2
AU_KM = 149597870.7
R_EARTH_KM = 6378.137
LEO_ALT_KM = 200.0
R_LEO_KM = R_EARTH_KM + LEO_ALT_KM
V_CIRC_LEO = math.sqrt(MU_EARTH / R_LEO_KM)  # ~7.784 km/s
V_ESC_LEO = math.sqrt(2.0 * MU_EARTH / R_LEO_KM)  # ~11.009 km/s

# Mean J2000 Earth Keplerian elements (accurate to ~0.01 deg for multi-year mission screening)
EARTH_ELEMENTS = {
    "a_au": 1.00000261,
    "e": 0.01671123,
    "inc_deg": 0.00005,
    "om_deg": -11.26064,
    "w_deg": 114.20783,  # varpi (102.947) - Om (-11.261)
    "ma_deg": 357.52911,
    "epoch_mjd": 51544.5,  # J2000.0
}


@dataclass
class LaunchWindowEstimate:
    """One computed Earth-to-asteroid rendezvous launch opportunity."""

    depart_utc: str
    arrive_utc: str
    tof_days: float
    c3_km2_s2: float
    dv_leo_dep_km_s: float
    dv_arr_rend_km_s: float
    dv_total_km_s: float
    mission_type: str  # "RENDEZVOUS_ONEWAY" or "NHATS_ROUNDTRIP"
    source_model: str  # "LAMBERT_2BODY" or "NASA_JPL_NHATS"


def kepler_to_cartesian(
    a_au: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    ma_deg: float,
    epoch_mjd: float,
    target_mjd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate heliocentric Keplerian elements to Cartesian (r_km, v_km_s) at target_mjd."""
    a_km = a_au * AU_KM
    n_rad_s = math.sqrt(MU_SUN / (a_km**3))
    dt_s = (target_mjd - epoch_mjd) * 86400.0
    m = (math.radians(ma_deg) + n_rad_s * dt_s) % (2.0 * math.pi)

    # Solve Kepler's equation E - e*sin(E) = M via Newton-Raphson
    ea = m if e < 0.8 else math.pi
    for _ in range(30):
        f = ea - e * math.sin(ea) - m
        fp = 1.0 - e * math.cos(ea)
        dea = f / fp
        ea -= dea
        if abs(dea) < 1e-12:
            break

    cos_e = math.cos(ea)
    sin_e = math.sin(ea)
    sqrt_1me2 = math.sqrt(max(1e-12, 1.0 - e * e))

    r_mag = a_km * (1.0 - e * cos_e)
    x_p = a_km * (cos_e - e)
    y_p = a_km * sqrt_1me2 * sin_e

    v_fac = math.sqrt(MU_SUN * a_km) / r_mag
    vx_p = -v_fac * sin_e
    vy_p = v_fac * sqrt_1me2 * cos_e

    # Rotate perifocal -> heliocentric ecliptic J2000
    om = math.radians(om_deg)
    w = math.radians(w_deg)
    inc = math.radians(inc_deg)

    c_om, s_om = math.cos(om), math.sin(om)
    c_w, s_w = math.cos(w), math.sin(w)
    c_i, s_i = math.cos(inc), math.sin(inc)

    px = c_om * c_w - s_om * s_w * c_i
    py = s_om * c_w + c_om * s_w * c_i
    pz = s_w * s_i

    qx = -c_om * s_w - s_om * c_w * c_i
    qy = -s_om * s_w + c_om * c_w * c_i
    qz = c_w * s_i

    r_vec = np.array([px * x_p + qx * y_p, py * x_p + qy * y_p, pz * x_p + qz * y_p], dtype=np.float64)
    v_vec = np.array([px * vx_p + qx * vy_p, py * vx_p + qy * vy_p, pz * vx_p + qz * vy_p], dtype=np.float64)
    return r_vec, v_vec


def earth_state_at_mjd(mjd: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric ecliptic state vector (km, km/s) of Earth at target MJD."""
    return kepler_to_cartesian(
        EARTH_ELEMENTS["a_au"],
        EARTH_ELEMENTS["e"],
        EARTH_ELEMENTS["inc_deg"],
        EARTH_ELEMENTS["om_deg"],
        EARTH_ELEMENTS["w_deg"],
        EARTH_ELEMENTS["ma_deg"],
        EARTH_ELEMENTS["epoch_mjd"],
        mjd,
    )


def _stumpff_c(z: float) -> float:
    if z > 1e-6:
        sz = math.sqrt(z)
        return (1.0 - math.cos(sz)) / z
    if z < -1e-6:
        sz = math.sqrt(-z)
        return (math.cosh(sz) - 1.0) / (-z)
    return 0.5 - z / 24.0 + (z * z) / 720.0


def _stumpff_s(z: float) -> float:
    if z > 1e-6:
        sz = math.sqrt(z)
        return (sz - math.sin(sz)) / (sz**3)
    if z < -1e-6:
        sz = math.sqrt(-z)
        return (math.sinh(sz) - sz) / (sz**3)
    return (1.0 / 6.0) - z / 120.0 + (z * z) / 5040.0


def solve_lambert_universal(
    r1: np.ndarray,
    r2: np.ndarray,
    tof_s: float,
    *,
    mu: float = MU_SUN,
    prograde: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve the 0-revolution 2-body Lambert boundary-value problem using universal variables.

    Returns heliocentric transfer velocities (v1_km_s, v2_km_s), or None if no valid solution.
    """
    if tof_s <= 0:
        return None
    r1_norm = float(np.linalg.norm(r1))
    r2_norm = float(np.linalg.norm(r2))
    if r1_norm <= 0 or r2_norm <= 0:
        return None

    cross_z = float(r1[0] * r2[1] - r1[1] * r2[0])
    cos_dnu = max(-1.0, min(1.0, float(np.dot(r1, r2)) / (r1_norm * r2_norm)))
    if prograde:
        dnu = math.acos(cos_dnu) if cross_z >= 0 else (2.0 * math.pi - math.acos(cos_dnu))
    else:
        dnu = math.acos(cos_dnu) if cross_z < 0 else (2.0 * math.pi - math.acos(cos_dnu))

    if dnu < 1e-4 or abs(dnu - math.pi) < 1e-3 or dnu > 2.0 * math.pi - 1e-4:
        return None

    a_val = math.sin(dnu) * math.sqrt(r1_norm * r2_norm / (1.0 - cos_dnu))
    if abs(a_val) < 1e-9:
        return None

    def _y(z: float) -> float:
        c = _stumpff_c(z)
        s = _stumpff_s(z)
        return r1_norm + r2_norm + a_val * (z * s - 1.0) / math.sqrt(max(c, 1e-15))

    def _tof_err(z: float) -> float:
        y = _y(z)
        if y <= 0.0:
            return -1e20
        c = _stumpff_c(z)
        s = _stumpff_s(z)
        chi = math.sqrt(y / c)
        t_calc = ((chi**3) * s + a_val * math.sqrt(y)) / math.sqrt(mu)
        return t_calc - tof_s

    # Bracket z in (-4*pi^2, 4*pi^2 - eps) where y(z) > 0
    z_grid = np.concatenate(
        [np.linspace(-20.0, 0.0, 40), np.linspace(0.05, (2.0 * math.pi) ** 2 - 0.1, 80)]
    )
    prev_z = None
    prev_f = None
    z_sol = None
    for z in z_grid:
        if _y(float(z)) <= 0.0:
            continue
        fv = _tof_err(float(z))
        if prev_z is not None and prev_f is not None and prev_f * fv <= 0.0:
            try:
                z_sol = float(brentq(_tof_err, prev_z, float(z), xtol=1e-9, maxiter=80))
                break
            except Exception:
                pass
        prev_z = float(z)
        prev_f = fv

    if z_sol is None:
        return None

    y_sol = _y(z_sol)
    if y_sol <= 0.0:
        return None

    f_lag = 1.0 - y_sol / r1_norm
    g_lag = a_val * math.sqrt(y_sol / mu)
    g_dot = 1.0 - y_sol / r2_norm
    if abs(g_lag) < 1e-12:
        return None

    v1 = (r2 - f_lag * r1) / g_lag
    v2 = (g_dot * r2 - r1) / g_lag
    return v1, v2


def dv_from_leo(v_inf_km_s: float) -> float:
    """Injection delta-v (km/s) from a 200 km circular Low Earth Orbit via Oberth effect."""
    return math.sqrt(v_inf_km_s**2 + V_ESC_LEO**2) - V_CIRC_LEO


def synodic_period_years(a_au: float) -> float | None:
    """Synodic launch-window repeat cadence (years) between Earth and an asteroid with semi-major axis a."""
    if a_au <= 0:
        return None
    p_ast = a_au**1.5
    diff = abs(1.0 - 1.0 / p_ast)
    if diff < 1e-4:
        return None
    return round(1.0 / diff, 2)


def shoemaker_helin_dv(a_au: float, e: float, inc_deg: float) -> float | None:
    """Fast analytical Earth-LEO to asteroid rendezvous delta-v (km/s) via Shoemaker & Helin (1978).

    Ideal for screening all ~1,400+ characterized NEOs in milliseconds before running exact
    2027-2036 Lambert trajectory optimization on the top candidates.
    """
    if a_au <= 0.1 or not (0.0 <= e < 0.99):
        return None
    v_earth = 29.7847  # km/s
    q = a_au * (1.0 - e)
    Q = a_au * (1.0 + e)
    inc = math.radians(inc_deg)

    # Transfer orbit from 1 AU to aphelion Q (or perihelion q if Q < 1)
    if Q >= 1.0:
        a_t = 0.5 * (1.0 + Q)
        # Departure at 1 AU with partial plane change (1/3 of inclination)
        u_t = math.sqrt(max(0.0, 3.0 - 1.0 / a_t - 2.0 * math.sqrt(a_t * (1.0 - ((Q - 1.0) / (Q + 1.0)) ** 2)) * math.cos(inc / 3.0)))
        v_inf_dep = u_t * v_earth
        # Arrival at aphelion Q with remaining plane change (2/3 of inclination)
        v_tr_arr = v_earth * math.sqrt(max(0.0, 2.0 / Q - 1.0 / a_t))
        v_ast_arr = v_earth * math.sqrt(max(0.0, 2.0 / Q - 1.0 / a_au))
        dv_arr = math.sqrt(
            max(0.0, v_tr_arr**2 + v_ast_arr**2 - 2.0 * v_tr_arr * v_ast_arr * math.cos(2.0 * inc / 3.0))
        )
    else:
        a_t = 0.5 * (1.0 + q)
        u_t = math.sqrt(max(0.0, 3.0 - 1.0 / a_t - 2.0 * math.sqrt(max(0.0, 2.0 * q / (1.0 + q))) * math.cos(inc / 3.0)))
        v_inf_dep = u_t * v_earth
        v_tr_arr = v_earth * math.sqrt(max(0.0, 2.0 / q - 1.0 / a_t))
        v_ast_arr = v_earth * math.sqrt(max(0.0, 2.0 / q - 1.0 / a_au))
        dv_arr = math.sqrt(
            max(0.0, v_tr_arr**2 + v_ast_arr**2 - 2.0 * v_tr_arr * v_ast_arr * math.cos(2.0 * inc / 3.0))
        )

    dv_dep = dv_from_leo(v_inf_dep)
    return round(dv_dep + dv_arr, 3)


def compute_lambert_windows(
    a_au: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    ma_deg: float,
    epoch_mjd: float,
    *,
    start_mjd: float = 61406.0,  # 2027-01-01
    years: float = 9.0,  # 2027-2036
    dep_step_days: float = 25.0,
    tof_days_grid: tuple[int, ...] = (120, 160, 200, 240, 290, 340),
    max_windows: int = 4,
    return_porkchop: bool = False,
) -> tuple[list[LaunchWindowEstimate], dict[str, Any] | None]:
    """Scan 2027-2036 departure dates & TOFs to find optimal low-delta-v rendezvous launch windows."""
    dep_mjds = np.arange(start_mjd, start_mjd + years * 365.25, dep_step_days)
    dv_grid = np.full((len(tof_days_grid), len(dep_mjds)), np.nan, dtype=np.float64)

    all_sols: list[tuple[float, float, int, float, float, float]] = []

    for j, d_mjd in enumerate(dep_mjds):
        r_e, v_e = earth_state_at_mjd(float(d_mjd))
        for i, tof_d in enumerate(tof_days_grid):
            arr_mjd = float(d_mjd) + float(tof_d)
            r_a, v_a = kepler_to_cartesian(
                a_au, e, inc_deg, om_deg, w_deg, ma_deg, epoch_mjd, arr_mjd
            )
            sol = solve_lambert_universal(r_e, r_a, float(tof_d) * 86400.0, prograde=True)
            if sol is None:
                continue
            v1, v2 = sol
            v_inf_dep = float(np.linalg.norm(v1 - v_e))
            v_inf_arr = float(np.linalg.norm(v2 - v_a))
            c3 = v_inf_dep**2
            dv_dep = dv_from_leo(v_inf_dep)
            dv_tot = dv_dep + v_inf_arr
            if dv_tot > 25.0:
                continue
            dv_grid[i, j] = dv_tot
            all_sols.append((dv_tot, float(d_mjd), int(tof_d), c3, dv_dep, v_inf_arr))

    # Pick distinct local-minimum launch windows separated by at least 180 days
    all_sols.sort(key=lambda x: x[0])
    chosen: list[LaunchWindowEstimate] = []
    chosen_mjds: list[float] = []
    for dv_tot, d_mjd, tof_d, c3, dv_dep, dv_arr in all_sols:
        if any(abs(d_mjd - cm) < 180.0 for cm in chosen_mjds):
            continue
        chosen_mjds.append(d_mjd)
        dep_iso = Time(d_mjd, format="mjd", scale="utc").iso[:10]
        arr_iso = Time(d_mjd + tof_d, format="mjd", scale="utc").iso[:10]
        chosen.append(
            LaunchWindowEstimate(
                depart_utc=dep_iso,
                arrive_utc=arr_iso,
                tof_days=float(tof_d),
                c3_km2_s2=round(c3, 2),
                dv_leo_dep_km_s=round(dv_dep, 3),
                dv_arr_rend_km_s=round(dv_arr, 3),
                dv_total_km_s=round(dv_tot, 3),
                mission_type="RENDEZVOUS_ONEWAY",
                source_model="LAMBERT_2BODY",
            )
        )
        if len(chosen) >= max_windows:
            break

    chosen.sort(key=lambda w: w.depart_utc)

    porkchop = None
    if return_porkchop:
        porkchop = {
            "dep_dates": [Time(float(m), format="mjd", scale="utc").iso[:10] for m in dep_mjds],
            "tof_days": list(tof_days_grid),
            "dv_grid": [
                [None if math.isnan(v) else round(float(v), 2) for v in row]
                for row in dv_grid
            ],
        }
    return chosen, porkchop
