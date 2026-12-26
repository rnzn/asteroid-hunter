"""Aim 2 Mission Engineering: Round-trip return Lambert, launch-vehicle payload calculator, & 2027-2032 recon windows."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.time import Time

from asteroid_hunter.mining.windows import (
    AU_KM,
    earth_state_at_mjd,
    kepler_to_cartesian,
    solve_lambert_universal,
)

G0_KM_S2 = 9.80665e-3  # Standard gravity in km/s^2

# Public NASA LSP / vehicle reference C3 (km^2/s^2) -> injected wet mass (kg) curves
VEHICLE_C3_CURVES: dict[str, tuple[list[float], list[float], str]] = {
    "Falcon Heavy (Exp.)": (
        [0.0, 10.0, 20.0, 35.0, 50.0, 70.0, 95.0],
        [21000.0, 16800.0, 13400.0, 9500.0, 6600.0, 3700.0, 1400.0],
        "2-stage expendable; chemical kick stage performs asteroid rendezvous",
    ),
    "Vulcan Centaur VC6": (
        [0.0, 10.0, 20.0, 35.0, 50.0, 70.0, 90.0],
        [14400.0, 11500.0, 9100.0, 6200.0, 4100.0, 2000.0, 700.0],
        "Centaur V high-energy upper stage; chemical rendezvous burn",
    ),
    "Starship (LEO Refueled)": (
        [0.0, 10.0, 25.0, 50.0, 80.0],
        [100000.0, 100000.0, 100000.0, 100000.0, 100000.0],
        "Full orbital-refueled 100 t LEO baseline; Raptor methalox (Isp 380 s) performs full Δv",
    ),
}


@dataclass
class VehiclePayloadEstimate:
    vehicle: str
    injected_mass_kg: float
    delivered_chem_kg: float  # Net dry prospecting/mining payload with chemical rendezvous (Isp 320s)
    delivered_sep_kg: float  # Net dry payload with Solar Electric Propulsion (Isp 3000s)
    notes: str


@dataclass
class RoundTripEstimate:
    outbound_depart_utc: str
    outbound_arrive_utc: str
    stay_days: int
    return_depart_utc: str
    return_arrive_utc: str
    dv_outbound_km_s: float
    dv_return_km_s: float
    dv_roundtrip_km_s: float
    earth_entry_km_s: float
    total_mission_days: int


@dataclass
class ReconObservabilityPlan:
    best_close_approach_utc: str | None = None
    min_earth_dist_au: float | None = None
    brightest_v_mag: float | None = None
    goldstone_snr_est: float | None = None
    goldstone_feasibility: str = "UNKNOWN"  # GOLDSTONE_STRONG, GOLDSTONE_MARGINAL, TOO_DISTANT
    irtf_spex_window: str | None = None  # Best V <= 17.5 optical/NIR window
    jwst_best_window: str | None = None  # Best 85 <= solar_elong <= 135 deg window
    jwst_window_v_mag: float | None = None
    jwst_windows_count: int = 0
    vehicle_payloads: list[dict[str, Any]] = field(default_factory=list)
    roundtrip: dict[str, Any] | None = None


def compute_vehicle_payloads(
    *,
    c3_km2_s2: float | None,
    dv_arr_km_s: float | None,
    dv_total_km_s: float | None,
    isp_chem_s: float = 320.0,
    isp_sep_s: float = 3000.0,
    tank_frac: float = 0.10,
) -> list[VehiclePayloadEstimate]:
    """Compute realistic delivered dry payload mass (kg) at the asteroid across 3 heavy-lift vehicles."""
    if dv_total_km_s is None:
        return []
    c3 = max(0.0, c3_km2_s2 if c3_km2_s2 is not None else max(0.0, (dv_total_km_s - 3.5) ** 2))
    dv_arr = max(0.2, dv_arr_km_s if dv_arr_km_s is not None else max(0.5, dv_total_km_s - 3.3))

    out: list[VehiclePayloadEstimate] = []
    for name, (c3_pts, mass_pts, note) in VEHICLE_C3_CURVES.items():
        if "Starship" in name:
            # Fully refueled Starship in LEO starts from 100 t payload budget and burns full dv_total at Isp 380s
            ve_star = 380.0 * G0_KM_S2
            # Dry payload after total LEO-to-asteroid rendezvous burn (tankage already in Starship dry mass)
            frac_chem = math.exp(-dv_total_km_s / ve_star)
            delivered_chem = max(0.0, round(100000.0 * frac_chem, 0))
            # With SEP tug deployed from LEO after modest C3=0 escape (~3.2 km/s chemical + remaining SEP)
            frac_sep = math.exp(-3.25 / ve_star) * math.exp(-max(0.0, dv_total_km_s - 3.25) / (isp_sep_s * G0_KM_S2))
            delivered_sep = max(0.0, round(100000.0 * frac_sep * 0.85, 0))
            out.append(
                VehiclePayloadEstimate(
                    vehicle=name,
                    injected_mass_kg=100000.0,
                    delivered_chem_kg=delivered_chem,
                    delivered_sep_kg=delivered_sep,
                    notes=note,
                )
            )
            continue

        if c3 > c3_pts[-1]:
            inj_kg = 0.0
        else:
            inj_kg = float(np.interp(c3, c3_pts, mass_pts))

        if inj_kg <= 0.0:
            out.append(VehiclePayloadEstimate(name, 0.0, 0.0, 0.0, f"C3={c3:.1f} exceeds launch vehicle limit"))
            continue

        # Chemical rendezvous stage (Tsiolkovsky minus structural tank fraction)
        mr_chem = math.exp(-dv_arr / (isp_chem_s * G0_KM_S2))
        prop_frac_chem = 1.0 - mr_chem
        net_frac_chem = max(0.0, mr_chem - tank_frac * prop_frac_chem)
        del_chem = round(inj_kg * net_frac_chem, 0)

        # SEP rendezvous stage (high Isp, 15% power/thruster bus overhead)
        mr_sep = math.exp(-(dv_arr * 1.15) / (isp_sep_s * G0_KM_S2))  # 1.15 gravity-loss factor for low-thrust
        del_sep = round(inj_kg * max(0.0, mr_sep - 0.15), 0)

        out.append(
            VehiclePayloadEstimate(
                vehicle=name,
                injected_mass_kg=round(inj_kg, 0),
                delivered_chem_kg=del_chem,
                delivered_sep_kg=del_sep,
                notes=note,
            )
        )
    return out


def compute_roundtrip_estimate(
    *,
    a_au: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    ma_deg: float,
    epoch_mjd: float,
    outbound_depart_utc: str,
    outbound_arrive_utc: str,
    dv_outbound_km_s: float,
) -> RoundTripEstimate | None:
    """Compute optimal Earth-return Lambert trajectory (assuming aerocapture/direct entry at Earth)."""
    try:
        arr_mjd = float(Time(outbound_arrive_utc, format="iso", scale="utc").mjd)
        dep_out_mjd = float(Time(outbound_depart_utc, format="iso", scale="utc").mjd)
    except Exception:
        return None

    best: tuple[float, int, int, float, float] | None = None  # (dv_ret, stay, tof_ret, v_entry, ret_dep_mjd)
    stay_grid = (30, 90, 160, 240)
    tof_grid = (140, 200, 260, 330, 420) if a_au <= 1.6 else (180, 260, 360, 480, 600)

    for stay in stay_grid:
        ret_dep = arr_mjd + stay
        r_ast, v_ast = kepler_to_cartesian(a_au, e, inc_deg, om_deg, w_deg, ma_deg, epoch_mjd, ret_dep)
        for tof_r in tof_grid:
            ret_arr = ret_dep + tof_r
            r_e, v_e = earth_state_at_mjd(ret_arr)
            sol = solve_lambert_universal(r_ast, r_e, float(tof_r) * 86400.0, prograde=True)
            if sol is None:
                continue
            v1, v2 = sol
            dv_ret = float(np.linalg.norm(v1 - v_ast))
            v_inf_earth = float(np.linalg.norm(v2 - v_e))
            v_entry = math.sqrt(v_inf_earth**2 + 11.186**2)
            # Reject extreme atmospheric entry speeds > 14.5 km/s
            if v_entry > 14.5 or dv_ret > 10.0:
                continue
            if best is None or dv_ret < best[0]:
                best = (dv_ret, stay, tof_r, v_entry, ret_dep)

    if best is None:
        return None

    dv_ret, stay, tof_r, v_entry, ret_dep = best
    ret_dep_iso = Time(ret_dep, format="mjd", scale="utc").iso[:10]
    ret_arr_iso = Time(ret_dep + tof_r, format="mjd", scale="utc").iso[:10]
    total_days = int(round((ret_dep + tof_r) - dep_out_mjd))
    return RoundTripEstimate(
        outbound_depart_utc=outbound_depart_utc,
        outbound_arrive_utc=outbound_arrive_utc,
        stay_days=stay,
        return_depart_utc=ret_dep_iso,
        return_arrive_utc=ret_arr_iso,
        dv_outbound_km_s=round(dv_outbound_km_s, 3),
        dv_return_km_s=round(dv_ret, 3),
        dv_roundtrip_km_s=round(dv_outbound_km_s + dv_ret, 3),
        earth_entry_km_s=round(v_entry, 2),
        total_mission_days=total_days,
    )


def _bowell_v_mag(h_mag: float, r_au: float, delta_au: float, phase_rad: float, g: float = 0.15) -> float:
    """IAU Bowell H-G apparent visual magnitude."""
    tan_half = math.tan(max(0.0, min(math.pi * 0.49, phase_rad / 2.0)))
    phi1 = math.exp(-3.33 * (tan_half**0.63))
    phi2 = math.exp(-1.87 * (tan_half**1.22))
    return h_mag + 5.0 * math.log10(max(1e-4, r_au * delta_au)) - 2.5 * math.log10((1.0 - g) * phi1 + g * phi2)


def compute_recon_observability(
    *,
    a_au: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    ma_deg: float,
    epoch_mjd: float,
    h_mag: float | None,
    diameter_m: float | None,
    start_mjd: float = 61406.0,  # 2027-01-01
    years: float = 6.0,  # 2027-2033
    step_days: float = 10.0,
) -> ReconObservabilityPlan:
    """Compute 2027-2032 Earth close approaches, Goldstone radar SNR, IRTF SpeX, and JWST FOR windows."""
    mjds = np.arange(start_mjd, start_mjd + years * 365.25, step_days)
    h_val = h_mag if h_mag is not None else 20.0
    d_val = diameter_m if (diameter_m is not None and diameter_m > 0) else 300.0

    min_delta = 999.0
    min_delta_mjd = start_mjd
    min_v = 99.0

    irtf_best_v = 99.0
    irtf_best_mjd: float | None = None

    # Track contiguous JWST Field-of-Regard (85 <= solar_elong <= 135 deg) windows
    jwst_runs: list[list[tuple[float, float, float]]] = []  # [(mjd, v_mag, delta_au)]
    cur_run: list[tuple[float, float, float]] = []

    for mjd in mjds:
        r_e, _ = earth_state_at_mjd(float(mjd))
        r_a, _ = kepler_to_cartesian(a_au, e, inc_deg, om_deg, w_deg, ma_deg, epoch_mjd, float(mjd))
        vec_ea = r_a - r_e
        delta_au = float(np.linalg.norm(vec_ea)) / AU_KM
        r_au = float(np.linalg.norm(r_a)) / AU_KM
        re_au = float(np.linalg.norm(r_e)) / AU_KM

        # Solar elongation (angle at Earth between Sun (-r_e) and Asteroid (r_a - r_e))
        cos_el = float(np.dot(-r_e, vec_ea)) / max(1e-9, float(np.linalg.norm(r_e) * np.linalg.norm(vec_ea)))
        elong_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_el))))

        # Phase angle (angle at Asteroid between Sun (-r_a) and Earth (-vec_ea))
        cos_ph = float(np.dot(-r_a, -vec_ea)) / max(1e-9, float(np.linalg.norm(r_a) * np.linalg.norm(vec_ea)))
        phase_rad = math.acos(max(-1.0, min(1.0, cos_ph)))

        v_mag = _bowell_v_mag(h_val, r_au, delta_au, phase_rad)

        if delta_au < min_delta:
            min_delta = delta_au
            min_delta_mjd = float(mjd)
        if v_mag < min_v:
            min_v = v_mag

        if elong_deg >= 100.0 and v_mag < irtf_best_v:
            irtf_best_v = v_mag
            irtf_best_mjd = float(mjd)

        # JWST Field of Regard: 85 deg <= solar elongation <= 135 deg
        if 85.0 <= elong_deg <= 135.0:
            cur_run.append((float(mjd), v_mag, delta_au))
        else:
            if len(cur_run) >= 2:
                jwst_runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= 2:
        jwst_runs.append(cur_run)

    # Goldstone 70m X-band CW SNR scaling proxy: D=500m at Delta=0.05 AU -> SNR ~ 150
    snr_est = 150.0 * ((d_val / 500.0) ** 1.5) / ((max(0.002, min_delta) / 0.05) ** 4)
    snr_est = round(min(99999.0, snr_est), 1)
    if snr_est >= 30.0:
        rad_feas = "GOLDSTONE_STRONG"
    elif snr_est >= 8.0:
        rad_feas = "GOLDSTONE_MARGINAL"
    else:
        rad_feas = "TOO_DISTANT"

    ca_iso = Time(min_delta_mjd, format="mjd", scale="utc").iso[:10]

    irtf_str: str | None = None
    if irtf_best_mjd is not None:
        irtf_iso = Time(irtf_best_mjd, format="mjd", scale="utc").iso[:10]
        tag = "IRTF SpeX feasible" if irtf_best_v <= 17.5 else "4–8m telescope needed"
        irtf_str = f"{irtf_iso} (V~{irtf_best_v:.1f}, {tag})"

    jwst_best_str: str | None = None
    jwst_best_v: float | None = None
    if jwst_runs:
        # Pick the JWST window where the asteroid reaches its brightest apparent magnitude
        best_run = min(jwst_runs, key=lambda run: min(x[1] for x in run))
        s_iso = Time(best_run[0][0], format="mjd", scale="utc").iso[:10]
        e_iso = Time(best_run[-1][0], format="mjd", scale="utc").iso[:10]
        jwst_best_v = round(min(x[1] for x in best_run), 1)
        min_d_jwst = min(x[2] for x in best_run)
        jwst_best_str = f"{s_iso} to {e_iso} (V~{jwst_best_v:.1f}, Δ={min_d_jwst:.2f} AU)"

    return ReconObservabilityPlan(
        best_close_approach_utc=ca_iso,
        min_earth_dist_au=round(min_delta, 4),
        brightest_v_mag=round(min_v, 1),
        goldstone_snr_est=snr_est,
        goldstone_feasibility=rad_feas,
        irtf_spex_window=irtf_str,
        jwst_best_window=jwst_best_str,
        jwst_window_v_mag=jwst_best_v,
        jwst_windows_count=len(jwst_runs),
    )
