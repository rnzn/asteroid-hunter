"""Live public astronomy clients for Aim 2: NASA JPL NHATS, JPL SBDB physicals, IMCCE SsODNet, and JWST NIRSpec."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import httpx

from asteroid_hunter.config import Settings

NHATS_URL = "https://ssd-api.jpl.nasa.gov/nhats.api"
SBDB_QUERY_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SSODNET_DATACLOUD_URL = "https://ssp.imcce.fr/webservices/ssodnet/api/datacloud.php"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"


def _f(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


@dataclass
class NHATSTarget:
    designation: str
    fullname: str
    h_mag: float | None
    min_size_m: float | None
    max_size_m: float | None
    min_dv_km_s: float | None
    min_dv_dur_days: int | None
    min_dur_days: int | None
    min_dur_dv_km_s: float | None
    n_via_traj: int
    occ: int | None  # Orbit condition code (0 = best, 9 = worst)
    next_obs_start: str | None = None
    next_obs_end: str | None = None
    next_obs_mag: float | None = None
    radar_obs_goldstone: str | None = None
    radar_snr_goldstone: float | None = None
    min_dv_traj: dict[str, Any] = field(default_factory=dict)
    min_dur_traj: dict[str, Any] = field(default_factory=dict)


@dataclass
class SBDBPhysicalRecord:
    pdes: str
    full_name: str
    h_mag: float | None
    diameter_km: float | None
    albedo: float | None
    rot_per_hr: float | None
    spec_b: str | None  # SMASSII / Bus-DeMeo taxonomy
    spec_t: str | None  # Tholen taxonomy
    a_au: float | None
    e: float | None
    inc_deg: float | None
    om_deg: float | None
    w_deg: float | None
    ma_deg: float | None
    epoch_mjd: float | None
    q_au: float | None
    moid_au: float | None
    condition_code: int | None


@dataclass
class SsODNetEnrichment:
    designation: str
    tax_classes: list[str] = field(default_factory=list)
    tax_schemes: list[str] = field(default_factory=list)
    albedos: list[float] = field(default_factory=list)
    diameters_km: list[float] = field(default_factory=list)
    densities_kg_m3: list[float] = field(default_factory=list)
    rot_periods_hr: list[float] = field(default_factory=list)
    thermal_inertias: list[float] = field(default_factory=list)
    radar_oc_m2: list[float] = field(default_factory=list)  # Opposite-circular radar cross-section (m^2)
    radar_cprs: list[float] = field(default_factory=list)  # Circular polarization ratio mu_c = SC/OC
    radar_references: list[str] = field(default_factory=list)
    ssodnet_dv_km_s: float | None = None
    references: list[str] = field(default_factory=list)


class NHATSClient:
    """Queries NASA JPL NHATS for low-delta-v accessible Near-Earth Asteroids and launch windows."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_accessible_targets(
        self,
        *,
        max_dv_km_s: float = 6.5,
        max_dur_days: int = 450,
        min_stay_days: int = 8,
        max_occ: int = 5,
    ) -> list[NHATSTarget]:
        """Fetch the bulk list of NHATS-compliant accessible NEOs."""
        # NHATS API supports discrete grid values for dv (4..12), dur (60..450), stay (8,16,24,32)
        dv_param = min(12, max(4, int(math.ceil(max_dv_km_s))))
        dur_param = min(450, max(60, int(round(max_dur_days / 30.0) * 30)))
        params = {
            "dv": str(dv_param),
            "dur": str(dur_param),
            "stay": str(min_stay_days),
        }
        with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
            resp = client.get(NHATS_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        targets: list[NHATSTarget] = []
        for row in payload.get("data") or []:
            des = str(row.get("des") or "").strip()
            if not des:
                continue
            occ_val = row.get("occ")
            occ = int(occ_val) if occ_val not in (None, "") else None
            if occ is not None and occ > max_occ:
                continue
            min_dv_obj = row.get("min_dv") or {}
            min_dur_obj = row.get("min_dur") or {}
            dv_val = _f(min_dv_obj.get("dv"))
            if dv_val is not None and dv_val > max_dv_km_s:
                continue
            targets.append(
                NHATSTarget(
                    designation=des,
                    fullname=str(row.get("fullname") or des).strip(),
                    h_mag=_f(row.get("h")),
                    min_size_m=_f(row.get("min_size")),
                    max_size_m=_f(row.get("max_size")),
                    min_dv_km_s=dv_val,
                    min_dv_dur_days=int(min_dv_obj["dur"]) if min_dv_obj.get("dur") else None,
                    min_dur_days=int(min_dur_obj["dur"]) if min_dur_obj.get("dur") else None,
                    min_dur_dv_km_s=_f(min_dur_obj.get("dv")),
                    n_via_traj=int(row.get("n_via_traj") or 0),
                    occ=occ,
                    next_obs_start=row.get("obs_start"),
                    next_obs_end=row.get("obs_end"),
                    next_obs_mag=_f(row.get("obs_mag")),
                    radar_obs_goldstone=row.get("radar_obs_g"),
                    radar_snr_goldstone=_f(row.get("radar_snr_g")),
                )
            )
        targets.sort(key=lambda t: (t.min_dv_km_s or 99.0, -t.n_via_traj))
        return targets

    def fetch_target_detail(self, designation: str) -> dict[str, Any] | None:
        """Fetch exact precomputed min-delta-v and min-duration launch trajectories for one NEO."""
        try:
            with httpx.Client(timeout=self.settings.http_timeout_s, headers=self.headers) as client:
                resp = client.get(NHATS_URL, params={"des": designation})
                if resp.status_code != 200:
                    return None
                data = resp.json()
                return data if isinstance(data, dict) and "des" in data or "min_dv_traj" in data else None
        except Exception:
            return None


class SBDBPhysicalClient:
    """Bulk-fetches NEO orbital elements and measured physical/spectral parameters from NASA JPL SBDB."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_characterized_neos(self, *, limit: int = 2500) -> dict[str, SBDBPhysicalRecord]:
        """Fetch all NEOs that have at least a spectral class (spec_B/spec_T) or measured albedo."""
        fields = (
            "pdes,full_name,H,diameter,albedo,rot_per,spec_B,spec_T,"
            "a,e,i,om,w,ma,epoch_mjd,q,moid,condition_code"
        )
        # Query NEOs with either albedo defined OR spec_B defined OR spec_T defined
        cdata = {"OR": ["albedo|DF", "spec_B|DF", "spec_T|DF"]}
        params = {
            "fields": fields,
            "sb-group": "neo",
            "sb-cdata": json.dumps(cdata),
            "limit": str(limit),
        }
        with httpx.Client(timeout=max(self.settings.http_timeout_s, 30.0), headers=self.headers) as client:
            resp = client.get(SBDB_QUERY_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        col_names = payload.get("fields") or []
        out: dict[str, SBDBPhysicalRecord] = {}
        for raw in payload.get("data") or []:
            row = dict(zip(col_names, raw))
            pdes = str(row.get("pdes") or "").strip()
            if not pdes:
                continue
            cc_raw = row.get("condition_code")
            cc = int(cc_raw) if cc_raw not in (None, "") else None
            rec = SBDBPhysicalRecord(
                pdes=pdes,
                full_name=str(row.get("full_name") or pdes).strip(),
                h_mag=_f(row.get("H")),
                diameter_km=_f(row.get("diameter")),
                albedo=_f(row.get("albedo")),
                rot_per_hr=_f(row.get("rot_per")),
                spec_b=str(row["spec_B"]).strip() if row.get("spec_B") else None,
                spec_t=str(row["spec_T"]).strip() if row.get("spec_T") else None,
                a_au=_f(row.get("a")),
                e=_f(row.get("e")),
                inc_deg=_f(row.get("i")),
                om_deg=_f(row.get("om")),
                w_deg=_f(row.get("w")),
                ma_deg=_f(row.get("ma")),
                epoch_mjd=_f(row.get("epoch_mjd")),
                q_au=_f(row.get("q")),
                moid_au=_f(row.get("moid")),
                condition_code=cc,
            )
            out[pdes] = rec
            # Also index by provisional designation inside parentheses e.g. "101955 Bennu (1999 RQ36)"
            if "(" in rec.full_name and ")" in rec.full_name:
                inner = rec.full_name.split("(")[-1].split(")")[0].strip()
                if inner and inner not in out:
                    out[inner] = rec
        return out


class SsODNetClient:
    """Queries IMCCE SsODNet Datacloud for peer-reviewed asteroid taxonomy, albedo, density, and spin."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.headers = {"User-Agent": self.settings.user_agent}

    def fetch_enrichment(self, designation: str) -> SsODNetEnrichment:
        enr = SsODNetEnrichment(designation=designation)
        clean = designation.strip()
        # IMCCE SsODNet requires 'a:<num>' for numbered minor planets (bare 4-5 digit numbers return empty)
        query_name = f"a:{clean}" if clean.isdigit() else clean
        try:
            with httpx.Client(timeout=15.0, headers=self.headers) as client:
                resp = client.get(
                    SSODNET_DATACLOUD_URL,
                    params={"-name": query_name, "-mime": "json"},
                )
                if resp.status_code != 200:
                    return enr
                payload = resp.json()
        except Exception:
            return enr

        data_list = payload.get("data") or []
        if not data_list or not isinstance(data_list, list):
            return enr
        dc = (data_list[0] or {}).get("datacloud") or {}
        refs: set[str] = set()

        for row in dc.get("taxonomy") or []:
            cls = str(row.get("class") or "").strip()
            if cls:
                enr.tax_classes.append(cls)
            scheme = str(row.get("scheme") or "").strip()
            if scheme:
                enr.tax_schemes.append(scheme)
            if row.get("shortbib"):
                refs.add(str(row["shortbib"]))

        for row in dc.get("diamalbedo") or []:
            alb = _f(row.get("albedo"))
            if alb is not None and 0.005 <= alb <= 1.0:
                enr.albedos.append(alb)
            diam = _f(row.get("diameter"))
            if diam is not None and diam > 0:
                enr.diameters_km.append(diam)
            if row.get("shortbib"):
                refs.add(str(row["shortbib"]))

        for row in dc.get("density") or []:
            dens = _f(row.get("density"))
            if dens is not None and dens > 100:
                enr.densities_kg_m3.append(dens)
            if row.get("shortbib"):
                refs.add(str(row["shortbib"]))

        for row in dc.get("spins") or []:
            per = _f(row.get("period"))
            if per is not None and per > 0:
                enr.rot_periods_hr.append(per)

        for row in dc.get("thermal_inertia") or []:
            ti = _f(row.get("thermal_inertia"))
            if ti is not None and ti >= 0:
                enr.thermal_inertias.append(ti)

        radar_refs: set[str] = set()
        for row in dc.get("polarimetric_cpr") or []:
            oc = _f(row.get("OC"))
            if oc is not None and oc > 0:
                enr.radar_oc_m2.append(oc)
            cpr = _f(row.get("cpr"))
            if cpr is not None and 0.0 < cpr < 3.0:
                enr.radar_cprs.append(cpr)
            if row.get("shortbib"):
                sb = str(row["shortbib"])
                radar_refs.add(sb)
                refs.add(sb)

        dv_rows = dc.get("delta_v") or []
        dvs = [_f(r.get("best_delta_v")) for r in dv_rows]
        valid_dvs = [d for d in dvs if d is not None and 0.5 <= d <= 30.0]
        if valid_dvs:
            enr.ssodnet_dv_km_s = round(min(valid_dvs), 3)

        enr.radar_references = sorted(radar_refs)[:6]
        enr.references = sorted(refs)[:10]
        return enr


def fetch_jwst_spectra_batch(
    target_tokens: dict[str, list[str]], timeout_s: float = 15.0
) -> dict[str, list[dict[str, Any]]]:
    """Batch-check STScI MAST CAOM for public JWST spectra (NIRSpec/MIRI) matching asteroid names.

    Parameters
    ----------
    target_tokens:
        Mapping of canonical designation -> list of uppercase candidate MAST target_name strings
        (e.g., {"65803": ["DIDYMOS", "65803 DIDYMOS", "1996 GT"]}).
    """
    token_to_des: dict[str, str] = {}
    all_values: list[str] = []
    for des, toks in target_tokens.items():
        for t in toks:
            up = t.strip().upper()
            if len(up) >= 4 and up not in token_to_des:
                token_to_des[up] = des
                all_values.append(up)

    if not all_values:
        return {}

    out: dict[str, list[dict[str, Any]]] = {}
    with httpx.Client(timeout=min(timeout_s, 15.0)) as client:
        for idx in range(0, len(all_values), 40):
            chunk = all_values[idx : idx + 40]
            req = {
                "service": "Mast.Caom.Filtered",
                "format": "json",
                "params": {
                    "columns": "obs_id,obs_collection,instrument_name,filters,target_name,proposal_id,dataproduct_type",
                    "filters": [
                        {"paramName": "obs_collection", "values": ["JWST"]},
                        {"paramName": "dataproduct_type", "values": ["spectrum"]},
                        {"paramName": "target_name", "values": chunk},
                    ],
                },
                "pagesize": 100,
                "page": 1,
            }
            try:
                resp = client.post(MAST_INVOKE_URL, data={"request": json.dumps(req)})
                if resp.status_code != 200:
                    continue
                rows = resp.json().get("data") or []
            except Exception:
                continue
            for row in rows:
                tname = str(row.get("target_name") or "").strip().upper()
                des = token_to_des.get(tname)
                if des:
                    out.setdefault(des, []).append(row)
    return out


def check_jwst_nirspec_archive(designation: str, timeout_s: float = 10.0) -> list[dict[str, Any]]:
    """Single-target convenience wrapper around fetch_jwst_spectra_batch."""
    tok = designation.strip().upper()
    return fetch_jwst_spectra_batch({tok: [tok]}, timeout_s=timeout_s).get(tok, [])

