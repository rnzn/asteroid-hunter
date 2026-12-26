"""IAU Minor Planet Center ADES (Astrometry Data Exchange Standard) PSV and XML exporter.

NOTE: Exports are generated strictly for manual human review and verification.
Asteroid Hunter NEVER automatically submits observations to the Minor Planet Center.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from xml.dom import minidom

from astropy.time import Time

from asteroid_hunter.storage.schema import CandidateRecord, ObservationRecord


def _normalize_ades_utc(obs_utc: str) -> str:
    """Format timestamp to ADES ISO-8601 UTC string (YYYY-MM-DDThh:mm:ss.sssZ)."""
    raw = str(obs_utc).strip()
    try:
        # Handle MJD float string
        val = float(raw)
        if 40000.0 <= val <= 90000.0:
            t = Time(val, format="mjd", scale="utc")
            return t.isot[:23] + "Z"
        if val > 2400000.0:
            t = Time(val, format="jd", scale="utc")
            return t.isot[:23] + "Z"
    except ValueError:
        pass
    try:
        t = Time(raw.replace("Z", ""), scale="utc")
        return t.isot[:23] + "Z"
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _band_to_ades(band: str | None) -> str:
    if not band:
        return "w"
    b = band.strip()
    if b in {"u", "g", "r", "i", "z", "y", "V", "R", "I", "J", "H", "K", "W", "w", "o", "c"}:
        return b
    # Infrared JWST/Roman filters map to ADES infrared/wide band designators
    if b.upper().startswith("F"):
        return "w"
    return "w"


def _trksub(candidate: CandidateRecord) -> str:
    # ADES trkSub max 7 alphanumeric chars recommended for temporary tracklets
    cleaned = "".join(ch for ch in candidate.designation if ch.isalnum())
    return (cleaned[:7] or "AH00001").upper()


def _fallback_observations(candidate: CandidateRecord) -> list[ObservationRecord]:
    if candidate.ra_deg is None or candidate.dec_deg is None:
        return []
    return [
        ObservationRecord(
            obs_id=f"{candidate.candidate_id}:summary",
            tracklet_id=candidate.tracklet_id or candidate.candidate_id,
            source_system=candidate.source_system,
            obs_utc=candidate.obs_utc or datetime.now(timezone.utc).isoformat(),
            ra_deg=candidate.ra_deg,
            dec_deg=candidate.dec_deg,
            ra_err_arcsec=0.15,
            dec_err_arcsec=0.15,
            mag=candidate.h_mag,
            band="w",
            observatory_code="274" if "JWST" in candidate.source_system else "500",
        )
    ]


def export_ades_psv(
    candidate: CandidateRecord,
    observations: list[ObservationRecord],
    *,
    submitter: str = "Asteroid Hunter (Manual Review Required)",
    ast_cat: str = "Gaia2",
) -> str:
    """Render candidate astrometry as an IAU MPC ADES Pipe-Separated Values (.psv) document."""
    obs_list = observations or _fallback_observations(candidate)
    trk = _trksub(candidate)
    stn = obs_list[0].observatory_code if obs_list else "500"

    lines = [
        "# version=2022",
        "# observatory",
        f"! mpcCode {stn}",
        "# submitter",
        f"! name {submitter}",
        "# observers",
        "! name Automated Pipeline (Unverified - Manual Vetting Required)",
        "# measurers",
        "! name Asteroid Hunter v0.1.0",
        "# telescope",
        f"! design {candidate.source_system}",
        "! aperture 2.4",
        "! detector CCD",
        "# comment",
        f"! line Candidate {candidate.candidate_id} | City-Killer Score {candidate.city_killer_score:.1f} | Status {candidate.triage_status}",
        "trkSub  |mode|stn|obsTime                 |ra         |dec        |rmsRA|rmsDec|astCat  |mag  |band|notes",
    ]

    for obs in obs_list:
        obs_time = _normalize_ades_utc(obs.obs_utc)
        rms_ra = obs.ra_err_arcsec if obs.ra_err_arcsec is not None else 0.15
        rms_dec = obs.dec_err_arcsec if obs.dec_err_arcsec is not None else 0.15
        mag_str = f"{obs.mag:5.2f}" if obs.mag is not None else "     "
        band = _band_to_ades(obs.band)
        lines.append(
            f"{trk:<8}|CCD |{obs.observatory_code:<3}|{obs_time:<24}|"
            f"{obs.ra_deg:11.6f}|{obs.dec_deg:+11.6f}|"
            f"{rms_ra:5.2f}|{rms_dec:6.2f}|{ast_cat:<8}|{mag_str}|{band:<4}|K"
        )

    return "\n".join(lines) + "\n"


def export_ades_xml(
    candidate: CandidateRecord,
    observations: list[ObservationRecord],
    *,
    submitter: str = "Asteroid Hunter (Manual Review Required)",
    ast_cat: str = "Gaia2",
) -> str:
    """Render candidate astrometry as an IAU MPC ADES XML document."""
    obs_list = observations or _fallback_observations(candidate)
    trk = _trksub(candidate)
    stn = obs_list[0].observatory_code if obs_list else "500"

    root = ET.Element("ades", version="2022")
    obs_block = ET.SubElement(root, "obsBlock")
    ctx = ET.SubElement(obs_block, "obsContext")

    obsy = ET.SubElement(ctx, "observatory")
    ET.SubElement(obsy, "mpcCode").text = stn

    sub = ET.SubElement(ctx, "submitter")
    ET.SubElement(sub, "name").text = submitter

    tel = ET.SubElement(ctx, "telescope")
    ET.SubElement(tel, "design").text = candidate.source_system
    ET.SubElement(tel, "detector").text = "CCD"

    comment = ET.SubElement(ctx, "comment")
    ET.SubElement(comment, "line").text = (
        f"Candidate {candidate.candidate_id} | Score {candidate.city_killer_score:.1f} | Manual Review Required"
    )

    obs_data = ET.SubElement(obs_block, "obsData")
    for obs in obs_list:
        opt = ET.SubElement(obs_data, "optical")
        ET.SubElement(opt, "trkSub").text = trk
        ET.SubElement(opt, "mode").text = "CCD"
        ET.SubElement(opt, "stn").text = obs.observatory_code
        ET.SubElement(opt, "obsTime").text = _normalize_ades_utc(obs.obs_utc)
        ET.SubElement(opt, "ra").text = f"{obs.ra_deg:.6f}"
        ET.SubElement(opt, "dec").text = f"{obs.dec_deg:.6f}"
        ET.SubElement(opt, "rmsRA").text = f"{obs.ra_err_arcsec or 0.15:.2f}"
        ET.SubElement(opt, "rmsDec").text = f"{obs.dec_err_arcsec or 0.15:.2f}"
        ET.SubElement(opt, "astCat").text = ast_cat
        if obs.mag is not None:
            ET.SubElement(opt, "mag").text = f"{obs.mag:.2f}"
        ET.SubElement(opt, "band").text = _band_to_ades(obs.band)

    rough = ET.tostring(root, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ")
    return pretty
