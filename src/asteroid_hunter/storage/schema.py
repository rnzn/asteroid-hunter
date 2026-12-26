"""Unified DuckDB schema and Pydantic models for Aim 1 (Planetary Defense) + Aim 2 hooks."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceSystem(str, Enum):
    RUBIN_FINK = "RUBIN_FINK"
    ZTF_FINK = "ZTF_FINK"
    MPC_NEOCP = "MPC_NEOCP"
    MPC_RUBIN_X05 = "MPC_RUBIN_X05"
    JPL_SCOUT = "JPL_SCOUT"
    JPL_SBDB = "JPL_SBDB"
    JPL_SENTRY = "JPL_SENTRY"
    JWST_MIRI = "JWST_MIRI"
    JWST_NIRCAM = "JWST_NIRCAM"
    ROMAN_WFI = "ROMAN_WFI"
    SYNTHETIC_JWST = "SYNTHETIC_JWST"
    SYNTHETIC_ROMAN = "SYNTHETIC_ROMAN"


class OrbitClass(str, Enum):
    PHA_CANDIDATE = "PHA_CANDIDATE"
    NEO_CANDIDATE = "NEO_CANDIDATE"
    MBA_CANDIDATE = "MBA_CANDIDATE"
    UNKNOWN = "UNKNOWN"


class TriageStatus(str, Enum):
    NEW = "NEW"
    VETTED_CANDIDATE = "VETTED_CANDIDATE"
    KNOWN = "KNOWN"
    ARTIFACT = "ARTIFACT"


class ObservationRecord(BaseModel):
    obs_id: str
    tracklet_id: str | None = None
    source_system: str
    obs_utc: str  # ISO-8601 UTC string
    ra_deg: float
    dec_deg: float
    ra_err_arcsec: float | None = None
    dec_err_arcsec: float | None = None
    mag: float | None = None
    mag_err: float | None = None
    band: str | None = None
    flux_jy: float | None = None
    observatory_code: str = "500"
    frame_ref: str | None = None
    cutout_path: str | None = None
    raw_json: str | None = None


class TrackletRecord(BaseModel):
    tracklet_id: str
    source_system: str
    n_obs: int
    arc_hours: float = 0.0
    ra_deg: float
    dec_deg: float
    ra_rate_arcsec_hr: float | None = None
    dec_rate_arcsec_hr: float | None = None
    total_rate_arcsec_hr: float | None = None
    snr_stacked: float | None = None
    half_stack_consistent: bool | None = None
    detection_method: str = "CATALOG"  # DIFF_LINK, SHIFT_STACK, BROKER_ORPHAN, CATALOG
    known_designation: str | None = None
    known_sep_arcsec: float | None = None
    cutout_paths_json: str | None = None


class CandidateRecord(BaseModel):
    candidate_id: str
    designation: str
    tracklet_id: str | None = None
    is_known: bool = False
    source_system: str
    orbit_class_est: str = OrbitClass.UNKNOWN.value
    h_mag: float | None = None
    diam_min_m: float | None = None
    diam_nom_m: float | None = None
    diam_max_m: float | None = None
    size_method: str = "H_MAG_ALBEDO"  # NEATM, H_MAG_ALBEDO, CATALOG
    earth_moid_au: float | None = None
    q_au: float | None = None
    e: float | None = None
    inc_deg: float | None = None
    v_inf_km_s: float | None = None
    impact_energy_mt: float | None = None
    neo_score: float | None = None
    pha_score: float | None = None
    city_killer_score: float = 0.0
    ra_deg: float | None = None
    dec_deg: float | None = None
    obs_utc: str | None = None
    n_obs: int = 0
    arc_hours: float = 0.0
    triage_status: str = TriageStatus.NEW.value
    triage_notes: str = ""
    metadata_json: str | None = None
    updated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def metadata_dict(self) -> dict[str, Any]:
        import json

        if not self.metadata_json:
            return {}
        try:
            return json.loads(self.metadata_json)
        except Exception:
            return {}


SCHEMA_SQL = """
-- Aim 1 Core Tables
CREATE TABLE IF NOT EXISTS observations (
    obs_id VARCHAR PRIMARY KEY,
    tracklet_id VARCHAR,
    source_system VARCHAR NOT NULL,
    obs_utc VARCHAR NOT NULL,
    ra_deg DOUBLE NOT NULL,
    dec_deg DOUBLE NOT NULL,
    ra_err_arcsec DOUBLE,
    dec_err_arcsec DOUBLE,
    mag DOUBLE,
    mag_err DOUBLE,
    band VARCHAR,
    flux_jy DOUBLE,
    observatory_code VARCHAR,
    frame_ref VARCHAR,
    cutout_path VARCHAR,
    raw_json VARCHAR
);

CREATE TABLE IF NOT EXISTS tracklets (
    tracklet_id VARCHAR PRIMARY KEY,
    source_system VARCHAR NOT NULL,
    n_obs INTEGER NOT NULL,
    arc_hours DOUBLE,
    ra_deg DOUBLE NOT NULL,
    dec_deg DOUBLE NOT NULL,
    ra_rate_arcsec_hr DOUBLE,
    dec_rate_arcsec_hr DOUBLE,
    total_rate_arcsec_hr DOUBLE,
    snr_stacked DOUBLE,
    half_stack_consistent BOOLEAN,
    detection_method VARCHAR NOT NULL,
    known_designation VARCHAR,
    known_sep_arcsec DOUBLE,
    cutout_paths_json VARCHAR
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id VARCHAR PRIMARY KEY,
    designation VARCHAR NOT NULL,
    tracklet_id VARCHAR,
    is_known BOOLEAN NOT NULL,
    source_system VARCHAR NOT NULL,
    orbit_class_est VARCHAR NOT NULL,
    h_mag DOUBLE,
    diam_min_m DOUBLE,
    diam_nom_m DOUBLE,
    diam_max_m DOUBLE,
    size_method VARCHAR,
    earth_moid_au DOUBLE,
    q_au DOUBLE,
    e DOUBLE,
    inc_deg DOUBLE,
    v_inf_km_s DOUBLE,
    impact_energy_mt DOUBLE,
    neo_score DOUBLE,
    pha_score DOUBLE,
    city_killer_score DOUBLE NOT NULL,
    ra_deg DOUBLE,
    dec_deg DOUBLE,
    obs_utc VARCHAR,
    n_obs INTEGER,
    arc_hours DOUBLE,
    triage_status VARCHAR NOT NULL,
    triage_notes VARCHAR,
    metadata_json VARCHAR,
    updated_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS triage_events (
    event_id VARCHAR PRIMARY KEY,
    candidate_id VARCHAR NOT NULL,
    old_status VARCHAR,
    new_status VARCHAR NOT NULL,
    notes VARCHAR,
    created_utc VARCHAR NOT NULL
);

-- Aim 2 Forward-Compatible Prospecting Hooks (Asteroid Mining)
CREATE TABLE IF NOT EXISTS object_spectra (
    spectrum_id VARCHAR PRIMARY KEY,
    designation VARCHAR NOT NULL,
    instrument VARCHAR NOT NULL,
    wavelength_um_json VARCHAR,
    reflectance_json VARCHAR,
    band_3um_depth DOUBLE,
    source_ref VARCHAR,
    ingested_utc VARCHAR
);

CREATE TABLE IF NOT EXISTS object_taxonomy (
    designation VARCHAR PRIMARY KEY,
    tax_class VARCHAR,
    albedo_pv DOUBLE,
    radar_albedo DOUBLE,
    rotation_period_hr DOUBLE,
    composition_confidence DOUBLE,
    resource_tier VARCHAR,
    updated_utc VARCHAR
);

CREATE TABLE IF NOT EXISTS launch_windows (
    window_id VARCHAR PRIMARY KEY,
    designation VARCHAR NOT NULL,
    depart_utc VARCHAR NOT NULL,
    arrive_utc VARCHAR NOT NULL,
    delta_v_km_s DOUBLE NOT NULL,
    tof_days DOUBLE NOT NULL,
    mission_type VARCHAR,
    source_model VARCHAR
);
"""
