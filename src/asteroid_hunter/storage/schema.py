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


class TaxonomyRecord(BaseModel):
    designation: str
    tax_class: str | None = None
    albedo_pv: float | None = None
    radar_albedo: float | None = None
    rotation_period_hr: float | None = None
    composition_confidence: float | None = None
    resource_tier: str | None = None
    updated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class SpectrumRecord(BaseModel):
    spectrum_id: str
    designation: str
    instrument: str
    wavelength_um_json: str | None = None
    reflectance_json: str | None = None
    band_3um_depth: float | None = None
    source_ref: str | None = None
    ingested_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class LaunchWindowRecord(BaseModel):
    window_id: str
    designation: str
    depart_utc: str
    arrive_utc: str
    delta_v_km_s: float
    tof_days: float
    mission_type: str | None = None
    source_model: str | None = None


class MiningProspectRecord(BaseModel):
    designation: str
    fullname: str
    resource_tier: str
    tax_class: str
    albedo_pv: float | None = None
    diameter_m: float | None = None
    rot_period_hr: float | None = None
    density_kg_m3: float | None = None
    radar_albedo: float | None = None
    radar_cpr: float | None = None
    radar_metal_confirmed: bool = False
    orbit_condition_code: int | None = None
    h_mag: float | None = None
    a_au: float | None = None
    e: float | None = None
    inc_deg: float | None = None
    earth_moid_au: float | None = None
    composition_confidence: float = 0.0
    resource_value_score: float = 0.0
    accessibility_score: float = 0.0
    feasibility_score: float = 0.0
    mining_score: float = 0.0
    metals_score: float = 0.0
    water_score: float = 0.0
    best_dv_km_s: float | None = None
    sh_dv_km_s: float | None = None
    best_launch_utc: str | None = None
    best_arrive_utc: str | None = None
    best_tof_days: float | None = None
    best_c3_km2_s2: float | None = None
    best_dv_source: str | None = None
    n_viable_trajectories: int = 0
    synodic_period_yr: float | None = None
    water_mass_frac_pct: float = 0.0
    metal_mass_frac_pct: float = 0.0
    pgm_ppm_nom: float = 0.0
    pgm_ppm_low: float = 0.0
    pgm_ppm_high: float = 0.0
    total_mass_tonnes: float | None = None
    est_water_tonnes: float | None = None
    est_metal_tonnes: float | None = None
    est_nickel_tonnes: float | None = None
    est_cobalt_tonnes: float | None = None
    est_pgm_tonnes: float | None = None
    spin_feasibility: str = "UNKNOWN"
    has_jwst_spectrum: bool = False
    next_obs_window: str | None = None
    radar_obs_window: str | None = None
    evidence_summary: str = ""
    references_json: str | None = None
    caveats_json: str | None = None
    porkchop_json: str | None = None
    spectral_analysis_json: str | None = None
    mission_plan_json: str | None = None
    updated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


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

-- Aim 2 Prospecting Tables (Asteroid Mining)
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

CREATE TABLE IF NOT EXISTS mining_prospects (
    designation VARCHAR PRIMARY KEY,
    fullname VARCHAR NOT NULL,
    resource_tier VARCHAR NOT NULL,
    tax_class VARCHAR NOT NULL,
    albedo_pv DOUBLE,
    diameter_m DOUBLE,
    rot_period_hr DOUBLE,
    density_kg_m3 DOUBLE,
    radar_albedo DOUBLE,
    radar_cpr DOUBLE,
    radar_metal_confirmed BOOLEAN DEFAULT FALSE,
    orbit_condition_code INTEGER,
    h_mag DOUBLE,
    a_au DOUBLE,
    e DOUBLE,
    inc_deg DOUBLE,
    earth_moid_au DOUBLE,
    composition_confidence DOUBLE NOT NULL,
    resource_value_score DOUBLE NOT NULL,
    accessibility_score DOUBLE NOT NULL,
    feasibility_score DOUBLE NOT NULL,
    mining_score DOUBLE NOT NULL,
    metals_score DOUBLE DEFAULT 0.0,
    water_score DOUBLE DEFAULT 0.0,
    best_dv_km_s DOUBLE,
    sh_dv_km_s DOUBLE,
    best_launch_utc VARCHAR,
    best_arrive_utc VARCHAR,
    best_tof_days DOUBLE,
    best_c3_km2_s2 DOUBLE,
    best_dv_source VARCHAR,
    n_viable_trajectories INTEGER,
    synodic_period_yr DOUBLE,
    water_mass_frac_pct DOUBLE,
    metal_mass_frac_pct DOUBLE,
    pgm_ppm_nom DOUBLE DEFAULT 0.0,
    pgm_ppm_low DOUBLE DEFAULT 0.0,
    pgm_ppm_high DOUBLE DEFAULT 0.0,
    total_mass_tonnes DOUBLE,
    est_water_tonnes DOUBLE,
    est_metal_tonnes DOUBLE,
    est_nickel_tonnes DOUBLE,
    est_cobalt_tonnes DOUBLE,
    est_pgm_tonnes DOUBLE,
    spin_feasibility VARCHAR,
    has_jwst_spectrum BOOLEAN,
    next_obs_window VARCHAR,
    radar_obs_window VARCHAR,
    evidence_summary VARCHAR,
    references_json VARCHAR,
    caveats_json VARCHAR,
    porkchop_json VARCHAR,
    spectral_analysis_json VARCHAR,
    mission_plan_json VARCHAR,
    updated_utc VARCHAR NOT NULL
);
"""

MIGRATIONS_SQL = (
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS radar_cpr DOUBLE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS radar_metal_confirmed BOOLEAN DEFAULT FALSE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS metals_score DOUBLE DEFAULT 0.0",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS water_score DOUBLE DEFAULT 0.0",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS sh_dv_km_s DOUBLE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS pgm_ppm_nom DOUBLE DEFAULT 0.0",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS pgm_ppm_low DOUBLE DEFAULT 0.0",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS pgm_ppm_high DOUBLE DEFAULT 0.0",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS est_nickel_tonnes DOUBLE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS est_cobalt_tonnes DOUBLE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS est_pgm_tonnes DOUBLE",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS spectral_analysis_json VARCHAR",
    "ALTER TABLE mining_prospects ADD COLUMN IF NOT EXISTS mission_plan_json VARCHAR",
)

