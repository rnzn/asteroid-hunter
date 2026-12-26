"""DuckDB-backed persistent catalog with Parquet export and triage audit logging."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from asteroid_hunter.storage.schema import (
    MIGRATIONS_SQL,
    SCHEMA_SQL,
    CandidateRecord,
    LaunchWindowRecord,
    MiningProspectRecord,
    ObservationRecord,
    SpectrumRecord,
    TaxonomyRecord,
    TrackletRecord,
    TriageStatus,
)


class CatalogStore:
    """Thread-safe convenience wrapper around the unified Asteroid Hunter DuckDB catalog."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(SCHEMA_SQL)
        for stmt in MIGRATIONS_SQL:
            self.conn.execute(stmt)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CatalogStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def upsert_observations(self, observations: list[ObservationRecord]) -> int:
        if not observations:
            return 0
        sql = """
        INSERT OR REPLACE INTO observations (
            obs_id, tracklet_id, source_system, obs_utc, ra_deg, dec_deg,
            ra_err_arcsec, dec_err_arcsec, mag, mag_err, band, flux_jy,
            observatory_code, frame_ref, cutout_path, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                o.obs_id,
                o.tracklet_id,
                o.source_system,
                o.obs_utc,
                o.ra_deg,
                o.dec_deg,
                o.ra_err_arcsec,
                o.dec_err_arcsec,
                o.mag,
                o.mag_err,
                o.band,
                o.flux_jy,
                o.observatory_code,
                o.frame_ref,
                o.cutout_path,
                o.raw_json,
            )
            for o in observations
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def upsert_tracklets(self, tracklets: list[TrackletRecord]) -> int:
        if not tracklets:
            return 0
        sql = """
        INSERT OR REPLACE INTO tracklets (
            tracklet_id, source_system, n_obs, arc_hours, ra_deg, dec_deg,
            ra_rate_arcsec_hr, dec_rate_arcsec_hr, total_rate_arcsec_hr,
            snr_stacked, half_stack_consistent, detection_method,
            known_designation, known_sep_arcsec, cutout_paths_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                t.tracklet_id,
                t.source_system,
                t.n_obs,
                t.arc_hours,
                t.ra_deg,
                t.dec_deg,
                t.ra_rate_arcsec_hr,
                t.dec_rate_arcsec_hr,
                t.total_rate_arcsec_hr,
                t.snr_stacked,
                t.half_stack_consistent,
                t.detection_method,
                t.known_designation,
                t.known_sep_arcsec,
                t.cutout_paths_json,
            )
            for t in tracklets
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def upsert_candidates(self, candidates: list[CandidateRecord]) -> int:
        """Insert or update candidates while preserving human triage verdicts if already set."""
        if not candidates:
            return 0
        existing_triage = dict(
            self.conn.execute(
                "SELECT candidate_id, triage_status FROM candidates"
            ).fetchall()
        )
        existing_notes = dict(
            self.conn.execute(
                "SELECT candidate_id, triage_notes FROM candidates"
            ).fetchall()
        )

        sql = """
        INSERT OR REPLACE INTO candidates (
            candidate_id, designation, tracklet_id, is_known, source_system,
            orbit_class_est, h_mag, diam_min_m, diam_nom_m, diam_max_m,
            size_method, earth_moid_au, q_au, e, inc_deg, v_inf_km_s,
            impact_energy_mt, neo_score, pha_score, city_killer_score,
            ra_deg, dec_deg, obs_utc, n_obs, arc_hours,
            triage_status, triage_notes, metadata_json, updated_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = []
        for c in candidates:
            prev_status = existing_triage.get(c.candidate_id)
            triage_status = (
                prev_status
                if prev_status and prev_status != TriageStatus.NEW.value
                else c.triage_status
            )
            triage_notes = existing_notes.get(c.candidate_id) or c.triage_notes
            rows.append(
                (
                    c.candidate_id,
                    c.designation,
                    c.tracklet_id,
                    c.is_known,
                    c.source_system,
                    c.orbit_class_est,
                    c.h_mag,
                    c.diam_min_m,
                    c.diam_nom_m,
                    c.diam_max_m,
                    c.size_method,
                    c.earth_moid_au,
                    c.q_au,
                    c.e,
                    c.inc_deg,
                    c.v_inf_km_s,
                    c.impact_energy_mt,
                    c.neo_score,
                    c.pha_score,
                    c.city_killer_score,
                    c.ra_deg,
                    c.dec_deg,
                    c.obs_utc,
                    c.n_obs,
                    c.arc_hours,
                    triage_status,
                    triage_notes,
                    c.metadata_json,
                    c.updated_utc,
                )
            )
        self.conn.executemany(sql, rows)
        return len(rows)

    def list_candidates(
        self,
        *,
        min_score: float = 0.0,
        source_system: str | None = None,
        triage_status: str | None = None,
        limit: int = 200,
    ) -> list[CandidateRecord]:
        clauses = ["city_killer_score >= ?"]
        params: list[Any] = [min_score]
        if source_system:
            clauses.append("source_system = ?")
            params.append(source_system)
        if triage_status:
            clauses.append("triage_status = ?")
            params.append(triage_status)
        where = " AND ".join(clauses)
        query = f"""
            SELECT * FROM candidates
            WHERE {where}
            ORDER BY city_killer_score DESC, updated_utc DESC
            LIMIT ?
        """
        params.append(limit)
        cur = self.conn.execute(query, params)
        cols = [d[0] for d in cur.description]
        return [CandidateRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        cur = self.conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?", [candidate_id]
        )
        row = cur.fetchone()
        if not row:
            return None
        cols = [d[0] for d in cur.description]
        return CandidateRecord(**dict(zip(cols, row)))

    def get_observations_for_tracklet(self, tracklet_id: str) -> list[ObservationRecord]:
        cur = self.conn.execute(
            "SELECT * FROM observations WHERE tracklet_id = ? ORDER BY obs_utc ASC",
            [tracklet_id],
        )
        cols = [d[0] for d in cur.description]
        return [ObservationRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def get_tracklet(self, tracklet_id: str) -> TrackletRecord | None:
        cur = self.conn.execute(
            "SELECT * FROM tracklets WHERE tracklet_id = ?", [tracklet_id]
        )
        row = cur.fetchone()
        if not row:
            return None
        cols = [d[0] for d in cur.description]
        return TrackletRecord(**dict(zip(cols, row)))

    def update_triage(
        self, candidate_id: str, new_status: TriageStatus | str, notes: str = ""
    ) -> CandidateRecord:
        existing = self.get_candidate(candidate_id)
        if existing is None:
            raise KeyError(f"Candidate not found: {candidate_id}")
        status_val = (
            new_status.value if isinstance(new_status, TriageStatus) else TriageStatus(new_status).value
        )
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            UPDATE candidates
            SET triage_status = ?, triage_notes = ?, updated_utc = ?
            WHERE candidate_id = ?
            """,
            [status_val, notes, now, candidate_id],
        )
        self.conn.execute(
            """
            INSERT INTO triage_events (event_id, candidate_id, old_status, new_status, notes, created_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [str(uuid.uuid4()), candidate_id, existing.triage_status, status_val, notes, now],
        )
        updated = self.get_candidate(candidate_id)
        assert updated is not None
        return updated

    def list_triage_events(self, candidate_id: str | None = None) -> list[dict[str, Any]]:
        if candidate_id:
            cur = self.conn.execute(
                "SELECT * FROM triage_events WHERE candidate_id = ? ORDER BY created_utc DESC",
                [candidate_id],
            )
        else:
            cur = self.conn.execute(
                "SELECT * FROM triage_events ORDER BY created_utc DESC LIMIT 100"
            )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Aim 2: Asteroid Mining Prospecting Tables
    # ------------------------------------------------------------------

    def upsert_taxonomy(self, records: list[TaxonomyRecord]) -> int:
        if not records:
            return 0
        sql = """
        INSERT OR REPLACE INTO object_taxonomy (
            designation, tax_class, albedo_pv, radar_albedo,
            rotation_period_hr, composition_confidence, resource_tier, updated_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                r.designation,
                r.tax_class,
                r.albedo_pv,
                r.radar_albedo,
                r.rotation_period_hr,
                r.composition_confidence,
                r.resource_tier,
                r.updated_utc,
            )
            for r in records
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def upsert_spectra(self, records: list[SpectrumRecord]) -> int:
        if not records:
            return 0
        sql = """
        INSERT OR REPLACE INTO object_spectra (
            spectrum_id, designation, instrument, wavelength_um_json,
            reflectance_json, band_3um_depth, source_ref, ingested_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                r.spectrum_id,
                r.designation,
                r.instrument,
                r.wavelength_um_json,
                r.reflectance_json,
                r.band_3um_depth,
                r.source_ref,
                r.ingested_utc,
            )
            for r in records
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def upsert_launch_windows(self, records: list[LaunchWindowRecord]) -> int:
        if not records:
            return 0
        sql = """
        INSERT OR REPLACE INTO launch_windows (
            window_id, designation, depart_utc, arrive_utc,
            delta_v_km_s, tof_days, mission_type, source_model
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = [
            (
                r.window_id,
                r.designation,
                r.depart_utc,
                r.arrive_utc,
                r.delta_v_km_s,
                r.tof_days,
                r.mission_type,
                r.source_model,
            )
            for r in records
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def upsert_mining_prospects(self, records: list[MiningProspectRecord]) -> int:
        if not records:
            return 0
        sql = """
        INSERT OR REPLACE INTO mining_prospects (
            designation, fullname, resource_tier, tax_class, albedo_pv, diameter_m,
            rot_period_hr, density_kg_m3, radar_albedo, radar_cpr, radar_metal_confirmed,
            orbit_condition_code, h_mag, a_au, e, inc_deg, earth_moid_au,
            composition_confidence, resource_value_score, accessibility_score,
            feasibility_score, mining_score, metals_score, water_score,
            best_dv_km_s, sh_dv_km_s, best_launch_utc, best_arrive_utc,
            best_tof_days, best_c3_km2_s2, best_dv_source,
            n_viable_trajectories, synodic_period_yr, water_mass_frac_pct,
            metal_mass_frac_pct, pgm_ppm_nom, pgm_ppm_low, pgm_ppm_high,
            total_mass_tonnes, est_water_tonnes, est_metal_tonnes,
            est_nickel_tonnes, est_cobalt_tonnes, est_pgm_tonnes,
            spin_feasibility, has_jwst_spectrum,
            next_obs_window, radar_obs_window, evidence_summary,
            references_json, caveats_json, porkchop_json,
            spectral_analysis_json, mission_plan_json, updated_utc
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?
        )
        """
        rows = [
            (
                r.designation,
                r.fullname,
                r.resource_tier,
                r.tax_class,
                r.albedo_pv,
                r.diameter_m,
                r.rot_period_hr,
                r.density_kg_m3,
                r.radar_albedo,
                r.radar_cpr,
                r.radar_metal_confirmed,
                r.orbit_condition_code,
                r.h_mag,
                r.a_au,
                r.e,
                r.inc_deg,
                r.earth_moid_au,
                r.composition_confidence,
                r.resource_value_score,
                r.accessibility_score,
                r.feasibility_score,
                r.mining_score,
                r.metals_score,
                r.water_score,
                r.best_dv_km_s,
                r.sh_dv_km_s,
                r.best_launch_utc,
                r.best_arrive_utc,
                r.best_tof_days,
                r.best_c3_km2_s2,
                r.best_dv_source,
                r.n_viable_trajectories,
                r.synodic_period_yr,
                r.water_mass_frac_pct,
                r.metal_mass_frac_pct,
                r.pgm_ppm_nom,
                r.pgm_ppm_low,
                r.pgm_ppm_high,
                r.total_mass_tonnes,
                r.est_water_tonnes,
                r.est_metal_tonnes,
                r.est_nickel_tonnes,
                r.est_cobalt_tonnes,
                r.est_pgm_tonnes,
                r.spin_feasibility,
                r.has_jwst_spectrum,
                r.next_obs_window,
                r.radar_obs_window,
                r.evidence_summary,
                r.references_json,
                r.caveats_json,
                r.porkchop_json,
                r.spectral_analysis_json,
                r.mission_plan_json,
                r.updated_utc,
            )
            for r in records
        ]
        self.conn.executemany(sql, rows)
        return len(rows)

    def list_mining_prospects(
        self,
        *,
        resource_tier: str | None = None,
        max_dv_km_s: float | None = None,
        min_confidence: float = 0.0,
        profile: str = "balanced",
        limit: int = 200,
    ) -> list[MiningProspectRecord]:
        clauses = ["composition_confidence >= ?"]
        params: list[Any] = [min_confidence]
        if resource_tier:
            clauses.append("resource_tier = ?")
            params.append(resource_tier)
        if max_dv_km_s is not None:
            clauses.append("(best_dv_km_s IS NOT NULL AND best_dv_km_s <= ?)")
            params.append(max_dv_km_s)
        where = " AND ".join(clauses)
        order_col = {
            "metals": "metals_score",
            "water": "water_score",
        }.get(profile.lower(), "mining_score")
        query = f"""
            SELECT * FROM mining_prospects
            WHERE {where}
            ORDER BY {order_col} DESC, composition_confidence DESC
            LIMIT ?
        """
        params.append(limit)
        cur = self.conn.execute(query, params)
        cols = [d[0] for d in cur.description]
        return [MiningProspectRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def get_launch_windows(self, designation: str) -> list[LaunchWindowRecord]:
        cur = self.conn.execute(
            "SELECT * FROM launch_windows WHERE designation = ? ORDER BY depart_utc ASC",
            [designation],
        )
        cols = [d[0] for d in cur.description]
        return [LaunchWindowRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def list_all_launch_windows(self) -> list[LaunchWindowRecord]:
        cur = self.conn.execute(
            "SELECT * FROM launch_windows ORDER BY depart_utc ASC, delta_v_km_s ASC"
        )
        cols = [d[0] for d in cur.description]
        return [LaunchWindowRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def get_spectra(self, designation: str) -> list[SpectrumRecord]:
        cur = self.conn.execute(
            "SELECT * FROM object_spectra WHERE designation = ? ORDER BY ingested_utc DESC",
            [designation],
        )
        cols = [d[0] for d in cur.description]
        return [SpectrumRecord(**dict(zip(cols, row))) for row in cur.fetchall()]

    def export_parquet(self, out_dir: Path | str) -> dict[str, Path]:
        """Export Aim 1 and Aim 2 tables to Parquet files for downstream notebooks."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        exported: dict[str, Path] = {}
        for table in (
            "observations",
            "tracklets",
            "candidates",
            "triage_events",
            "object_taxonomy",
            "object_spectra",
            "launch_windows",
            "mining_prospects",
        ):
            dest = out / f"{table}.parquet"
            self.conn.execute(f"COPY {table} TO '{dest}' (FORMAT PARQUET)")
            exported[table] = dest
        return exported

    def summary_stats(self) -> dict[str, Any]:
        counts = {}
        for table in (
            "observations",
            "tracklets",
            "candidates",
            "triage_events",
            "object_taxonomy",
            "object_spectra",
            "launch_windows",
            "mining_prospects",
        ):
            counts[table] = self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        by_source = dict(
            self.conn.execute(
                "SELECT source_system, COUNT(*) FROM candidates GROUP BY source_system"
            ).fetchall()
        )
        by_status = dict(
            self.conn.execute(
                "SELECT triage_status, COUNT(*) FROM candidates GROUP BY triage_status"
            ).fetchall()
        )
        by_tier = dict(
            self.conn.execute(
                "SELECT resource_tier, COUNT(*) FROM mining_prospects GROUP BY resource_tier"
            ).fetchall()
        )
        return {
            "counts": counts,
            "by_source": by_source,
            "by_status": by_status,
            "by_mining_tier": by_tier,
        }

