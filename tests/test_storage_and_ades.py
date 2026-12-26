"""Tests for DuckDB catalog (Aim 1 + Aim 2 hooks), LRU cache eviction, and MPC ADES exports."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from asteroid_hunter.export.ades import export_ades_psv, export_ades_xml
from asteroid_hunter.storage.cache import CacheManager
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import (
    CandidateRecord,
    ObservationRecord,
    OrbitClass,
    SourceSystem,
    TriageStatus,
)


def test_duckdb_schema_aim2_hooks_and_triage_preservation(tmp_path: Path) -> None:
    db = tmp_path / "test.duckdb"
    with CatalogStore(db) as store:
        # Confirm Aim 2 forward-compatible tables exist
        tables = {
            r[0]
            for r in store.conn.execute("SHOW TABLES").fetchall()
        }
        assert {
            "observations",
            "tracklets",
            "candidates",
            "triage_events",
            "object_spectra",
            "object_taxonomy",
            "launch_windows",
        }.issubset(tables)

        cand = CandidateRecord(
            candidate_id="test:ck01",
            designation="CK2026A",
            tracklet_id="trk_01",
            is_known=False,
            source_system=SourceSystem.JWST_MIRI.value,
            orbit_class_est=OrbitClass.NEO_CANDIDATE.value,
            diam_nom_m=120.0,
            city_killer_score=88.5,
            ra_deg=150.1234,
            dec_deg=12.5678,
            obs_utc="2026-12-25T12:00:00.000Z",
            n_obs=4,
            arc_hours=2.0,
        )
        store.upsert_candidates([cand])
        store.update_triage("test:ck01", TriageStatus.VETTED_CANDIDATE, notes="Confirmed blinker")

        # Re-upserting from a fresh scan must NOT overwrite human triage verdict
        store.upsert_candidates([cand])
        fetched = store.get_candidate("test:ck01")
        assert fetched is not None
        assert fetched.triage_status == TriageStatus.VETTED_CANDIDATE.value
        assert "Confirmed blinker" in fetched.triage_notes
        assert len(store.list_triage_events("test:ck01")) == 1

        pq = store.export_parquet(tmp_path / "parquet")
        assert pq["candidates"].exists()


def test_lru_cache_eviction(tmp_path: Path) -> None:
    cache = CacheManager(tmp_path / "cache", max_bytes=250)
    p1 = cache.path_for("k1", "f1.bin")
    p1.write_bytes(b"a" * 100)
    cache.register("k1", p1)

    p2 = cache.path_for("k2", "f2.bin")
    p2.write_bytes(b"b" * 100)
    cache.register("k2", p2)

    # Touch k1 so k2 becomes the least-recently-used entry
    assert cache.get("k1") == p1

    p3 = cache.path_for("k3", "f3.bin")
    p3.write_bytes(b"c" * 100)
    evicted = cache.register("k3", p3)

    assert "k2" in evicted
    assert cache.get("k2") is None
    assert cache.get("k1") == p1
    assert cache.get("k3") == p3
    assert cache.total_bytes() <= 250


def test_ades_psv_and_xml_export() -> None:
    cand = CandidateRecord(
        candidate_id="jwst:trk01",
        designation="AH001",
        tracklet_id="trk01",
        is_known=False,
        source_system=SourceSystem.JWST_MIRI.value,
        orbit_class_est=OrbitClass.NEO_CANDIDATE.value,
        city_killer_score=91.0,
    )
    obs = [
        ObservationRecord(
            obs_id="o1",
            tracklet_id="trk01",
            source_system=SourceSystem.JWST_MIRI.value,
            obs_utc="2026-12-25T10:00:00.000Z",
            ra_deg=150.123456,
            dec_deg=12.654321,
            ra_err_arcsec=0.05,
            dec_err_arcsec=0.05,
            mag=22.4,
            band="F1000W",
            observatory_code="274",
        )
    ]

    psv = export_ades_psv(cand, obs)
    assert "# version=2022" in psv
    assert "! mpcCode 274" in psv
    assert "150.123456" in psv
    assert "+12.654321" in psv

    xml_str = export_ades_xml(cand, obs)
    root = ET.fromstring(xml_str)
    assert root.tag == "ades"
    assert root.attrib["version"] == "2022"
    opt = root.find(".//optical")
    assert opt is not None
    assert opt.findtext("stn") == "274"
    assert opt.findtext("ra") == "150.123456"
