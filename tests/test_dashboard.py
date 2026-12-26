"""Tests for self-contained HTML vetting report and FastAPI triage server endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from asteroid_hunter.config import Settings
from asteroid_hunter.dashboard.report import generate_vetting_report
from asteroid_hunter.dashboard.server import create_app
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import CandidateRecord, OrbitClass, SourceSystem


def test_html_report_and_fastapi_triage_server(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_dirs()
    with CatalogStore(settings.db_path) as store:
        store.upsert_candidates(
            [
                CandidateRecord(
                    candidate_id="jpl_scout:TEST01",
                    designation="TEST01",
                    is_known=False,
                    source_system=SourceSystem.JPL_SCOUT.value,
                    orbit_class_est=OrbitClass.PHA_CANDIDATE.value,
                    h_mag=22.1,
                    diam_min_m=100.0,
                    diam_nom_m=135.0,
                    diam_max_m=250.0,
                    earth_moid_au=0.009,
                    impact_energy_mt=180.0,
                    city_killer_score=93.5,
                    ra_deg=120.5,
                    dec_deg=15.2,
                    obs_utc="2026-12-26T00:00:00Z",
                    n_obs=6,
                    arc_hours=8.5,
                )
            ]
        )
        out_html = tmp_path / "report.html"
        html = generate_vetting_report(store, output_path=out_html)
        assert out_html.exists()
        assert "Asteroid Hunter" in html
        assert "TEST01" in html

    app = create_app(settings)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "TEST01" in r_home.text

    r_list = client.get("/api/candidates")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1

    r_triage = client.post(
        "/api/candidates/jpl_scout:TEST01/triage",
        json={"status": "VETTED_CANDIDATE", "notes": "Looks real"},
    )
    assert r_triage.status_code == 200
    assert r_triage.json()["triage_status"] == "VETTED_CANDIDATE"

    r_ades = client.get("/api/candidates/jpl_scout:TEST01/ades?fmt=psv")
    assert r_ades.status_code == 200
    assert "# version=2022" in r_ades.text
