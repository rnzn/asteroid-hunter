"""Local FastAPI triage server backed by DuckDB."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from asteroid_hunter.config import Settings
from asteroid_hunter.dashboard.mining_report import generate_mining_report
from asteroid_hunter.dashboard.report import generate_vetting_report
from asteroid_hunter.export.ades import export_ades_psv, export_ades_xml
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import TriageStatus


class TriageRequest(BaseModel):
    status: TriageStatus
    notes: str = ""


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()

    app = FastAPI(
        title="Asteroid Hunter Vetting & Mining Server",
        version="0.2.0",
        description="Interactive planetary-defense candidate triage, MPC ADES export, and Aim 2 asteroid mining prospecting.",
    )

    @app.get("/", response_class=HTMLResponse)
    def dashboard_home() -> str:
        with CatalogStore(cfg.db_path) as store:
            return generate_vetting_report(store, live_server_mode=True)

    @app.get("/mining", response_class=HTMLResponse)
    def mining_dashboard() -> str:
        with CatalogStore(cfg.db_path) as store:
            return generate_mining_report(store)

    @app.get("/api/mining/prospects")
    def list_mining_prospects(
        profile: str = Query("balanced", pattern="^(balanced|metals|water)$"),
        resource_tier: str | None = None,
        max_dv_km_s: float | None = None,
        min_confidence: float = Query(0.0, ge=0.0, le=100.0),
        limit: int = Query(150, ge=1, le=500),
    ) -> list[dict]:
        with CatalogStore(cfg.db_path) as store:
            rows = store.list_mining_prospects(
                resource_tier=resource_tier,
                max_dv_km_s=max_dv_km_s,
                min_confidence=min_confidence,
                profile=profile,
                limit=limit,
            )
            return [r.model_dump() for r in rows]

    @app.get("/api/stats")
    def get_stats() -> dict:
        with CatalogStore(cfg.db_path) as store:
            return store.summary_stats()

    @app.get("/api/candidates")
    def list_candidates(
        min_score: float = Query(0.0, ge=0.0, le=100.0),
        source_system: str | None = None,
        triage_status: str | None = None,
        limit: int = Query(100, ge=1, le=500),
    ) -> list[dict]:
        with CatalogStore(cfg.db_path) as store:
            cands = store.list_candidates(
                min_score=min_score,
                source_system=source_system,
                triage_status=triage_status,
                limit=limit,
            )
            return [c.model_dump() for c in cands]

    @app.get("/api/candidates/{candidate_id:path}/ades", response_class=PlainTextResponse)
    def get_candidate_ades(
        candidate_id: str, fmt: str = Query("psv", pattern="^(psv|xml)$")
    ) -> str:
        with CatalogStore(cfg.db_path) as store:
            cand = store.get_candidate(candidate_id)
            if cand is None:
                raise HTTPException(status_code=404, detail="Candidate not found")
            obs = (
                store.get_observations_for_tracklet(cand.tracklet_id)
                if cand.tracklet_id
                else []
            )
            if fmt == "xml":
                return export_ades_xml(cand, obs)
            return export_ades_psv(cand, obs)

    @app.post("/api/candidates/{candidate_id:path}/triage")
    def triage_candidate(candidate_id: str, req: TriageRequest) -> dict:
        with CatalogStore(cfg.db_path) as store:
            try:
                updated = store.update_triage(candidate_id, req.status, notes=req.notes)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return updated.model_dump()

    return app

