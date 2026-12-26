"""Visual vetting dashboard: self-contained interactive HTML report + local FastAPI triage server."""

from asteroid_hunter.dashboard.report import generate_vetting_report
from asteroid_hunter.dashboard.server import create_app

__all__ = ["create_app", "generate_vetting_report"]
