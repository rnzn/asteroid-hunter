"""Configuration and auto-scaling hardware settings for Asteroid Hunter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, configurable via ASTEROID_HUNTER_* environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ASTEROID_HUNTER_",
        env_file=".env",
        extra="ignore",
    )

    # Paths & disk cache
    data_dir: Path = Field(default_factory=lambda: Path.cwd() / "data")
    cache_max_bytes: int = Field(
        default=2 * 1024**3,
        description="Maximum local disk cache size in bytes for downloaded raw FITS/ASDF frames.",
    )

    # Compute & hardware auto-scaling (uses GPU + all available cores/RAM on local workstations)
    compute_backend: Literal["auto", "numpy", "torch"] = Field(
        default="auto",
        description="'auto' selects CUDA/MPS PyTorch when available, else vectorized NumPy.",
    )
    num_workers: int = Field(
        default_factory=lambda: max(1, os.cpu_count() or 1),
        description="Parallel worker count for CPU shift-and-stack / frame preprocessing.",
    )
    tile_size_px: int = Field(
        default=512,
        description="Spatial tile size (pixels) for memory-bounded shift-and-stack.",
    )

    # City-killer target band (40-300 m planetary defense blind spot)
    city_killer_min_m: float = 40.0
    city_killer_max_m: float = 300.0
    h_mag_min: float = 19.5
    h_mag_max: float = 25.5
    neo_q_max_au: float = 1.3
    pha_moid_max_au: float = 0.05

    # Geometric albedo bounds for H-magnitude diameter estimates
    albedo_dark: float = 0.04
    albedo_nominal: float = 0.14
    albedo_bright: float = 0.25

    # Network timeouts & retry settings
    http_timeout_s: float = 25.0
    user_agent: str = "asteroid-hunter/0.1.0 (planetary-defense-research)"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "catalog.duckdb"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def cutouts_dir(self) -> Path:
        return self.data_dir / "cutouts"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.cutouts_dir, self.exports_dir):
            path.mkdir(parents=True, exist_ok=True)


def detect_compute_capabilities() -> dict[str, object]:
    """Inspect local CPU, RAM, and optional PyTorch GPU/MPS capabilities."""
    info: dict[str, object] = {
        "cpu_count": os.cpu_count() or 1,
        "torch_installed": False,
        "cuda_available": False,
        "mps_available": False,
        "device_name": "cpu (numpy)",
    }
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = f"cuda:0 ({torch.cuda.get_device_name(0)})"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["mps_available"] = True
            info["device_name"] = "mps (Apple Silicon)"
        else:
            info["device_name"] = "cpu (torch)"
    except ImportError:
        pass
    return info
