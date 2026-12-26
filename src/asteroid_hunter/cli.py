"""Typer + Rich command-line interface for Asteroid Hunter."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from asteroid_hunter.config import Settings, detect_compute_capabilities
from asteroid_hunter.dashboard.mining_report import generate_mining_report
from asteroid_hunter.dashboard.report import generate_vetting_report
from asteroid_hunter.export.ades import export_ades_psv, export_ades_xml
from asteroid_hunter.imaging.synthetic import (
    generate_synthetic_jwst_miri_sequence,
    generate_synthetic_roman_wfi_sequence,
)
from asteroid_hunter.ingest.mast import MASTClient
from asteroid_hunter.mining.pipeline import run_mining_scan
from asteroid_hunter.pipeline import run_image_detection, run_survey_scan
from asteroid_hunter.storage.catalog import CatalogStore

app = typer.Typer(
    name="asteroid-hunter",
    help="Aim 1 planetary-defense detector & Aim 2 asteroid mining prospector across Rubin, JWST, Roman, NHATS, SBDB, and SsODNet.",
    no_args_is_help=True,
)
console = Console()


def _load_settings(data_dir: Optional[Path] = None) -> Settings:
    settings = Settings(data_dir=data_dir) if data_dir else Settings()
    settings.ensure_dirs()
    return settings


@app.command()
def info(data_dir: Optional[Path] = typer.Option(None, help="Override data directory")) -> None:
    """Show compute hardware capabilities, cache budget, and DuckDB catalog summary."""
    settings = _load_settings(data_dir)
    hw = detect_compute_capabilities()
    console.print("[bold cyan]Asteroid Hunter — Environment & Catalog Status[/bold cyan]")
    console.print(f"Data dir:        {settings.data_dir}")
    console.print(f"Compute backend: {hw['device_name']} ({hw['cpu_count']} CPUs)")
    console.print(f"Cache cap:       {settings.cache_max_bytes / (1024**3):.2f} GB")
    with CatalogStore(settings.db_path) as store:
        stats = store.summary_stats()
    console.print(f"Catalog counts:  {stats['counts']}")
    if stats["by_source"]:
        console.print(f"By source:       {stats['by_source']}")


@app.command("scan-surveys")
def scan_surveys(
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
    limit: int = typer.Option(30, help="Max objects per survey source"),
    no_fink: bool = typer.Option(False, help="Skip Fink LSST/ZTF broker"),
) -> None:
    """Run Track 1 scan across JPL Scout, MPC NEOCP, JPL Sentry/SBDB, and Fink Rubin/ZTF."""
    settings = _load_settings(data_dir)
    with CatalogStore(settings.db_path) as store:
        summary = run_survey_scan(settings, store, include_fink=not no_fink, limit=limit)
        top = store.list_candidates(limit=15)

    console.print(f"[green]Survey scan complete:[/green] {summary['sources']}")
    if summary["errors"]:
        for err in summary["errors"]:
            console.print(f"[yellow]Warning:[/yellow] {err}")

    tbl = Table(title="Top City-Killer Candidates (Track 1)")
    for col in ("Score", "Designation", "Source", "Class", "Diam (m)", "Energy (Mt)", "Status"):
        tbl.add_column(col)
    for c in top:
        tbl.add_row(
            f"{c.city_killer_score:.1f}",
            c.designation,
            c.source_system,
            c.orbit_class_est,
            f"{c.diam_nom_m:.0f}" if c.diam_nom_m else "—",
            f"{c.impact_energy_mt:.1f}" if c.impact_energy_mt else "—",
            c.triage_status,
        )
    console.print(tbl)


@app.command("search-mast")
def search_mast(
    mission: str = typer.Option("JWST", help="Mission: JWST or ROMAN"),
    max_ecliptic_lat: float = typer.Option(15.0, help="Max |ecliptic latitude| in degrees"),
    limit: int = typer.Option(15, help="Max results to return"),
    download: bool = typer.Option(False, help="Download targeted L2 frames into LRU cache"),
    max_files: int = typer.Option(2, help="Max frames to download if --download is set"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Query STScI MAST for public ecliptic JWST (MIRI/NIRCam) or Roman WFI observations."""
    settings = _load_settings(data_dir)
    mast = MASTClient(settings)
    rows = mast.search_ecliptic_observations(
        mission=mission, max_ecliptic_lat_deg=max_ecliptic_lat, limit=limit
    )

    tbl = Table(title=f"MAST Public Ecliptic Observations ({mission.upper()})")
    for col in ("Obs ID", "Instrument", "Filter", "Target", "RA", "Dec", "Ecl. Lat"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(
            r.obs_id[:28],
            r.instrument,
            r.filters,
            r.target_name[:22],
            f"{r.ra_deg:.3f}",
            f"{r.dec_deg:+.3f}",
            f"{r.ecliptic_lat_deg:+.2f}°",
        )
    console.print(tbl)

    if download and rows:
        obs_ids = [r.obs_id for r in rows[:3]]
        files = mast.download_targeted_products(obs_ids, mission=mission, max_files=max_files)
        console.print(f"[green]Cached {len(files)} file(s):[/green] {[str(f) for f in files]}")
        console.print(f"Cache stats: {mast.cache.stats()}")


@app.command("detect-images")
def detect_images(
    image_dir: Path = typer.Argument(..., help="Directory containing JWST .fits or Roman .asdf frames"),
    method: str = typer.Option("both", help="Detector: diff, shift_stack, or both"),
    no_xmatch: bool = typer.Option(False, help="Disable online SkyBoT/Horizons cross-match"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Run Track 2 moving-object detection on a directory of calibrated FITS/ASDF exposures."""
    settings = _load_settings(data_dir)
    paths = sorted(
        [
            p
            for p in image_dir.iterdir()
            if p.is_file() and p.name.lower().endswith((".fits", ".fit", ".fits.gz", ".asdf"))
        ]
    )
    if len(paths) < 2:
        console.print(f"[red]Need at least 2 FITS/ASDF frames in {image_dir}[/red]")
        raise typer.Exit(code=1)

    with CatalogStore(settings.db_path) as store:
        cands = run_image_detection(
            paths, settings, store, method=method, xmatch=not no_xmatch, id_prefix=image_dir.name
        )
    console.print(f"[green]Recovered {len(cands)} moving-object candidate(s) from {len(paths)} frames.[/green]")
    for c in cands:
        console.print(
            f"  • {c.designation} | Score {c.city_killer_score:.1f} | "
            f"Diam ~{c.diam_nom_m or 0:.0f} m ({c.size_method}) | Class {c.orbit_class_est}"
        )


@app.command()
def report(
    output_html: Path = typer.Option(Path("outputs/vetting_report.html"), help="Destination HTML file"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Generate a self-contained interactive HTML vetting dashboard from DuckDB."""
    settings = _load_settings(data_dir)
    with CatalogStore(settings.db_path) as store:
        generate_vetting_report(store, output_path=output_html, live_server_mode=False)
        pq = store.export_parquet(settings.exports_dir / "parquet")
    console.print(f"[green]HTML vetting report written to:[/green] {output_html.resolve()}")
    console.print(f"[cyan]Parquet tables exported to:[/cyan] {list(pq.values())[0].parent}")


@app.command("export-ades")
def export_ades_cmd(
    candidate_id: str = typer.Argument(..., help="Candidate ID in DuckDB catalog"),
    fmt: str = typer.Option("psv", help="ADES format: psv or xml"),
    output: Optional[Path] = typer.Option(None, help="Optional output file path"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Export candidate astrometry in IAU Minor Planet Center ADES (PSV/XML) format."""
    settings = _load_settings(data_dir)
    with CatalogStore(settings.db_path) as store:
        cand = store.get_candidate(candidate_id)
        if cand is None:
            console.print(f"[red]Candidate not found:[/red] {candidate_id}")
            raise typer.Exit(code=1)
        obs = store.get_observations_for_tracklet(cand.tracklet_id) if cand.tracklet_id else []

    text = export_ades_xml(cand, obs) if fmt.lower() == "xml" else export_ades_psv(cand, obs)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Exported ADES ({fmt.upper()}) to {output}[/green]")
    else:
        console.print(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8080, help="Bind port"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Launch the local FastAPI interactive vetting & triage dashboard."""
    import uvicorn
    from asteroid_hunter.dashboard.server import create_app

    settings = _load_settings(data_dir)
    web_app = create_app(settings)
    console.print(f"[bold green]Serving Asteroid Hunter triage UI at http://{host}:{port}[/bold green]")
    uvicorn.run(web_app, host=host, port=port)


@app.command("demo-live")
def demo_live(
    output_html: Path = typer.Option(
        Path("outputs/vetting_report.html"), help="Destination HTML vetting report"
    ),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Run an end-to-end live demonstration combining Track 1 (Rubin/JPL/MPC) + Track 2 (JWST/Roman)."""
    settings = _load_settings(data_dir)
    console.print("[bold cyan]1/4 Running Track 1 live survey scan (JPL Scout, MPC NEOCP, SBDB, Sentry, Fink)...[/bold cyan]")
    with CatalogStore(settings.db_path) as store:
        t1 = run_survey_scan(settings, store, limit=25)
        console.print(f"  Track 1 ingested: {t1['sources']}")
        if t1["errors"]:
            console.print(f"  [yellow]Warnings:[/yellow] {t1['errors']}")

        console.print("[bold cyan]2/4 Running Track 2 injection-recovery (JWST MIRI FITS + Roman WFI ASDF)...[/bold cyan]")
        synth_jwst_dir = settings.data_dir / "synthetic_jwst_miri"
        jwst_paths, jwst_truth = generate_synthetic_jwst_miri_sequence(synth_jwst_dir)
        jwst_cands = run_image_detection(
            jwst_paths,
            settings,
            store,
            method="shift_stack",
            xmatch=False,
            vx_range_px_hr=(0.0, 24.0),
            vy_range_px_hr=(-16.0, 4.0),
            id_prefix="jwst_miri",
        )
        console.print(
            f"  JWST MIRI Shift-and-Stack: recovered {len(jwst_cands)} target(s) "
            f"(injected {jwst_truth.diameter_m:.0f} m NEO at single-frame SNR {jwst_truth.single_frame_snr:.1f})"
        )

        synth_roman_dir = settings.data_dir / "synthetic_roman_wfi"
        roman_paths, roman_truth = generate_synthetic_roman_wfi_sequence(synth_roman_dir)
        roman_cands = run_image_detection(
            roman_paths,
            settings,
            store,
            method="diff",
            xmatch=False,
            id_prefix="roman_wfi",
        )
        console.print(
            f"  Roman WFI ASDF (gwcs) Diff-Linker: recovered {len(roman_cands)} target(s) "
            f"(injected fast {roman_truth.diameter_m:.0f} m NEO)"
        )

        console.print("[bold cyan]3/4 Querying live MAST archive for ecliptic JWST & Roman observations...[/bold cyan]")
        mast = MASTClient(settings)
        mast_rows = []
        for mission in ("JWST", "ROMAN"):
            try:
                found = mast.search_ecliptic_observations(mission=mission, limit=6)
                mast_rows.extend([asdict(r) for r in found])
                console.print(f"  MAST {mission}: found {len(found)} public ecliptic observation(s)")
            except Exception as exc:
                console.print(f"  [yellow]MAST {mission} query skipped:[/yellow] {exc}")

        console.print("[bold cyan]4/4 Generating interactive HTML vetting report & Parquet exports...[/bold cyan]")
        generate_vetting_report(
            store, output_path=output_html, live_server_mode=False, mast_summary=mast_rows
        )
        pq = store.export_parquet(settings.exports_dir / "parquet")
        stats = store.summary_stats()

    console.print(f"[bold green]Done![/bold green] Total catalog candidates: {stats['counts']['candidates']}")
    console.print(f"Interactive HTML report: {output_html.resolve()}")
    console.print(f"Parquet export dir:      {list(pq.values())[0].parent}")


@app.command("scan-mining")
def scan_mining(
    profile: str = typer.Option("balanced", help="Ranking profile: balanced, metals, or water"),
    max_dv: float = typer.Option(10.0, help="Max NHATS round-trip delta-v (km/s)"),
    max_dur: int = typer.Option(450, help="Max NHATS mission duration (days)"),
    max_enrich: int = typer.Option(
        115, help="Max targets to deeply enrich with SsODNet radar/JWST/Lambert (all 49 X/M/E/P always included)"
    ),
    porkchop_top_n: int = typer.Option(14, help="Number of top targets to compute full Lambert porkchop grids for"),
    no_jwst: bool = typer.Option(False, help="Skip MAST JWST spectrum archive lookup"),
    output_html: Optional[Path] = typer.Option(
        Path("outputs/mining_report.html"), help="Destination HTML mining dashboard"
    ),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Run full Aim 2 scan across all ~1,394 SBDB characterized NEOs + NHATS + SsODNet planetary radar + JWST + Lambert."""
    settings = _load_settings(data_dir)
    prof = profile.lower().strip()
    if prof not in {"balanced", "metals", "water"}:
        console.print(f"[red]Invalid profile '{profile}'. Use: balanced, metals, or water.[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[bold cyan]Running Aim 2 Full-Catalog Mining Scan (profile={prof}) "
        "(1,394 SBDB NEOs + NHATS + SsODNet Planetary Radar + MAST JWST + Lambert 2027-2036)...[/bold cyan]"
    )
    with CatalogStore(settings.db_path) as store:
        summary = run_mining_scan(
            settings,
            store,
            max_dv_km_s=max_dv,
            max_dur_days=max_dur,
            max_enrich=max_enrich,
            porkchop_top_n=porkchop_top_n,
            check_jwst=not no_jwst,
        )
        top = store.list_mining_prospects(profile=prof, limit=20)
        if output_html is not None:
            generate_mining_report(store, output_path=output_html, scan_meta=summary, default_profile=prof)
        pq = store.export_parquet(settings.exports_dir / "parquet")

    console.print(
        f"[green]Aim 2 full scan complete:[/green] "
        f"SBDB characterized={summary['sbdb_characterized_pool']} (X/M/E/P={summary['sbdb_xm_total_screened']}), "
        f"NHATS pool={summary['nhats_accessible_pool']}, "
        f"Enriched={summary['enriched_prospects']}, "
        f"1D Spectra={summary.get('smass_1d_spectra_count', 0)}, "
        f"Radar-measured={summary['radar_measured_count']} (confirmed metal={summary['radar_confirmed_metal_count']}), "
        f"Windows={summary['launch_windows_stored']}, "
        f"JWST={summary['jwst_spectra_linked']}"
    )
    console.print(f"By resource tier: {summary['by_tier']}")
    if summary["errors"]:
        for err in summary["errors"]:
            console.print(f"[yellow]Warning:[/yellow] {err}")

    score_label = {"metals": "Metals", "water": "Water"}.get(prof, "Balanced")
    tbl = Table(title=f"Top Asteroid Mining Prospects — Profile: {score_label.upper()}")
    for col in (score_label, "Asteroid", "Tier", "Taxonomy", "Radar σ/μc", "PGM ppm", "Best Δv", "Next Win", "Cred"):
        tbl.add_column(col)
    for p in top:
        sc = {"metals": p.metals_score, "water": p.water_score}.get(prof, p.mining_score)
        rad_str = (
            f"{p.radar_albedo:.2f}/{p.radar_cpr:.2f}"
            if (p.radar_albedo is not None and p.radar_cpr is not None)
            else (
                f"{p.radar_albedo:.2f}/—"
                if p.radar_albedo is not None
                else (f"—/{p.radar_cpr:.2f}" if p.radar_cpr is not None else "—")
            )
        )
        if p.radar_metal_confirmed:
            rad_str = f"* {rad_str}"
        tbl.add_row(
            f"{sc:.1f}",
            p.fullname[:25],
            p.resource_tier,
            p.tax_class[:22],
            rad_str,
            f"{p.pgm_ppm_nom:.1f}" if p.pgm_ppm_nom > 0 else "—",
            f"{p.best_dv_km_s:.2f}" if p.best_dv_km_s is not None else "—",
            p.best_launch_utc or "—",
            f"{p.composition_confidence:.0f}%",
        )
    console.print(tbl)
    if output_html is not None:
        console.print(f"[green]Mining dashboard written to:[/green] {output_html.resolve()}")
    console.print(f"[cyan]Parquet tables exported to:[/cyan] {list(pq.values())[0].parent}")


@app.command("mining-report")
def mining_report(
    profile: str = typer.Option("balanced", help="Default dashboard profile: balanced, metals, or water"),
    output_html: Path = typer.Option(
        Path("outputs/mining_report.html"), help="Destination HTML mining dashboard"
    ),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Regenerate the Aim 2 interactive HTML mining prospecting dashboard from DuckDB."""
    settings = _load_settings(data_dir)
    with CatalogStore(settings.db_path) as store:
        generate_mining_report(store, output_path=output_html, default_profile=profile.lower().strip())
        pq = store.export_parquet(settings.exports_dir / "parquet")
    console.print(f"[green]Mining HTML dashboard written to:[/green] {output_html.resolve()}")
    console.print(f"[cyan]Parquet tables exported to:[/cyan] {list(pq.values())[0].parent}")


@app.command("mission-plan")
def mission_plan(
    designation: str = typer.Argument(..., help="Asteroid designation (e.g. 433953, 6178, 363067, 101955)"),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Print detailed 1D spectroscopy, launch-vehicle payloads, round-trip Δv, and 2027-2032 recon windows."""
    import json

    settings = _load_settings(data_dir)
    with CatalogStore(settings.db_path) as store:
        matches = [
            p
            for p in store.list_mining_prospects(limit=500)
            if p.designation.lower() == designation.strip().lower()
            or designation.strip().lower() in p.fullname.lower()
        ]
    if not matches:
        console.print(f"[red]Prospect '{designation}' not found in DuckDB. Run `asteroid-hunter scan-mining` first.[/red]")
        raise typer.Exit(code=1)

    p = matches[0]
    console.print(f"[bold cyan]{p.fullname}[/bold cyan] ({p.resource_tier} | {p.tax_class})")
    console.print(
        f"Scores: Balanced={p.mining_score:.1f} | Metals={p.metals_score:.1f} | Water={p.water_score:.1f} | "
        f"Credibility={p.composition_confidence:.0f}%"
    )
    if p.spectral_analysis_json:
        sa = json.loads(p.spectral_analysis_json)
        console.print(
            f"[green]1D Spectrum ({sa['instrument']}):[/green] {sa['spectral_verdict']} "
            f"(slope={sa['slope_pct_per_um']}%/μm, B0.7={sa['band_07um_depth_pct']}%, "
            f"B1={sa['band_1um_depth_pct']}%, B2={sa['band_2um_depth_pct']}%)"
        )
    if p.mission_plan_json:
        mp = json.loads(p.mission_plan_json)
        tbl = Table(title="Delivered Prospecting / Mining Payload by Launch Vehicle")
        for col in ("Vehicle", "C3 Injected (kg)", "Chemical Delivered (kg)", "SEP Delivered (kg)"):
            tbl.add_column(col)
        for v in mp.get("vehicle_payloads") or []:
            tbl.add_row(
                v["vehicle"],
                f"{v['injected_mass_kg']:,.0f}",
                f"{v['delivered_chem_kg']:,.0f}",
                f"{v['delivered_sep_kg']:,.0f}",
            )
        console.print(tbl)
        if mp.get("roundtrip"):
            rt = mp["roundtrip"]
            console.print(
                f"[bold green]Round-Trip Return:[/bold green] Depart {rt['outbound_depart_utc']} → Stay {rt['stay_days']}d → "
                f"Return {rt['return_depart_utc']} → Earth {rt['return_arrive_utc']} "
                f"(Total Δv={rt['dv_roundtrip_km_s']} km/s, Entry={rt['earth_entry_km_s']} km/s)"
            )
        console.print(
            f"[cyan]2027–2032 Recon:[/cyan] Close Approach {mp.get('best_close_approach_utc')} "
            f"(Δ={mp.get('min_earth_dist_au')} AU, Goldstone est. SNR={mp.get('goldstone_snr_est')} [{mp.get('goldstone_feasibility')}])"
        )
        console.print(f"[cyan]Best JWST FOR Window (85°–135°):[/cyan] {mp.get('jwst_best_window') or '—'}")
        console.print(f"[cyan]Best Ground / IRTF SpeX Window:[/cyan] {mp.get('irtf_spex_window') or '—'}")


@app.command("batch-hunt")
def batch_hunt(
    mission: str = typer.Option("JWST", help="Mission: JWST or ROMAN"),
    max_ecliptic_lat: float = typer.Option(12.0, help="Max |ecliptic latitude| in degrees"),
    max_visits: int = typer.Option(8, help="Max multi-exposure MAST visits to scan"),
    min_exposures: int = typer.Option(4, help="Min exposures required per visit"),
    max_frames: int = typer.Option(8, help="Max frames to download per visit"),
    method: str = typer.Option("both", help="Detector: diff, shift_stack, or both"),
    no_xmatch: bool = typer.Option(False, help="Skip online SkyBoT/Horizons cross-match"),
    output_html: Path = typer.Option(
        Path("outputs/batch_vetting_report.html"), help="Destination HTML vetting report"
    ),
    data_dir: Optional[Path] = typer.Option(None, help="Override data directory"),
) -> None:
    """Run Aim 1 turnkey GPU/CPU batch hunt across multiple public ecliptic JWST/Roman visits."""
    from asteroid_hunter.batch_hunt import run_batch_hunt

    settings = _load_settings(data_dir)
    console.print(
        f"[bold cyan]Starting Aim 1 Batch Hunt ({mission.upper()}, up to {max_visits} ecliptic visits)...[/bold cyan]"
    )
    with CatalogStore(settings.db_path) as store:
        res = run_batch_hunt(
            settings,
            store,
            mission=mission,
            max_ecliptic_lat_deg=max_ecliptic_lat,
            max_visits=max_visits,
            min_exposures_per_visit=min_exposures,
            max_frames_per_visit=max_frames,
            method=method,
            xmatch=not no_xmatch,
            output_html=output_html,
        )
    console.print(
        f"[green]Batch hunt complete on {res['device']}:[/green] "
        f"scanned {res['visits_scanned']}/{res['visits_found']} visits, "
        f"recovered {res['total_candidates']} candidate(s) ({res['uncataloged_candidates']} uncataloged)"
    )
    if res["ades_exported"]:
        console.print(f"[cyan]Exported {len(res['ades_exported'])} MPC ADES packet(s)[/cyan]")
    console.print(f"[green]Vetting dashboard:[/green] {output_html.resolve()}")

