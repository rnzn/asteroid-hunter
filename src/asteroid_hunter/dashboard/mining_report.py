"""Self-contained interactive HTML Aim 2 Asteroid Mining Prospecting Dashboard (zero external CDN)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import LaunchWindowRecord, MiningProspectRecord, SpectrumRecord


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _serialize_prospect(
    p: MiningProspectRecord,
    windows: list[LaunchWindowRecord],
    spectra: list[SpectrumRecord],
) -> dict[str, Any]:
    return {
        "designation": p.designation,
        "fullname": p.fullname,
        "resource_tier": p.resource_tier,
        "tax_class": p.tax_class,
        "albedo_pv": p.albedo_pv,
        "diameter_m": p.diameter_m,
        "rot_period_hr": p.rot_period_hr,
        "density_kg_m3": p.density_kg_m3,
        "radar_albedo": p.radar_albedo,
        "radar_cpr": p.radar_cpr,
        "radar_metal_confirmed": p.radar_metal_confirmed,
        "orbit_condition_code": p.orbit_condition_code,
        "h_mag": p.h_mag,
        "a_au": p.a_au,
        "e": p.e,
        "inc_deg": p.inc_deg,
        "earth_moid_au": p.earth_moid_au,
        "composition_confidence": p.composition_confidence,
        "resource_value_score": p.resource_value_score,
        "accessibility_score": p.accessibility_score,
        "feasibility_score": p.feasibility_score,
        "mining_score": p.mining_score,
        "metals_score": p.metals_score,
        "water_score": p.water_score,
        "best_dv_km_s": p.best_dv_km_s,
        "sh_dv_km_s": p.sh_dv_km_s,
        "best_launch_utc": p.best_launch_utc,
        "best_arrive_utc": p.best_arrive_utc,
        "best_tof_days": p.best_tof_days,
        "best_c3_km2_s2": p.best_c3_km2_s2,
        "best_dv_source": p.best_dv_source,
        "n_viable_trajectories": p.n_viable_trajectories,
        "synodic_period_yr": p.synodic_period_yr,
        "water_mass_frac_pct": p.water_mass_frac_pct,
        "metal_mass_frac_pct": p.metal_mass_frac_pct,
        "pgm_ppm_nom": p.pgm_ppm_nom,
        "pgm_ppm_low": p.pgm_ppm_low,
        "pgm_ppm_high": p.pgm_ppm_high,
        "total_mass_tonnes": p.total_mass_tonnes,
        "est_water_tonnes": p.est_water_tonnes,
        "est_metal_tonnes": p.est_metal_tonnes,
        "est_nickel_tonnes": p.est_nickel_tonnes,
        "est_cobalt_tonnes": p.est_cobalt_tonnes,
        "est_pgm_tonnes": p.est_pgm_tonnes,
        "spin_feasibility": p.spin_feasibility,
        "has_jwst_spectrum": p.has_jwst_spectrum,
        "next_obs_window": p.next_obs_window,
        "radar_obs_window": p.radar_obs_window,
        "evidence_summary": p.evidence_summary,
        "references": _safe_json_loads(p.references_json, []),
        "caveats": _safe_json_loads(p.caveats_json, []),
        "porkchop": _safe_json_loads(p.porkchop_json, None),
        "spectral_analysis": _safe_json_loads(p.spectral_analysis_json, None),
        "mission_plan": _safe_json_loads(p.mission_plan_json, None),
        "windows": [
            {
                "depart_utc": w.depart_utc,
                "arrive_utc": w.arrive_utc,
                "delta_v_km_s": w.delta_v_km_s,
                "tof_days": w.tof_days,
                "mission_type": w.mission_type,
                "source_model": w.source_model,
            }
            for w in windows
        ],
        "spectra": [
            {
                "instrument": s.instrument,
                "source_ref": s.source_ref,
            }
            for s in spectra
        ],
    }


def generate_mining_report(
    store: CatalogStore,
    output_path: Path | str | None = None,
    *,
    scan_meta: dict[str, Any] | None = None,
    default_profile: str = "balanced",
    limit: int = 200,
) -> str:
    """Build a self-contained interactive HTML Aim 2 Mining Prospecting Dashboard."""
    prof = default_profile if default_profile in {"balanced", "metals", "water"} else "balanced"
    prospects = store.list_mining_prospects(profile=prof, limit=limit)
    all_windows = store.list_all_launch_windows()
    win_by_des: dict[str, list[LaunchWindowRecord]] = {}
    for w in all_windows:
        win_by_des.setdefault(w.designation, []).append(w)

    items = [
        _serialize_prospect(p, win_by_des.get(p.designation, []), store.get_spectra(p.designation))
        for p in prospects
    ]

    data_blob = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "default_profile": prof,
        "scan_meta": scan_meta or {},
        "prospects": items,
    }
    json_safe = json.dumps(data_blob).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Asteroid Hunter — Aim 2 Multi-Commodity Mining Prospecting Dashboard</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #121a30;
    --panel-2: #18233f;
    --border: #263458;
    --text: #e6edf7;
    --muted: #93a4c3;
    --water: #38bdf8;
    --metal: #f59e0b;
    --silicate: #a78bfa;
    --recon: #94a3b8;
    --ok: #10b981;
    --danger: #f43f5e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    padding: 18px 24px;
    background: linear-gradient(135deg, #0f172a 0%, #172554 55%, #1e1b4b 100%);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }}
  header h1 {{
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  header .sub {{
    color: var(--muted);
    font-size: 13px;
    margin-top: 3px;
  }}
  .profile-bar {{
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
  }}
  .prof-btn {{
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s;
  }}
  .prof-btn:hover {{ color: var(--text); border-color: #475569; }}
  .prof-btn.active-balanced {{ background: rgba(167, 139, 250, 0.2); border-color: var(--silicate); color: #ede9fe; }}
  .prof-btn.active-metals {{ background: rgba(245, 158, 11, 0.22); border-color: var(--metal); color: #fef3c7; }}
  .prof-btn.active-water {{ background: rgba(56, 189, 248, 0.2); border-color: var(--water); color: #e0f2fe; }}
  .meta-pill {{
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--water);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }}
  .wrap {{ max-width: 1540px; margin: 0 auto; padding: 18px 22px 40px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
  }}
  .kpi .label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .kpi .hint {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .charts-grid {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 16px;
    margin-bottom: 18px;
  }}
  @media (max-width: 1100px) {{
    .charts-grid {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 16px;
  }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }}
  .card-title {{ font-size: 14px; font-weight: 700; }}
  .card-sub {{ font-size: 12px; color: var(--muted); }}
  .tabs {{ display: flex; gap: 6px; }}
  .tab-btn {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 5px 11px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: rgba(56, 189, 248, 0.16);
    border-color: var(--water);
    color: var(--text);
  }}
  .main-grid {{
    display: grid;
    grid-template-columns: 1.32fr 0.92fr;
    gap: 16px;
    align-items: start;
  }}
  @media (max-width: 1150px) {{
    .main-grid {{ grid-template-columns: 1fr; }}
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
    align-items: center;
  }}
  .controls input, .controls select {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 12.5px;
  }}
  .table-wrap {{
    overflow-x: auto;
    max-height: 760px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
  thead th {{
    position: sticky;
    top: 0;
    background: #16203a;
    color: var(--muted);
    text-align: left;
    padding: 9px 9px;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    z-index: 2;
  }}
  tbody tr {{
    border-bottom: 1px solid rgba(38, 52, 88, 0.55);
    cursor: pointer;
    transition: background 0.12s;
  }}
  tbody tr:hover {{ background: rgba(56, 189, 248, 0.07); }}
  tbody tr.selected {{ background: rgba(56, 189, 248, 0.16); }}
  td {{ padding: 8px 9px; vertical-align: middle; }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    white-space: nowrap;
  }}
  .tier-WATER_VOLATILES {{ background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.45); }}
  .tier-METALS_PGM {{ background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }}
  .tier-SILICATE_ISRU {{ background: rgba(167, 139, 250, 0.16); color: #ddd6fe; border: 1px solid rgba(167, 139, 250, 0.45); }}
  .tier-NEEDS_RECON {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.4); }}
  .jwst-badge {{ background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); margin-left: 4px; }}
  .radar-badge {{ background: rgba(245, 158, 11, 0.24); color: #fde68a; border: 1px solid rgba(245, 158, 11, 0.7); margin-left: 4px; }}
  .spin-BENIGN {{ color: var(--ok); font-weight: 600; }}
  .spin-FAST_MONOLITH {{ color: var(--danger); font-weight: 600; }}
  .spin-SLOW_TUMBLER {{ color: var(--metal); font-weight: 600; }}
  .spin-UNKNOWN {{ color: var(--muted); }}
  .score-pill {{
    font-weight: 800;
    font-size: 13px;
    display: inline-block;
    min-width: 38px;
  }}
  .inspector {{ position: sticky; top: 14px; }}
  .kv-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin: 10px 0;
  }}
  .kv {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .kv .k {{ font-size: 10.5px; color: var(--muted); }}
  .kv .v {{ font-size: 13px; font-weight: 700; margin-top: 2px; }}
  .profile-scores {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 12px 0;
  }}
  .ps-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
  }}
  .ps-card .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; }}
  .ps-card .num {{ font-size: 19px; font-weight: 800; margin-top: 2px; }}
  .section-h {{
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin: 13px 0 6px;
    font-weight: 700;
  }}
  .caveat-box {{
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 12px;
    color: #fde68a;
  }}
  .caveat-box ul {{ margin: 4px 0 0 16px; padding: 0; }}
  .evidence-box {{
    background: rgba(56, 189, 248, 0.07);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 12px;
    color: var(--text);
  }}
  .win-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
    margin-top: 6px;
  }}
  .win-table th, .win-table td {{
    padding: 6px 7px;
    border-bottom: 1px solid rgba(38, 52, 88, 0.6);
    text-align: left;
  }}
  .win-table th {{ color: var(--muted); font-size: 10.5px; text-transform: uppercase; }}
  .svg-box {{ position: relative; width: 100%; }}
  .tooltip {{
    position: fixed;
    pointer-events: none;
    background: #0a0f1e;
    border: 1px solid var(--water);
    color: var(--text);
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    z-index: 99;
    display: none;
    max-width: 300px;
  }}
  .legend-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 6px;
  }}
  .dot {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
  }}
  .pork-select {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 12px;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Asteroid Hunter — Aim 2: Multi-Commodity Asteroid Mining Dashboard</h1>
    <div class="sub">
      Full 1,394-NEO SBDB Screen × Planetary Radar Albedo (σ̂<sub>OC</sub> &amp; μ<sub>c</sub> via IMCCE SsODNet) × NHATS &amp; 2027–2036 Lambert Windows
    </div>
  </div>
  <div class="profile-bar">
    <button class="prof-btn" id="prof-balanced" onclick="setProfile('balanced')">Balanced</button>
    <button class="prof-btn" id="prof-metals" onclick="setProfile('metals')">Metals &amp; PGM Ore</button>
    <button class="prof-btn" id="prof-water" onclick="setProfile('water')">Water &amp; Propellant</button>
    <span class="meta-pill" id="genBadge">Updated —</span>
  </div>
</header>

<div class="wrap">
  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="charts-grid">
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">Accessibility (Δv) vs. Composition Credibility</div>
          <div class="card-sub">Gold rings mark radar-confirmed metallic cores (σ̂<sub>OC</sub> ≥ 0.28, μ<sub>c</sub> ≤ 0.35). Click any point to inspect.</div>
        </div>
      </div>
      <div class="svg-box" id="scatterWrap"></div>
      <div class="legend-row">
        <span><span class="dot" style="background:var(--metal)"></span>Metals / PGM (M &amp; mod-albedo X)</span>
        <span><span class="dot" style="background:var(--water)"></span>Water / Volatiles (C/B/Ch/P)</span>
        <span><span class="dot" style="background:var(--silicate)"></span>Silicate ISRU (S/Q/E)</span>
        <span><span class="dot" style="background:var(--recon)"></span>Needs Recon</span>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="rightChartTitle">2027–2036 Launch Windows</div>
          <div class="card-sub" id="rightChartSub">Top targets in the active commodity profile</div>
        </div>
        <div class="tabs">
          <button class="tab-btn active" id="tabTimeline" onclick="switchRightTab('timeline')">Launch Timeline</button>
          <button class="tab-btn" id="tabPorkchop" onclick="switchRightTab('porkchop')">Porkchop Plot</button>
        </div>
      </div>
      <div id="porkControls" style="display:none; margin-bottom:8px;">
        <label style="font-size:12px; color:var(--muted); margin-right:6px;">Target Porkchop Grid:</label>
        <select id="porkSelect" class="pork-select" onchange="renderPorkchop(this.value)"></select>
      </div>
      <div class="svg-box" id="rightChartWrap"></div>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="card-header">
        <div class="card-title" id="tableTitle">Ranked Asteroid Mining Prospects</div>
        <div class="card-sub" id="matchCount">—</div>
      </div>
      <div class="controls">
        <input type="text" id="searchBox" placeholder="Search asteroid, taxonomy, radar..." oninput="applyFilters()" style="flex:1; min-width:150px;" />
        <select id="tierFilter" onchange="applyFilters()">
          <option value="ALL">All Resource Tiers</option>
          <option value="METALS_PGM">Metals / PGM</option>
          <option value="WATER_VOLATILES">Water / Volatiles</option>
          <option value="SILICATE_ISRU">Silicate ISRU</option>
          <option value="NEEDS_RECON">Needs Recon</option>
        </select>
        <select id="radarFilter" onchange="applyFilters()">
          <option value="ALL">Any Radar Status</option>
          <option value="HAS_RADAR">Has Planetary Radar</option>
          <option value="CONFIRMED_METAL">Radar-Confirmed Metal</option>
        </select>
        <select id="dvFilter" onchange="applyFilters()">
          <option value="99">Any Δv</option>
          <option value="6.0">Δv ≤ 6.0 km/s</option>
          <option value="8.0">Δv ≤ 8.0 km/s</option>
          <option value="10.0">Δv ≤ 10.0 km/s</option>
        </select>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th id="scoreColHead">Score</th>
              <th>Asteroid</th>
              <th>Tier</th>
              <th>Taxonomy</th>
              <th>Radar σ̂ / μc</th>
              <th>PGM (ppm)</th>
              <th>Best Δv</th>
              <th>Next Window</th>
              <th>Cred</th>
            </tr>
          </thead>
          <tbody id="prospectBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card inspector" id="inspectorPanel">
      <div class="card-sub">Select an asteroid from the table or scatter plot to inspect planetary radar albedos, PGM/water assays, caveats, and 2027–2036 launch windows.</div>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = {json_safe};
const TIER_COLORS = {{
  WATER_VOLATILES: "#38bdf8",
  METALS_PGM: "#f59e0b",
  SILICATE_ISRU: "#a78bfa",
  NEEDS_RECON: "#94a3b8"
}};
const TIER_LABELS = {{
  WATER_VOLATILES: "Water / Volatiles",
  METALS_PGM: "Metals / PGM",
  SILICATE_ISRU: "Silicate ISRU",
  NEEDS_RECON: "Needs Recon"
}};

let activeProfile = DATA.default_profile || "balanced";
let filtered = [...DATA.prospects];
let selectedDes = DATA.prospects.length ? DATA.prospects[0].designation : null;
let rightTab = "timeline";

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function profileScore(p) {{
  if (activeProfile === "metals") return p.metals_score ?? p.mining_score ?? 0;
  if (activeProfile === "water") return p.water_score ?? p.mining_score ?? 0;
  return p.mining_score ?? 0;
}}

function fmtTonnes(t) {{
  if (t == null || isNaN(t)) return "—";
  if (t >= 1e9) return (t / 1e9).toFixed(2) + " Gt";
  if (t >= 1e6) return (t / 1e6).toFixed(2) + " Mt";
  if (t >= 1e3) return (t / 1e3).toFixed(1) + " kt";
  return t.toFixed(1) + " t";
}}

function showTip(evt, html) {{
  const tip = document.getElementById("tooltip");
  tip.innerHTML = html;
  tip.style.display = "block";
  const x = Math.min(window.innerWidth - 310, evt.clientX + 14);
  const y = Math.min(window.innerHeight - 150, evt.clientY + 14);
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}}
function hideTip() {{ document.getElementById("tooltip").style.display = "none"; }}

function initKPIs() {{
  document.getElementById("genBadge").textContent = "Updated " + DATA.generated_utc;
  const ps = DATA.prospects;
  const metals = ps.filter(p => p.resource_tier === "METALS_PGM").length;
  const radarMeasured = ps.filter(p => p.radar_albedo != null || p.radar_cpr != null).length;
  const radarMetal = ps.filter(p => p.radar_metal_confirmed).length;
  const waterHi = ps.filter(p => p.resource_tier === "WATER_VOLATILES" && p.composition_confidence >= 60).length;
  const spec1d = ps.filter(p => p.spectral_analysis && p.spectral_analysis.wavelength_um).length;
  const sbdbTotal = DATA.scan_meta.sbdb_characterized_pool || ps.length;
  const xmTotal = DATA.scan_meta.sbdb_xm_total_screened || "—";

  const cards = [
    ["SBDB NEOs Screened", sbdbTotal, `${{ps.length}} deeply enriched (all ${{xmTotal}} X/M/E/P)`, "#e6edf7"],
    ["Metals / PGM Targets", metals, `${{radarMetal}} radar-confirmed metallic cores`, "var(--metal)"],
    ["1D Spectra Fitted", spec1d, "MIT SMASS / IRTF SpeX 0.4–2.5 μm", "#6ee7b7"],
    ["Planetary Radar Cross-Match", radarMeasured, "Arecibo / Goldstone σ̂_OC & μ_c", "#fde68a"],
    ["Credible Water Targets", waterHi, "Hydrated C/B/Ch/P (cred ≥ 60%)", "var(--water)"],
    ["2027–2036 Windows", ps.reduce((a, p) => a + (p.windows?.length || 0), 0), "Future NHATS + 2-Body Lambert", "var(--silicate)"]
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map(([l, v, h, c]) => `
    <div class="kpi">
      <div class="label">${{l}}</div>
      <div class="val" style="color:${{c}}">${{v}}</div>
      <div class="hint">${{h}}</div>
    </div>
  `).join("");

  const porkOpts = ps.filter(p => p.porkchop && p.porkchop.dv_grid);
  document.getElementById("porkSelect").innerHTML = porkOpts
    .map(p => `<option value="${{esc(p.designation)}}">${{esc(p.fullname)}} (${{TIER_LABELS[p.resource_tier]}}, Δv ${{p.best_dv_km_s?.toFixed(2) ?? "?"}} km/s)</option>`)
    .join("");
}}

function setProfile(prof) {{
  activeProfile = prof;
  ["balanced", "metals", "water"].forEach(k => {{
    const btn = document.getElementById("prof-" + k);
    btn.className = "prof-btn" + (k === prof ? " active-" + k : "");
  }});
  const label = prof === "metals" ? "Metals & PGM Score" : (prof === "water" ? "Water / Propellant Score" : "Balanced Score");
  document.getElementById("scoreColHead").textContent = label;
  document.getElementById("tableTitle").textContent = "Ranked Asteroid Prospects — " + label;
  applyFilters();
}}

function renderScatter() {{
  const W = 580, H = 290, padL = 48, padR = 22, padT = 18, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const minDv = 3.5, maxDv = 12.5;
  const xOf = dv => padL + ((Math.max(minDv, Math.min(maxDv, dv)) - minDv) / (maxDv - minDv)) * plotW;
  const yOf = c => padT + (1 - Math.max(0, Math.min(100, c)) / 100) * plotH;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; display:block;">`;
  const swX = xOf(3.5), swW = xOf(7.5) - xOf(3.5), swY = yOf(100), swH = yOf(60) - yOf(100);
  svg += `<rect x="${{swX}}" y="${{swY}}" width="${{swW}}" height="${{swH}}" fill="rgba(16,185,129,0.08)" stroke="rgba(16,185,129,0.35)" stroke-dasharray="4 3" rx="4"/>`;
  svg += `<text x="${{swX + 6}}" y="${{swY + 13}}" fill="#6ee7b7" font-size="10" font-weight="600">HIGH-CREDIBILITY ACCESSIBLE ZONE</text>`;

  for (let dv = 4; dv <= 12; dv += 1) {{
    const x = xOf(dv);
    svg += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H - padB}}" stroke="#202d4d" stroke-width="1"/>`;
    svg += `<text x="${{x}}" y="${{H - padB + 15}}" fill="#93a4c3" font-size="10.5" text-anchor="middle">${{dv}}</text>`;
  }}
  for (let c = 0; c <= 100; c += 25) {{
    const y = yOf(c);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#202d4d" stroke-width="1"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a4c3" font-size="10.5" text-anchor="end">${{c}}%</text>`;
  }}
  svg += `<text x="${{padL + plotW / 2}}" y="${{H - 6}}" fill="#93a4c3" font-size="11" text-anchor="middle">Best Future Transfer Δv (km/s) — Lower is Easier to Reach</text>`;
  svg += `<text x="14" y="${{padT + plotH / 2}}" fill="#93a4c3" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${{padT + plotH / 2}})">Composition Credibility</text>`;

  const topSet = new Set(filtered.slice(0, 6).map(p => p.designation));
  filtered.forEach(p => {{
    if (p.best_dv_km_s == null) return;
    const cx = xOf(p.best_dv_km_s);
    const cy = yOf(p.composition_confidence);
    const col = TIER_COLORS[p.resource_tier] || "#94a3b8";
    const isSel = p.designation === selectedDes;
    const r = isSel ? 7.5 : (p.radar_metal_confirmed ? 6.5 : 4.8);
    const stroke = isSel ? "#ffffff" : (p.radar_metal_confirmed ? "#fef08a" : "#0b1020");
    const sw = isSel ? 2.2 : (p.radar_metal_confirmed ? 2.0 : 1.0);
    const radLine = p.radar_albedo != null ? `<br/>Radar σ̂_OC: <b>${{p.radar_albedo.toFixed(2)}}</b>` + (p.radar_cpr != null ? ` | CPR μ_c: ${{p.radar_cpr.toFixed(2)}}` : "") : "";
    const tipHtml = `<b>${{esc(p.fullname)}}</b><br/>Tier: ${{TIER_LABELS[p.resource_tier]}}<br/>Tax: ${{esc(p.tax_class)}}${{radLine}}<br/>Δv: ${{p.best_dv_km_s.toFixed(2)}} km/s | Cred: ${{p.composition_confidence}}%<br/>Active Score: <b>${{profileScore(p).toFixed(1)}}</b>/100`;
    svg += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{r}}" fill="${{col}}" fill-opacity="0.88" stroke="${{stroke}}" stroke-width="${{sw}}" style="cursor:pointer" onclick="selectTarget('${{esc(p.designation)}}')" onmousemove="showTip(event, '${{tipHtml.replace(/'/g, "\\'")}}')" onmouseout="hideTip()"/>`;
    if (isSel || topSet.has(p.designation) || p.radar_metal_confirmed) {{
      const shortName = p.fullname.split("(")[0].trim().slice(0, 14);
      svg += `<text x="${{(cx + 8).toFixed(1)}}" y="${{(cy + 3).toFixed(1)}}" fill="${{isSel ? '#fff' : '#cbd5e1'}}" font-size="9.2" font-weight="${{isSel ? '700' : '500'}}">${{esc(shortName)}}</text>`;
    }}
  }});
  svg += `</svg>`;
  document.getElementById("scatterWrap").innerHTML = svg;
}}

function dvColor(dv) {{
  if (dv <= 5.0) return "#10b981";
  if (dv <= 6.5) return "#38bdf8";
  if (dv <= 8.5) return "#f59e0b";
  if (dv <= 10.5) return "#f97316";
  return "#f43f5e";
}}

function renderTimeline() {{
  const top = filtered.filter(p => p.windows && p.windows.length).slice(0, 11);
  const W = 640, rowH = 23, padL = 138, padR = 18, padT = 18, padB = 30;
  const H = Math.max(220, padT + padB + top.length * rowH);
  const plotW = W - padL - padR;
  const minYear = 2027, maxYear = 2036.5;

  function dateToX(iso) {{
    const parts = String(iso || "").split("-");
    const yr = Number(parts[0]) + ((Number(parts[1]) || 1) - 1) / 12 + ((Number(parts[2]) || 1) - 1) / 365.25;
    if (isNaN(yr) || yr < minYear || yr > maxYear) return null;
    return padL + ((yr - minYear) / (maxYear - minYear)) * plotW;
  }}

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; display:block;">`;
  for (let y = 2027; y <= 2036; y++) {{
    const x = padL + ((y - minYear) / (maxYear - minYear)) * plotW;
    svg += `<line x1="${{x.toFixed(1)}}" y1="${{padT}}" x2="${{x.toFixed(1)}}" y2="${{H - padB}}" stroke="#202d4d" stroke-width="1"/>`;
    svg += `<text x="${{x.toFixed(1)}}" y="${{H - 10}}" fill="#93a4c3" font-size="10.5" text-anchor="middle">${{y}}</text>`;
  }}

  top.forEach((p, idx) => {{
    const cy = padT + idx * rowH + rowH / 2;
    const isSel = p.designation === selectedDes;
    if (isSel) {{
      svg += `<rect x="2" y="${{cy - rowH / 2 + 1}}" width="${{W - 4}}" height="${{rowH - 2}}" fill="rgba(56,189,248,0.12)" rx="4"/>`;
    }}
    svg += `<line x1="${{padL}}" y1="${{cy}}" x2="${{W - padR}}" y2="${{cy}}" stroke="rgba(38,52,88,0.55)" stroke-width="1"/>`;
    const label = p.fullname.split("(")[0].trim().slice(0, 20);
    svg += `<text x="${{padL - 8}}" y="${{cy + 4}}" fill="${{isSel ? '#fff' : '#cbd5e1'}}" font-size="10.2" font-weight="${{isSel ? '700' : '500'}}" text-anchor="end" style="cursor:pointer" onclick="selectTarget('${{esc(p.designation)}}')">${{esc(label)}}</text>`;

    p.windows.forEach(w => {{
      const x = dateToX(w.depart_utc);
      if (x == null) return;
      const col = dvColor(w.delta_v_km_s);
      const isNhats = w.source_model === "NASA_JPL_NHATS";
      const tipHtml = `<b>${{esc(p.fullname)}}</b><br/>Depart: <b>${{esc(w.depart_utc)}}</b> → Arrive: ${{esc(w.arrive_utc)}}<br/>Δv: <b>${{w.delta_v_km_s.toFixed(2)}} km/s</b> | TOF: ${{w.tof_days}} d<br/>Model: ${{esc(w.source_model)}}`;
      if (isNhats) {{
        svg += `<rect x="${{(x - 4.5).toFixed(1)}}" y="${{(cy - 4.5).toFixed(1)}}" width="9" height="9" transform="rotate(45 ${{x.toFixed(1)}} ${{cy.toFixed(1)}})" fill="${{col}}" stroke="#fff" stroke-width="1" style="cursor:pointer" onclick="selectTarget('${{esc(p.designation)}}')" onmousemove="showTip(event, '${{tipHtml.replace(/'/g, "\\'")}}')" onmouseout="hideTip()"/>`;
      }} else {{
        svg += `<circle cx="${{x.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="4.5" fill="${{col}}" stroke="#0b1020" stroke-width="1" style="cursor:pointer" onclick="selectTarget('${{esc(p.designation)}}')" onmousemove="showTip(event, '${{tipHtml.replace(/'/g, "\\'")}}')" onmouseout="hideTip()"/>`;
      }}
    }});
  }});
  svg += `</svg>`;
  svg += `<div class="legend-row">
    <span>◆ NHATS Round-Trip</span>
    <span>● 2-Body Lambert 1-Way</span>
    <span><span class="dot" style="background:#10b981"></span>≤5.0 km/s</span>
    <span><span class="dot" style="background:#38bdf8"></span>≤6.5</span>
    <span><span class="dot" style="background:#f59e0b"></span>≤8.5</span>
    <span><span class="dot" style="background:#f97316"></span>≤10.5</span>
    <span><span class="dot" style="background:#f43f5e"></span>&gt;10.5</span>
  </div>`;
  document.getElementById("rightChartWrap").innerHTML = svg;
}}

function porkColor(dv) {{
  if (dv == null) return "#0d1426";
  const t = Math.max(0, Math.min(1, (dv - 4.0) / 8.5));
  if (t < 0.25) return "#10b981";
  if (t < 0.45) return "#38bdf8";
  if (t < 0.65) return "#f59e0b";
  if (t < 0.85) return "#f97316";
  return "#7f1d1d";
}}

function renderPorkchop(des) {{
  let p = DATA.prospects.find(x => x.designation === des && x.porkchop);
  if (!p) p = DATA.prospects.find(x => x.porkchop);
  if (!p) {{
    document.getElementById("rightChartWrap").innerHTML = `<div class="card-sub">No Lambert porkchop grid available.</div>`;
    return;
  }}
  document.getElementById("porkSelect").value = p.designation;
  const grid = p.porkchop.dv_grid, dates = p.porkchop.dep_dates, tofs = p.porkchop.tof_days;
  const nRows = tofs.length, nCols = dates.length;
  const W = 640, H = 265, padL = 50, padR = 16, padT = 16, padB = 34;
  const cellW = (W - padL - padR) / nCols, cellH = (H - padT - padB) / nRows;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; display:block;">`;
  for (let r = 0; r < nRows; r++) {{
    const y = padT + (nRows - 1 - r) * cellH;
    svg += `<text x="${{padL - 7}}" y="${{(y + cellH / 2 + 4).toFixed(1)}}" fill="#93a4c3" font-size="10" text-anchor="end">${{tofs[r]}}d</text>`;
    for (let c = 0; c < nCols; c++) {{
      const dv = grid[r][c];
      const x = padL + c * cellW;
      const tipHtml = `<b>${{esc(p.fullname)}}</b><br/>Depart: <b>${{dates[c]}}</b><br/>TOF: <b>${{tofs[r]}} days</b><br/>1-Way Rendezvous Δv: <b>${{dv != null ? dv.toFixed(2) + " km/s" : "N/A"}}</b>`;
      svg += `<rect x="${{x.toFixed(2)}}" y="${{y.toFixed(2)}}" width="${{(cellW + 0.4).toFixed(2)}}" height="${{(cellH + 0.4).toFixed(2)}}" fill="${{porkColor(dv)}}" fill-opacity="${{dv != null ? 0.88 : 0.4}}" onmousemove="showTip(event, '${{tipHtml.replace(/'/g, "\\'")}}')" onmouseout="hideTip()"/>`;
    }}
  }}
  let lastYr = "";
  dates.forEach((d, c) => {{
    const yr = d.slice(0, 4);
    if (yr !== lastYr) {{
      lastYr = yr;
      svg += `<text x="${{(padL + c * cellW).toFixed(1)}}" y="${{H - 12}}" fill="#93a4c3" font-size="10">${{yr}}</text>`;
    }}
  }});
  svg += `<text x="13" y="${{padT + (H - padT - padB) / 2}}" fill="#93a4c3" font-size="10.5" text-anchor="middle" transform="rotate(-90 13 ${{padT + (H - padT - padB) / 2}})">TOF (days)</text>`;
  svg += `</svg>`;
  svg += `<div class="legend-row">
    <span><b>${{esc(p.fullname)}}</b> (2027–2036 Lambert 1-way Δv):</span>
    <span><span class="dot" style="background:#10b981"></span>4.0–6.1 km/s</span>
    <span><span class="dot" style="background:#38bdf8"></span>6.1–7.8</span>
    <span><span class="dot" style="background:#f59e0b"></span>7.8–9.5</span>
    <span><span class="dot" style="background:#f97316"></span>9.5–11.2</span>
    <span><span class="dot" style="background:#7f1d1d"></span>&gt;11.2</span>
  </div>`;
  document.getElementById("rightChartWrap").innerHTML = svg;
}}

function switchRightTab(tab) {{
  rightTab = tab;
  document.getElementById("tabTimeline").classList.toggle("active", tab === "timeline");
  document.getElementById("tabPorkchop").classList.toggle("active", tab === "porkchop");
  document.getElementById("porkControls").style.display = tab === "porkchop" ? "block" : "none";
  if (tab === "timeline") {{
    document.getElementById("rightChartTitle").textContent = "2027–2036 Launch Windows";
    document.getElementById("rightChartSub").textContent = "Top targets in the active commodity profile (◆ NHATS round-trip · ● Lambert 1-way)";
    renderTimeline();
  }} else {{
    document.getElementById("rightChartTitle").textContent = "Lambert Δv Porkchop Heatmap (2027–2036)";
    document.getElementById("rightChartSub").textContent = "Earth-LEO departure date vs. Time-of-Flight";
    renderPorkchop(selectedDes);
  }}
}}

function renderTable() {{
  document.getElementById("matchCount").textContent = `${{filtered.length}} of ${{DATA.prospects.length}} deeply enriched prospects shown`;
  const tbody = document.getElementById("prospectBody");
  tbody.innerHTML = filtered.map(p => {{
    const isSel = p.designation === selectedDes;
    const sc = profileScore(p);
    const scCol = activeProfile === "metals" ? "var(--metal)" : (activeProfile === "water" ? "var(--water)" : "var(--text)");
    const radCell = (p.radar_albedo != null || p.radar_cpr != null)
      ? `${{p.radar_albedo != null ? p.radar_albedo.toFixed(2) : "—"}} / ${{p.radar_cpr != null ? p.radar_cpr.toFixed(2) : "—"}}`
      : "—";
    return `
      <tr class="${{isSel ? "selected" : ""}}" onclick="selectTarget('${{esc(p.designation)}}')">
        <td><span class="score-pill" style="color:${{scCol}}">${{sc.toFixed(1)}}</span></td>
        <td>
          <b>${{esc(p.fullname)}}</b>
          ${{p.radar_metal_confirmed ? `<span class="badge radar-badge">RADAR M</span>` : ""}}
          ${{p.has_jwst_spectrum ? `<span class="badge jwst-badge">JWST</span>` : ""}}
        </td>
        <td><span class="badge tier-${{p.resource_tier}}">${{TIER_LABELS[p.resource_tier] || p.resource_tier}}</span></td>
        <td>${{esc(p.tax_class)}}</td>
        <td style="${{p.radar_metal_confirmed ? 'color:#fde68a;font-weight:700' : ''}}">${{radCell}}</td>
        <td>${{p.pgm_ppm_nom > 0 ? p.pgm_ppm_nom.toFixed(1) + " ppm" : "—"}}</td>
        <td><b>${{p.best_dv_km_s != null ? p.best_dv_km_s.toFixed(2) : "—"}}</b></td>
        <td>${{esc(p.best_launch_utc || "—")}}</td>
        <td>${{p.composition_confidence.toFixed(0)}}%</td>
      </tr>
    `;
  }}).join("");
}}

function renderSpectrumSVG(sa) {{
  if (!sa || !sa.wavelength_um || !sa.wavelength_um.length) return "";
  const wls = sa.wavelength_um, rfs = sa.reflectance;
  const W = 500, H = 165, padL = 40, padR = 14, padT = 14, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const minW = Math.min(0.4, wls[0]), maxW = Math.max(2.5, wls[wls.length - 1]);
  const minR = Math.max(0.4, Math.min(...rfs) - 0.08);
  const maxR = Math.min(2.2, Math.max(...rfs) + 0.08);
  const xOf = w => padL + ((w - minW) / (maxW - minW)) * plotW;
  const yOf = r => padT + (1 - (r - minR) / Math.max(0.15, maxR - minR)) * plotH;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; display:block; background:#0d1426; border:1px solid var(--border); border-radius:8px; margin-top:6px;">`;
  // Diagnostic absorption bands: 0.7 um hydration, 1.0 um Band I silicate, 1.95 um Band II silicate
  const bands = [
    [0.65, 0.75, "rgba(56,189,248,0.16)", "0.7μm H₂O"],
    [0.90, 1.08, "rgba(167,139,250,0.16)", "1μm Sil"],
    [1.82, 2.08, "rgba(167,139,250,0.14)", "2μm Sil"]
  ];
  bands.forEach(([a, b, fill, lbl]) => {{
    if (b >= minW && a <= maxW) {{
      const x1 = xOf(Math.max(minW, a)), x2 = xOf(Math.min(maxW, b));
      svg += `<rect x="${{x1.toFixed(1)}}" y="${{padT}}" width="${{Math.max(2, x2 - x1).toFixed(1)}}" height="${{plotH}}" fill="${{fill}}"/>`;
      svg += `<text x="${{((x1 + x2) / 2).toFixed(1)}}" y="${{padT + 10}}" fill="#93a4c3" font-size="8.5" text-anchor="middle">${{lbl}}</text>`;
    }}
  }});
  for (let w = 0.5; w <= maxW + 0.01; w += 0.5) {{
    const x = xOf(w);
    svg += `<line x1="${{x.toFixed(1)}}" y1="${{padT}}" x2="${{x.toFixed(1)}}" y2="${{H - padB}}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${{x.toFixed(1)}}" y="${{H - 8}}" fill="#93a4c3" font-size="9.5" text-anchor="middle">${{w.toFixed(1)}} μm</text>`;
  }}
  const yMid = yOf(1.0);
  if (yMid >= padT && yMid <= H - padB) {{
    svg += `<line x1="${{padL}}" y1="${{yMid.toFixed(1)}}" x2="${{W - padR}}" y2="${{yMid.toFixed(1)}}" stroke="#334155" stroke-dasharray="3 3" stroke-width="1"/>`;
    svg += `<text x="${{padL - 5}}" y="${{(yMid + 3).toFixed(1)}}" fill="#93a4c3" font-size="9" text-anchor="end">1.0</text>`;
  }}
  const pts = wls.map((w, i) => `${{xOf(w).toFixed(1)}},${{yOf(rfs[i]).toFixed(1)}}`).join(" ");
  svg += `<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="${{pts}}"/>`;
  svg += `</svg>`;

  const pills = [
    sa.slope_pct_per_um != null ? `Slope: <b>${{sa.slope_pct_per_um > 0 ? "+" : ""}}${{sa.slope_pct_per_um}}%/μm</b>` : "",
    sa.band_07um_depth_pct != null ? `0.7μm: <b>${{sa.band_07um_depth_pct}}%</b>` : "",
    sa.band_1um_depth_pct != null ? `Band I (1μm): <b>${{sa.band_1um_depth_pct}}%</b>` : "",
    sa.band_2um_depth_pct != null ? `Band II (2μm): <b>${{sa.band_2um_depth_pct}}%</b>` : ""
  ].filter(Boolean).join(" · ");

  return `
    <div class="section-h">1D Reflectance Spectrum (${{esc(sa.instrument)}})</div>
    <div style="font-size:11.5px; color:#cbd5e1; margin-bottom:2px;">${{esc(sa.spectral_verdict)}}</div>
    <div style="font-size:11px; color:var(--muted);">${{pills}}</div>
    ${{svg}}
  `;
}}

function renderInspector() {{
  const p = DATA.prospects.find(x => x.designation === selectedDes);
  const el = document.getElementById("inspectorPanel");
  if (!p) {{ el.innerHTML = `<div class="card-sub">No target selected.</div>`; return; }}

  const refsHtml = (p.references && p.references.length)
    ? `<div style="margin-top:6px; font-size:11px; color:var(--muted);"><b>SsODNet Refs:</b> ${{p.references.map(esc).join(" · ")}}</div>`
    : "";
  const jwstHtml = (p.spectra && p.spectra.length)
    ? `<div style="margin-top:6px; font-size:11.5px; color:#6ee7b7;"><b>Linked Spectra:</b> ${{p.spectra.map(s => esc(s.instrument)).join("; ")}}</div>`
    : "";
  const caveatsHtml = (p.caveats && p.caveats.length)
    ? `<div class="section-h">Scientific Caveats &amp; Verification Needs</div>
       <div class="caveat-box"><ul>${{p.caveats.map(c => `<li>${{esc(c)}}</li>`).join("")}}</ul></div>`
    : "";

  const specHtml = renderSpectrumSVG(p.spectral_analysis);

  const mp = p.mission_plan || null;
  let missionHtml = "";
  if (mp) {{
    const vehRows = (mp.vehicle_payloads || []).map(v => `
      <tr>
        <td><b>${{esc(v.vehicle)}}</b></td>
        <td>${{v.injected_mass_kg.toLocaleString()}} kg</td>
        <td style="color:var(--metal); font-weight:700">${{v.delivered_chem_kg.toLocaleString()}} kg</td>
        <td style="color:var(--ok); font-weight:700">${{v.delivered_sep_kg.toLocaleString()}} kg</td>
      </tr>
    `).join("");

    const rt = mp.roundtrip;
    const rtHtml = rt ? `
      <div class="evidence-box" style="margin-top:8px; border-color:rgba(16,185,129,0.4); background:rgba(16,185,129,0.07);">
        <b>Round-Trip Sample/Ore Return:</b> Depart <b>${{esc(rt.outbound_depart_utc)}}</b> → Stay ${{rt.stay_days}}d → Return <b>${{esc(rt.return_depart_utc)}}</b> → Earth Entry ${{esc(rt.return_arrive_utc)}} (${{rt.earth_entry_km_s}} km/s)<br/>
        Total Round-Trip Δv: <b>${{rt.dv_roundtrip_km_s}} km/s</b> (Outbound ${{rt.dv_outbound_km_s}} + Return ${{rt.dv_return_km_s}}) · Duration: ${{rt.total_mission_days}} days
      </div>` : "";

    const reconGrid = `
      <div class="kv-grid" style="margin-top:8px;">
        <div class="kv"><div class="k">2027–2032 Close Approach &amp; Goldstone SNR</div><div class="v" style="font-size:11.5px">${{mp.best_close_approach_utc ? `${{mp.best_close_approach_utc}} (Δ=${{mp.min_earth_dist_au}} AU · SNR ~${{mp.goldstone_snr_est}} · ${{mp.goldstone_feasibility}})` : "—"}}</div></div>
        <div class="kv"><div class="k">Best JWST FOR Window (85°–135° Elong.)</div><div class="v" style="font-size:11.5px; color:#6ee7b7">${{esc(mp.jwst_best_window || "—")}}</div></div>
        <div class="kv"><div class="k">Best Ground / IRTF SpeX Window</div><div class="v" style="font-size:11.5px">${{esc(mp.irtf_spex_window || p.next_obs_window || "—")}}</div></div>
        <div class="kv"><div class="k">NHATS Radar / Optical Schedule</div><div class="v" style="font-size:11.5px">${{esc(p.radar_obs_window || "—")}}</div></div>
      </div>`;

    missionHtml = `
      <div class="section-h">Mission Engineering &amp; 2027–2032 Precursor Recon</div>
      ${{vehRows ? `<table class="win-table"><thead><tr><th>Launch Vehicle</th><th>C₃ Injected</th><th>Chem Delivered</th><th>SEP Delivered</th></tr></thead><tbody>${{vehRows}}</tbody></table>` : ""}}
      ${{rtHtml}}
      ${{reconGrid}}
    `;
  }}

  const winRows = (p.windows || []).slice(0, 8).map(w => `
    <tr>
      <td><b>${{esc(w.depart_utc)}}</b></td>
      <td>${{esc(w.arrive_utc)}}</td>
      <td>${{w.tof_days.toFixed(0)}} d</td>
      <td style="color:${{dvColor(w.delta_v_km_s)}}; font-weight:700">${{w.delta_v_km_s.toFixed(2)}} km/s</td>
      <td>${{esc(w.source_model === "NASA_JPL_NHATS" ? "NHATS RT" : "Lambert 1-Way")}}</td>
    </tr>
  `).join("");

  const radarSummary = (p.radar_albedo != null || p.radar_cpr != null)
    ? `σ̂_OC = ${{p.radar_albedo != null ? p.radar_albedo.toFixed(3) : "—"}} · CPR μ_c = ${{p.radar_cpr != null ? p.radar_cpr.toFixed(3) : "—"}}`
    : "No Arecibo/Goldstone CW radar in SsODNet";

  el.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:start; gap:10px;">
      <div>
        <div style="font-size:17px; font-weight:800;">
          ${{esc(p.fullname)}}
          ${{p.radar_metal_confirmed ? `<span class="badge radar-badge">RADAR METAL</span>` : ""}}
        </div>
        <div style="font-size:12px; color:var(--muted); margin-top:2px;">
          Designation: <b>${{esc(p.designation)}}</b> · Taxonomy: <b>${{esc(p.tax_class)}}</b>
        </div>
      </div>
      <span class="badge tier-${{p.resource_tier}}">${{TIER_LABELS[p.resource_tier] || p.resource_tier}}</span>
    </div>

    <div class="profile-scores">
      <div class="ps-card" style="border-color:${{activeProfile==='balanced' ? 'var(--silicate)' : 'var(--border)'}}">
        <div class="lbl">Balanced</div>
        <div class="num" style="color:var(--silicate)">${{p.mining_score.toFixed(1)}}</div>
      </div>
      <div class="ps-card" style="border-color:${{activeProfile==='metals' ? 'var(--metal)' : 'var(--border)'}}">
        <div class="lbl">Metals &amp; PGM</div>
        <div class="num" style="color:var(--metal)">${{(p.metals_score ?? 0).toFixed(1)}}</div>
      </div>
      <div class="ps-card" style="border-color:${{activeProfile==='water' ? 'var(--water)' : 'var(--border)'}}">
        <div class="lbl">Water / Prop.</div>
        <div class="num" style="color:var(--water)">${{(p.water_score ?? 0).toFixed(1)}}</div>
      </div>
    </div>

    <div class="kv-grid">
      <div class="kv"><div class="k">Best Future Δv (${{esc(p.best_dv_source || "—")}})</div><div class="v">${{p.best_dv_km_s != null ? p.best_dv_km_s.toFixed(2) + " km/s" : "—"}}</div></div>
      <div class="kv"><div class="k">Composition Credibility</div><div class="v">${{p.composition_confidence.toFixed(1)}}%</div></div>
      <div class="kv"><div class="k">Planetary Radar (SsODNet)</div><div class="v" style="font-size:11.8px; color:${{p.radar_metal_confirmed ? '#fde68a' : 'var(--text)'}}">${{radarSummary}}</div></div>
      <div class="kv"><div class="k">Diameter / Optical Albedo p_V</div><div class="v">${{p.diameter_m != null ? p.diameter_m.toFixed(0) + " m" : "—"}} · ${{p.albedo_pv != null ? p.albedo_pv.toFixed(3) : "—"}}</div></div>
      <div class="kv"><div class="k">PGM Ore Grade (Pt+Pd+Ir+Rh)</div><div class="v" style="color:var(--metal)">${{p.pgm_ppm_nom > 0 ? `${{p.pgm_ppm_nom.toFixed(1)}} ppm (${{p.pgm_ppm_low}}–${{p.pgm_ppm_high}})` : "—"}}</div></div>
      <div class="kv"><div class="k">Est. PGM / Co / Ni Mass</div><div class="v" style="font-size:11.8px; color:var(--metal)">${{fmtTonnes(p.est_pgm_tonnes)}} PGM · ${{fmtTonnes(p.est_cobalt_tonnes)}} Co · ${{fmtTonnes(p.est_nickel_tonnes)}} Ni</div></div>
      <div class="kv"><div class="k">Est. Bound Water (${{p.water_mass_frac_pct}} wt%)</div><div class="v" style="color:var(--water)">${{fmtTonnes(p.est_water_tonnes)}} H₂O</div></div>
      <div class="kv"><div class="k">Spin / Orbit (a / e / i)</div><div class="v" style="font-size:11.5px"><span class="spin-${{p.spin_feasibility}}">${{p.rot_period_hr != null ? p.rot_period_hr.toFixed(1) + "h" : "?"}}</span> · ${{p.a_au != null ? `${{p.a_au.toFixed(2)}}AU / ${{p.e?.toFixed(2)}} / ${{p.inc_deg?.toFixed(1)}}°` : "—"}}</div></div>
    </div>

    ${{specHtml}}
    ${{missionHtml}}

    <div class="section-h">Composition &amp; Radar Evidence</div>
    <div class="evidence-box">
      ${{esc(p.evidence_summary)}}
      ${{jwstHtml}}
      ${{refsHtml}}
    </div>

    ${{caveatsHtml}}

    <div class="section-h">2027–2036 Launch Windows (${{(p.windows || []).length}})</div>
    ${{winRows ? `
      <table class="win-table">
        <thead><tr><th>Depart</th><th>Arrive</th><th>TOF</th><th>Δv</th><th>Model</th></tr></thead>
        <tbody>${{winRows}}</tbody>
      </table>
    ` : `<div class="card-sub">No future trajectory windows computed.</div>`}}
  `;
}}

function selectTarget(des) {{
  selectedDes = des;
  renderTable();
  renderScatter();
  renderInspector();
  if (rightTab === "timeline") {{
    renderTimeline();
  }} else {{
    const p = DATA.prospects.find(x => x.designation === des);
    if (p && p.porkchop) renderPorkchop(des);
  }}
}}

function applyFilters() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const tier = document.getElementById("tierFilter").value;
  const rad = document.getElementById("radarFilter").value;
  const maxDv = parseFloat(document.getElementById("dvFilter").value);

  filtered = DATA.prospects.filter(p => {{
    if (tier !== "ALL" && p.resource_tier !== tier) return false;
    if (rad === "HAS_RADAR" && p.radar_albedo == null && p.radar_cpr == null) return false;
    if (rad === "CONFIRMED_METAL" && !p.radar_metal_confirmed) return false;
    if (maxDv < 90 && (p.best_dv_km_s == null || p.best_dv_km_s > maxDv)) return false;
    if (q) {{
      const hay = (p.fullname + " " + p.designation + " " + p.tax_class + " " + p.evidence_summary).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  filtered.sort((a, b) => (profileScore(b) - profileScore(a)) || (b.composition_confidence - a.composition_confidence));

  if (filtered.length && !filtered.some(p => p.designation === selectedDes)) {{
    selectedDes = filtered[0].designation;
  }}
  renderTable();
  renderScatter();
  if (rightTab === "timeline") renderTimeline();
  renderInspector();
}}

initKPIs();
setProfile(activeProfile);
</script>
</body>
</html>
"""

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
