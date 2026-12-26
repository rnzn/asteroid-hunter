"""Self-contained interactive HTML visual vetting dashboard generator (zero external CDN required)."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from asteroid_hunter.config import detect_compute_capabilities
from asteroid_hunter.export.ades import export_ades_psv
from asteroid_hunter.storage.catalog import CatalogStore
from asteroid_hunter.storage.schema import CandidateRecord


def _encode_png_b64(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    raw = p.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _serialize_candidate_for_ui(store: CatalogStore, cand: CandidateRecord) -> dict[str, Any]:
    meta = cand.metadata_dict()
    cutout_paths = meta.get("cutout_paths") or []
    stacked_b64 = None
    template_b64 = None
    epoch_b64s: list[str] = []

    for cp in cutout_paths:
        p = Path(cp)
        enc = _encode_png_b64(p)
        if not enc:
            continue
        if p.name == "stacked.png":
            stacked_b64 = enc
        elif p.name == "template.png":
            template_b64 = enc
        else:
            epoch_b64s.append(enc)

    obs = store.get_observations_for_tracklet(cand.tracklet_id) if cand.tracklet_id else []
    ades_psv = export_ades_psv(cand, obs)

    return {
        "candidate_id": cand.candidate_id,
        "designation": cand.designation,
        "source_system": cand.source_system,
        "orbit_class_est": cand.orbit_class_est,
        "is_known": cand.is_known,
        "h_mag": cand.h_mag,
        "diam_min_m": cand.diam_min_m,
        "diam_nom_m": cand.diam_nom_m,
        "diam_max_m": cand.diam_max_m,
        "size_method": cand.size_method,
        "earth_moid_au": cand.earth_moid_au,
        "impact_energy_mt": cand.impact_energy_mt,
        "city_killer_score": cand.city_killer_score,
        "ra_deg": cand.ra_deg,
        "dec_deg": cand.dec_deg,
        "obs_utc": cand.obs_utc,
        "n_obs": cand.n_obs,
        "arc_hours": cand.arc_hours,
        "triage_status": cand.triage_status,
        "triage_notes": cand.triage_notes,
        "meta": meta,
        "cutouts": {
            "stacked": stacked_b64,
            "template": template_b64,
            "epochs": epoch_b64s,
        },
        "ades_psv": ades_psv,
    }


def generate_vetting_report(
    store: CatalogStore,
    output_path: Path | str | None = None,
    *,
    live_server_mode: bool = False,
    mast_summary: list[dict[str, Any]] | None = None,
    limit: int = 120,
) -> str:
    """Build a self-contained interactive HTML vetting dashboard and optionally write to disk."""
    candidates = store.list_candidates(limit=limit)
    payload_cands = [_serialize_candidate_for_ui(store, c) for c in candidates]
    stats = store.summary_stats()
    hw = detect_compute_capabilities()

    data_blob = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "live_server_mode": live_server_mode,
        "stats": stats,
        "hardware": hw,
        "mast_summary": mast_summary or [],
        "candidates": payload_cands,
    }
    json_safe = json.dumps(data_blob).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Asteroid Hunter — City-Killer Planetary Defense Vetting Dashboard</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #121a30;
    --panel-2: #18233f;
    --border: #263458;
    --text: #e6edf7;
    --muted: #93a4c3;
    --accent: #38bdf8;
    --danger: #f43f5e;
    --warn: #f59e0b;
    --ok: #10b981;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }}
  header {{
    padding: 18px 24px; border-bottom: 1px solid var(--border);
    background: linear-gradient(90deg, #0f172a, #172554);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.3px; }}
  header .sub {{ font-size: 12px; color: var(--muted); }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 600; border: 1px solid var(--border);
  }}
  .b-pha {{ background: rgba(244,63,94,.18); color: #fda4af; border-color: rgba(244,63,94,.4); }}
  .b-neo {{ background: rgba(245,158,11,.18); color: #fcd34d; border-color: rgba(245,158,11,.4); }}
  .b-mba {{ background: rgba(56,189,248,.16); color: #7dd3fc; border-color: rgba(56,189,248,.4); }}
  .b-new {{ background: rgba(167,139,250,.18); color: #ddd6fe; border-color: rgba(167,139,250,.4); }}
  .b-vet {{ background: rgba(16,185,129,.18); color: #6ee7b7; border-color: rgba(16,185,129,.4); }}
  .b-known {{ background: rgba(148,163,184,.16); color: #cbd5e1; }}
  .b-art {{ background: rgba(239,68,68,.12); color: #fca5a5; }}
  main {{ padding: 20px 24px; max-width: 1480px; margin: 0 auto; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
  .charts {{ display: grid; grid-template-columns: 2fr 1fr; gap: 14px; margin-bottom: 18px; }}
  @media (max-width: 960px) {{ .charts {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }}
  .card h2 {{ margin: 0 0 10px 0; font-size: 14px; color: #cbd5e1; text-transform: uppercase; letter-spacing: .5px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
  input, select, button {{
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }}
  button {{ cursor: pointer; font-weight: 600; }}
  button:hover {{ border-color: var(--accent); }}
  button.primary {{ background: #0284c7; border-color: #0284c7; }}
  .layout {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 1100px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }}
  tr.row {{ cursor: pointer; transition: background 0.12s; }}
  tr.row:hover, tr.row.active {{ background: rgba(56,189,248,.12); }}
  .table-wrap {{ max-height: 540px; overflow: auto; }}
  .score-bar {{ display: inline-flex; align-items: center; gap: 6px; }}
  .bar-bg {{ width: 58px; height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; }}
  .bar-fg {{ height: 100%; }}
  .stamps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 10px 0; }}
  .stamp-box {{
    background: #070b15; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; text-align: center;
  }}
  .stamp-box img {{ width: 100%; max-width: 144px; image-rendering: pixelated; border-radius: 4px; border: 1px solid #1e293b; }}
  .stamp-box .cap {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
  pre.ades {{
    background: #070b15; border: 1px solid var(--border); border-radius: 6px;
    padding: 10px; font-size: 11px; overflow-x: auto; max-height: 170px; color: #a5f3fc;
  }}
  .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; font-size: 12px; margin: 10px 0; }}
  .meta-grid div span {{ color: var(--muted); }}
  .mast-list {{ font-size: 12px; max-height: 180px; overflow: auto; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Asteroid Hunter — City-Killer Planetary Defense Vetting Dashboard</h1>
    <div class="sub" id="subtitle">Loading...</div>
  </div>
  <div id="hwBadge" class="badge b-mba"></div>
</header>

<main>
  <section class="kpis" id="kpis"></section>

  <section class="charts">
    <div class="card">
      <h2>Size vs. City-Killer Priority (40–300 m Blind Spot Highlighted)</h2>
      <div id="scatterChart"></div>
    </div>
    <div class="card">
      <h2>Multi-Telescope Sources &amp; MAST Ecliptic Queue</h2>
      <div id="sourceBars"></div>
      <div id="mastBox" style="margin-top:12px;"></div>
    </div>
  </section>

  <section class="layout">
    <div class="card">
      <h2>Candidate Triage Queue</h2>
      <div class="controls">
        <input id="searchBox" type="text" placeholder="Search designation or source..." />
        <select id="sourceFilter"><option value="">All Sources</option></select>
        <select id="statusFilter">
          <option value="">All Triage Statuses</option>
          <option value="NEW">NEW</option>
          <option value="VETTED_CANDIDATE">VETTED_CANDIDATE</option>
          <option value="KNOWN">KNOWN</option>
          <option value="ARTIFACT">ARTIFACT</option>
        </select>
        <select id="classFilter">
          <option value="">All Orbit Classes</option>
          <option value="PHA_CANDIDATE">PHA_CANDIDATE</option>
          <option value="NEO_CANDIDATE">NEO_CANDIDATE</option>
          <option value="MBA_CANDIDATE">MBA_CANDIDATE</option>
        </select>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Score</th>
              <th>Designation</th>
              <th>Source</th>
              <th>Class</th>
              <th>Diameter (m)</th>
              <th>Energy (Mt)</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="candTable"></tbody>
        </table>
      </div>
    </div>

    <div class="card" id="detailPanel">
      <h2>Candidate Inspector &amp; Cutout Blinker</h2>
      <div id="detailBody" style="color:var(--muted); font-size:13px;">Select a candidate from the table to inspect cutouts, physics, and MPC ADES output.</div>
    </div>
  </section>
</main>

<script>
const DATA = {json_safe};
let selectedId = null;
let blinkTimer = null;
let blinkIdx = 0;

function scoreColor(s) {{
  if (s >= 75) return '#f43f5e';
  if (s >= 55) return '#f59e0b';
  return '#38bdf8';
}}
function classBadge(c) {{
  if (c === 'PHA_CANDIDATE') return '<span class="badge b-pha">PHA</span>';
  if (c === 'NEO_CANDIDATE') return '<span class="badge b-neo">NEO</span>';
  if (c === 'MBA_CANDIDATE') return '<span class="badge b-mba">MBA</span>';
  return '<span class="badge b-known">' + c + '</span>';
}}
function statusBadge(s) {{
  if (s === 'NEW') return '<span class="badge b-new">NEW</span>';
  if (s === 'VETTED_CANDIDATE') return '<span class="badge b-vet">VETTED</span>';
  if (s === 'ARTIFACT') return '<span class="badge b-art">ARTIFACT</span>';
  return '<span class="badge b-known">KNOWN</span>';
}}
function fmtDiam(c) {{
  if (c.diam_nom_m == null) return '—';
  return `${{Math.round(c.diam_nom_m)}} m (${{Math.round(c.diam_min_m || 0)}}–${{Math.round(c.diam_max_m || 0)}})`;
}}

function renderHeaderAndKPIs() {{
  document.getElementById('subtitle').textContent =
    `Generated ${{DATA.generated_utc}} • Mode: ${{DATA.live_server_mode ? 'Live FastAPI Server (DuckDB Write-Enabled)' : 'Self-Contained Interactive Report'}}`;
  document.getElementById('hwBadge').textContent =
    `Compute: ${{DATA.hardware.device_name}} • ${{DATA.hardware.cpu_count}} CPUs`;

  const cands = DATA.candidates;
  const unconfirmed = cands.filter(c => !c.is_known).length;
  const highPri = cands.filter(c => c.city_killer_score >= 70).length;
  const inBand = cands.filter(c => c.diam_nom_m >= 40 && c.diam_nom_m <= 300).length;
  const withCutouts = cands.filter(c => c.cutouts && (c.cutouts.stacked || (c.cutouts.epochs && c.cutouts.epochs.length))).length;

  const kpis = [
    ['Total Candidates', cands.length, '#38bdf8'],
    ['Uncataloged / Unconfirmed', unconfirmed, '#a78bfa'],
    ['High Priority (Score ≥ 70)', highPri, '#f43f5e'],
    ['In 40–300 m Blind Spot', inBand, '#f59e0b'],
    ['With Image Cutouts', withCutouts, '#10b981'],
  ];
  document.getElementById('kpis').innerHTML = kpis.map(([lbl, v, col]) =>
    `<div class="kpi"><div class="label">${{lbl}}</div><div class="val" style="color:${{col}}">${{v}}</div></div>`
  ).join('');
}}

function renderScatter() {{
  const W = 720, H = 220, padL = 48, padR = 16, padT = 16, padB = 34;
  const cands = DATA.candidates.filter(c => c.diam_nom_m && c.diam_nom_m > 0);
  const logMin = Math.log10(5), logMax = Math.log10(2000);
  const xOf = d => padL + ((Math.min(logMax, Math.max(logMin, Math.log10(d))) - logMin) / (logMax - logMin)) * (W - padL - padR);
  const yOf = s => H - padB - (Math.min(100, Math.max(0, s)) / 100) * (H - padT - padB);

  const bx1 = xOf(40), bx2 = xOf(300);
  const ticks = [10, 40, 100, 140, 300, 1000];
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto;">`;
  svg += `<rect x="${{bx1}}" y="${{padT}}" width="${{bx2 - bx1}}" height="${{H - padT - padB}}" fill="rgba(244,63,94,0.10)" stroke="rgba(244,63,94,0.35)" stroke-dasharray="4 3"/>`;
  svg += `<text x="${{(bx1+bx2)/2}}" y="${{padT + 14}}" fill="#fda4af" font-size="10" text-anchor="middle">City-Killer Blind Spot (40–300 m)</text>`;

  [0, 25, 50, 75, 100].forEach(yv => {{
    const y = yOf(yv);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#1e293b" />`;
    svg += `<text x="${{padL-6}}" y="${{y+3}}" fill="#93a4c3" font-size="10" text-anchor="end">${{yv}}</text>`;
  }});
  ticks.forEach(tv => {{
    const x = xOf(tv);
    svg += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H-padB}}" stroke="#1e293b" />`;
    svg += `<text x="${{x}}" y="${{H-12}}" fill="#93a4c3" font-size="10" text-anchor="middle">${{tv}}m</text>`;
  }});

  cands.forEach(c => {{
    const cx = xOf(c.diam_nom_m), cy = yOf(c.city_killer_score);
    const col = c.is_known ? '#38bdf8' : '#f43f5e';
    const r = c.cutouts && c.cutouts.stacked ? 6.5 : 4.5;
    svg += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{r}}" fill="${{col}}" fill-opacity="0.82" stroke="#0b1020" stroke-width="1" style="cursor:pointer" onclick="selectCandidate('${{c.candidate_id}}')"><title>${{c.designation}} (${{c.source_system}}): ~${{Math.round(c.diam_nom_m)}} m, Score ${{c.city_killer_score}}</title></circle>`;
  }});
  svg += `</svg><div style="font-size:11px;color:var(--muted);margin-top:4px;">Red dots = Uncataloged / Unconfirmed • Blue dots = Known / Monitored • Larger dots = Space-telescope image detections</div>`;
  document.getElementById('scatterChart').innerHTML = svg;
}}

function renderSourceBars() {{
  const counts = {{}};
  DATA.candidates.forEach(c => counts[c.source_system] = (counts[c.source_system] || 0) + 1);
  const maxV = Math.max(1, ...Object.values(counts));
  const entries = Object.entries(counts).sort((a,b) => b[1] - a[1]);
  document.getElementById('sourceBars').innerHTML = entries.map(([k, v]) => `
    <div style="margin-bottom:6px;font-size:12px;">
      <div style="display:flex;justify-content:space-between;"><span>${{k}}</span><strong>${{v}}</strong></div>
      <div class="bar-bg" style="width:100%;height:7px;margin-top:2px;">
        <div class="bar-fg" style="width:${{(100*v/maxV).toFixed(1)}}%;background:#38bdf8;"></div>
      </div>
    </div>
  `).join('');

  if (DATA.mast_summary && DATA.mast_summary.length) {{
    document.getElementById('mastBox').innerHTML = `
      <div style="font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:4px;">Live MAST Ecliptic Observations Found (${{DATA.mast_summary.length}})</div>
      <div class="mast-list">
        ${{DATA.mast_summary.slice(0, 8).map(m => `<div style="padding:3px 0;border-bottom:1px solid #1e293b;"><strong>${{m.mission}}</strong> ${{m.instrument}} (${{m.filters}}) • β=${{m.ecliptic_lat_deg}}° • ${{m.target_name}}</div>`).join('')}}
      </div>
    `;
  }}
}}

function populateFilters() {{
  const sources = [...new Set(DATA.candidates.map(c => c.source_system))].sort();
  const sel = document.getElementById('sourceFilter');
  sources.forEach(s => {{
    const opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    sel.appendChild(opt);
  }});
  ['searchBox', 'sourceFilter', 'statusFilter', 'classFilter'].forEach(id =>
    document.getElementById(id).addEventListener('input', renderTable)
  );
}}

function renderTable() {{
  const q = document.getElementById('searchBox').value.toLowerCase();
  const src = document.getElementById('sourceFilter').value;
  const st = document.getElementById('statusFilter').value;
  const cls = document.getElementById('classFilter').value;

  const filtered = DATA.candidates.filter(c =>
    (!src || c.source_system === src) &&
    (!st || c.triage_status === st) &&
    (!cls || c.orbit_class_est === cls) &&
    (!q || c.designation.toLowerCase().includes(q) || c.source_system.toLowerCase().includes(q))
  );

  document.getElementById('candTable').innerHTML = filtered.map(c => `
    <tr class="row ${{c.candidate_id === selectedId ? 'active' : ''}}" onclick="selectCandidate('${{c.candidate_id}}')">
      <td>
        <div class="score-bar">
          <strong style="color:${{scoreColor(c.city_killer_score)}}">${{c.city_killer_score.toFixed(1)}}</strong>
          <div class="bar-bg"><div class="bar-fg" style="width:${{c.city_killer_score}}%;background:${{scoreColor(c.city_killer_score)}}"></div></div>
        </div>
      </td>
      <td><strong>${{c.designation}}</strong></td>
      <td>${{c.source_system}}</td>
      <td>${{classBadge(c.orbit_class_est)}}</td>
      <td>${{fmtDiam(c)}}</td>
      <td>${{c.impact_energy_mt != null ? c.impact_energy_mt.toFixed(1) : '—'}}</td>
      <td>${{statusBadge(c.triage_status)}}</td>
    </tr>
  `).join('');
}}

function stopBlink() {{
  if (blinkTimer) {{ clearInterval(blinkTimer); blinkTimer = null; }}
}}

function selectCandidate(id) {{
  stopBlink();
  selectedId = id;
  renderTable();
  const c = DATA.candidates.find(x => x.candidate_id === id);
  if (!c) return;

  let stampsHtml = '';
  const hasEpochs = c.cutouts && c.cutouts.epochs && c.cutouts.epochs.length > 0;
  if (c.cutouts && (c.cutouts.stacked || c.cutouts.template || hasEpochs)) {{
    stampsHtml = `
      <div class="stamps">
        <div class="stamp-box">
          ${{c.cutouts.stacked ? `<img src="${{c.cutouts.stacked}}" />` : ''}}
          <div class="cap">Shifted Stack (SNR ${{c.meta.snr_stacked || '—'}})</div>
        </div>
        <div class="stamp-box">
          ${{c.cutouts.template ? `<img src="${{c.cutouts.template}}" />` : ''}}
          <div class="cap">Static Sky Template</div>
        </div>
        <div class="stamp-box">
          <img id="blinkImg" src="${{hasEpochs ? c.cutouts.epochs[0] : ''}}" />
          <div class="cap" id="blinkCap">Epoch 1 / ${{hasEpochs ? c.cutouts.epochs.length : 0}}</div>
        </div>
      </div>
      ${{hasEpochs ? `<div class="controls"><button class="primary" onclick="toggleBlink()">Play / Pause Blinker</button><button onclick="stepBlink(1)">Step Epoch</button></div>` : ''}}
    `;
  }}

  const triageHtml = `
    <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);">
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Human Triage Verdict ${{DATA.live_server_mode ? '(Persists to DuckDB)' : '(Session Local)'}}</div>
      <div class="controls">
        <button onclick="setTriage('${{c.candidate_id}}', 'VETTED_CANDIDATE')">Mark VETTED</button>
        <button onclick="setTriage('${{c.candidate_id}}', 'KNOWN')">Mark KNOWN</button>
        <button onclick="setTriage('${{c.candidate_id}}', 'ARTIFACT')">Mark ARTIFACT</button>
      </div>
    </div>
  `;

  document.getElementById('detailBody').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h3 style="margin:0;font-size:17px;">${{c.designation}}</h3>
      <div>${{classBadge(c.orbit_class_est)}} ${{statusBadge(c.triage_status)}}</div>
    </div>
    <div class="meta-grid">
      <div><span>Source:</span> ${{c.source_system}}</div>
      <div><span>Score:</span> <strong>${{c.city_killer_score.toFixed(1)}} / 100</strong></div>
      <div><span>Diameter:</span> ${{fmtDiam(c)}}</div>
      <div><span>Sizing:</span> ${{c.size_method}}</div>
      <div><span>Impact Energy:</span> ${{c.impact_energy_mt != null ? c.impact_energy_mt.toFixed(2) + ' Mt TNT' : '—'}}</div>
      <div><span>Earth MOID:</span> ${{c.earth_moid_au != null ? c.earth_moid_au.toFixed(4) + ' AU' : '—'}}</div>
      <div><span>Sky Pos (RA, Dec):</span> ${{c.ra_deg != null ? c.ra_deg.toFixed(4) + '°, ' + c.dec_deg.toFixed(4) + '°' : '—'}}</div>
      <div><span>Obs / Arc:</span> ${{c.n_obs}} obs / ${{c.arc_hours.toFixed(2)}} hr</div>
      ${{c.meta.total_rate_arcsec_hr ? `<div><span>Angular Rate:</span> ${{c.meta.total_rate_arcsec_hr}} ''/hr</div>` : ''}}
      ${{c.meta.detection_method ? `<div><span>Detector:</span> ${{c.meta.detection_method}}</div>` : ''}}
    </div>
    ${{stampsHtml}}
    ${{triageHtml}}
    <div style="margin-top:10px;">
      <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">MPC ADES PSV Astrometry (Manual Review Only)</div>
      <pre class="ades">${{c.ades_psv.replace(/</g, '&lt;')}}</pre>
    </div>
  `;

  if (hasEpochs) {{
    blinkIdx = 0;
    toggleBlink();
  }}
}}

function stepBlink(delta) {{
  const c = DATA.candidates.find(x => x.candidate_id === selectedId);
  if (!c || !c.cutouts || !c.cutouts.epochs.length) return;
  blinkIdx = (blinkIdx + delta + c.cutouts.epochs.length) % c.cutouts.epochs.length;
  const img = document.getElementById('blinkImg');
  const cap = document.getElementById('blinkCap');
  if (img) img.src = c.cutouts.epochs[blinkIdx];
  if (cap) cap.textContent = `Epoch ${{blinkIdx + 1}} / ${{c.cutouts.epochs.length}}`;
}}

function toggleBlink() {{
  if (blinkTimer) {{ stopBlink(); return; }}
  blinkTimer = setInterval(() => stepBlink(1), 550);
}}

async function setTriage(id, status) {{
  const c = DATA.candidates.find(x => x.candidate_id === id);
  if (!c) return;
  if (DATA.live_server_mode) {{
    const res = await fetch(`/api/candidates/${{encodeURIComponent(id)}}/triage`, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ status, notes: 'Triaged from web dashboard' }})
    }});
    if (res.ok) {{
      const updated = await res.json();
      c.triage_status = updated.triage_status;
    }}
  }} else {{
    c.triage_status = status;
  }}
  renderTable();
  selectCandidate(id);
}}

renderHeaderAndKPIs();
renderScatter();
renderSourceBars();
populateFilters();
renderTable();
// Auto-select first image-detected candidate if present, else highest score
const firstImg = DATA.candidates.find(c => c.cutouts && c.cutouts.stacked);
if (firstImg) selectCandidate(firstImg.candidate_id);
else if (DATA.candidates.length) selectCandidate(DATA.candidates[0].candidate_id);
</script>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
