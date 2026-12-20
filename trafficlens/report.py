"""Self-contained HTML report (no CDN, works offline): KPIs, counts, timeline chart, zones, events, latency."""

from __future__ import annotations

import base64
import html
from collections import Counter
from pathlib import Path

import yaml

from .config import AppConfig
from .events import Event

PALETTE = ["#2563eb", "#f97316", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
SEV = {"info": "#64748b", "warning": "#d97706", "critical": "#dc2626"}


def _e(x) -> str:
    return html.escape(str(x))


def _timeline_svg(series: list[tuple[str, list[float]]], duration: float, width=760, height=220) -> str:
    """Cumulative count step chart, one line per series."""
    if not series or duration <= 0:
        return "<p class='muted'>No crossings recorded.</p>"
    pad_l, pad_b, pad_t, pad_r = 40, 28, 12, 12
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    ymax = max(1, max(len(ts) for _, ts in series))
    parts = [f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Cumulative counts over time'>"]
    for i in range(ymax + 1):
        if ymax > 8 and i % max(1, ymax // 4):
            continue
        y = pad_t + h - h * i / ymax
        parts.append(
            f"<line x1='{pad_l}' x2='{width - pad_r}' y1='{y:.1f}' y2='{y:.1f}' stroke='#e2e8f0'/>"
            f"<text x='{pad_l - 6}' y='{y + 4:.1f}' text-anchor='end'>{i}</text>"
        )
    for k in range(5):
        t = duration * k / 4
        x = pad_l + w * k / 4
        parts.append(f"<text x='{x:.1f}' y='{height - 8}' text-anchor='middle'>{t:.0f}s</text>")
    for idx, (label, ts) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        pts, n = [(pad_l, pad_t + h)], 0
        for t in sorted(ts):
            x = pad_l + w * t / duration
            pts.append((x, pad_t + h - h * n / ymax))
            n += 1
            pts.append((x, pad_t + h - h * n / ymax))
        pts.append((pad_l + w, pad_t + h - h * n / ymax))
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        parts.append(f"<polyline points='{path}' fill='none' stroke='{color}' stroke-width='2.5'/>")
        parts.append(
            f"<rect x='{pad_l + 10 + idx * 170}' y='{pad_t}' width='12' height='12' fill='{color}' rx='2'/>"
            f"<text x='{pad_l + 28 + idx * 170}' y='{pad_t + 10}'>{_e(label)} ({n})</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _thumb(out_dir: Path, rel: str | None) -> str:
    if not rel:
        return ""
    p = out_dir / rel
    if not p.exists():
        return ""
    data = base64.b64encode(p.read_bytes()).decode()
    return f"<img src='data:image/jpeg;base64,{data}' alt='event snapshot' loading='lazy'>"


def write_report(out_dir: Path, summary, events: list[Event], cfg: AppConfig) -> Path:
    s = summary
    kpis = [
        ("Video", f"{s.duration_s:.0f} s · {s.resolution[0]}×{s.resolution[1]} · {s.video_fps:g} FPS"),
        ("Processing", f"{s.processing_fps:.1f} FPS ({s.realtime_factor:.1f}× real time)"),
        ("Objects tracked", str(sum(s.unique_objects.values()))),
        ("Events", str(len(events))),
        ("Alerts", str(sum(1 for e in events if e.severity != "info"))),
    ]
    kpi_html = "".join(f"<div class='kpi'><span>{_e(k)}</span><b>{_e(v)}</b></div>" for k, v in kpis)

    objects = "".join(
        f"<tr><td>{_e(k)}</td><td class='num'>{v}</td></tr>" for k, v in s.unique_objects.items()
    )

    line_blocks, series = [], []
    for ln in s.lines:
        classes = sorted({c for d in ln["counts"].values() for c in d})
        head = "".join(f"<th class='num'>{_e(c)}</th>" for c in classes)
        rows = ""
        for direction, by_cls in ln["counts"].items():
            cells = "".join(f"<td class='num'>{by_cls.get(c, 0)}</td>" for c in classes)
            rows += (
                f"<tr><td>{_e(direction)}</td>{cells}<td class='num'><b>{sum(by_cls.values())}</b></td></tr>"
            )
            series.append(
                (f"{ln['name']} · {direction}", [t for t, d, _ in ln["timeline"] if d == direction])
            )
        line_blocks.append(
            f"<h3>{_e(ln['name'])} <small>total {ln['total']}</small></h3>"
            f"<table><tr><th>Direction</th>{head}<th class='num'>Total</th></tr>{rows}</table>"
        )

    zone_rows = "".join(
        f"<tr><td>{_e(z['name'])}</td><td>{_e(z['kind'])}</td><td class='num'>{z['visitors']}</td>"
        f"<td class='num'>{z['max_occupancy']}</td><td class='num'>{z['avg_occupancy']}</td>"
        f"<td class='num'>{z['avg_dwell_s']}</td></tr>"
        for z in s.zones
    )

    speed_html = ""
    if s.speed:
        rows = "".join(
            f"<tr><td>{_e(k)}</td><td class='num'>{v}</td></tr>"
            for k, v in s.speed["avg_kmh_by_class"].items()
        )
        speed_html = (
            f"<section><h2>Speed</h2><p class='muted'>Median speed per class from the ground-plane "
            f"calibration; limit {s.speed['limit_kmh']} km/h.</p><table><tr><th>Class</th>"
            f"<th class='num'>Median km/h</th></tr>{rows}</table></section>"
        )

    by_type = Counter(e.type for e in events)
    type_chips = "".join(
        f"<span class='chip'>{_e(k.replace('_', ' '))} <b>{v}</b></span>" for k, v in by_type.items()
    )
    ev_rows = "".join(
        f"<tr><td class='num'>{e.video_time_s:.1f}s</td><td><span class='sev' style='background:{SEV[e.severity]}'>"
        f"{_e(e.severity)}</span></td><td>{_e(e.type.replace('_', ' '))}</td><td>{_e(e.where or '')}</td>"
        f"<td>{'#' + str(e.track_id) if e.track_id else ''} {_e(e.object_class or '')}</td>"
        f"<td class='det'>{_e(', '.join(f'{k}: {v}' for k, v in e.details.items()))}</td>"
        f"<td>{_thumb(out_dir, e.snapshot)}</td></tr>"
        for e in events
    )

    lat_rows = "".join(
        f"<tr><td>{_e(k)}</td><td class='num'>{v['mean_ms']}</td><td class='num'>{v['p50_ms']}</td>"
        f"<td class='num'>{v['p95_ms']}</td></tr>"
        for k, v in s.latency.items()
    )
    video = s.outputs.get("video")
    video_html = (
        f"<section><h2>Annotated video</h2><video src='{_e(video)}' controls muted playsinline></video></section>"
        if video
        else ""
    )
    cfg_yaml = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrafficLens report · {_e(s.camera_name)}</title>
<style>
:root{{--ink:#0f172a;--mut:#64748b;--line:#e2e8f0;--bg:#f8fafc;--acc:#2563eb}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}}
header{{background:#0f172a;color:#e2e8f0;padding:28px max(4vw,16px)}}header h1{{margin:0 0 4px;font-size:26px;color:#fff}}
header p{{margin:0;color:#94a3b8}}main{{max-width:1100px;margin:auto;padding:20px max(4vw,16px) 60px}}
section{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:16px 0}}
h2{{margin:0 0 12px;font-size:19px}}h3{{margin:16px 0 8px;font-size:16px}}h3 small{{color:var(--mut);font-weight:500}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:-34px}}
.kpi{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;box-shadow:0 8px 20px -14px #0f172a55}}
.kpi span{{display:block;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.06em}}.kpi b{{font-size:17px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--mut);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
.muted{{color:var(--mut)}}.chip{{display:inline-block;background:#eff6ff;color:#1e3a8a;border-radius:99px;padding:3px 10px;margin:0 6px 6px 0;font-size:13px}}
.sev{{color:#fff;border-radius:6px;padding:1px 7px;font-size:12px;text-transform:uppercase}}td.det{{color:var(--mut);font-size:13px}}
td img{{height:64px;border-radius:6px;display:block}}video{{width:100%;border-radius:10px;background:#000}}
svg{{width:100%;height:auto;font:11px system-ui;fill:var(--mut)}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
pre{{background:#0f172a;color:#e2e8f0;padding:14px;border-radius:10px;overflow:auto;font-size:12.5px}}
@media(max-width:760px){{.grid2{{grid-template-columns:1fr}}}}
</style></head><body>
<header><h1>{_e(s.camera_name)}</h1><p>Camera <b>{_e(s.camera_id)}</b> · source {_e(Path(s.source).name)} ·
TrafficLens {_e(s.version)} · inference on {_e(s.provider)}</p></header>
<main>
<div class="kpis">{kpi_html}</div>
{video_html}
<section><h2>Traffic counts</h2>{_timeline_svg(series, s.duration_s)}{"".join(line_blocks) or "<p class='muted'>No counting lines configured.</p>"}</section>
<div class="grid2">
<section><h2>Objects tracked</h2><table><tr><th>Class</th><th class='num'>Unique IDs</th></tr>{objects}</table></section>
<section><h2>Zones</h2><table><tr><th>Zone</th><th>Kind</th><th class='num'>Visitors</th><th class='num'>Max</th>
<th class='num'>Avg occ.</th><th class='num'>Avg dwell s</th></tr>{zone_rows}</table></section>
</div>
{speed_html}
<section><h2>Events</h2><p>{type_chips or "<span class='muted'>No events.</span>"}</p>
<table><tr><th class='num'>Time</th><th>Severity</th><th>Type</th><th>Where</th><th>Object</th><th>Details</th><th>Snapshot</th></tr>{ev_rows}</table></section>
<section><h2>Performance</h2><p class="muted">Per-frame latency by pipeline stage.</p>
<table><tr><th>Stage</th><th class='num'>Mean ms</th><th class='num'>p50 ms</th><th class='num'>p95 ms</th></tr>{lat_rows}</table></section>
<section><h2>Configuration</h2><pre>{_e(cfg_yaml)}</pre></section>
</main></body></html>"""
    path = out_dir / "report.html"
    path.write_text(doc, encoding="utf-8")
    return path
