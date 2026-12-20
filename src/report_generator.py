"""
Output & Visualization Generator:
- Draws clean, responsive, high-contrast HUD overlays on annotated video frames.
- Exports PWD-Ready Action Sheet CSV ranked by risk-reduction per ₹10,000.
- Exports standalone interactive Leaflet HTML Risk Map (zero extra dependencies).
- Exports quantitative benchmark & failure-mode JSON/CSV summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

from .visibility_analyzer import FrameAuditMetrics
from .gemini_auditor import EngineeringAuditResult


def _fit_text(text: str, font: int, font_scale: float, thickness: int, max_px: int) -> str:
    """Truncate text cleanly with ellipsis so it never overflows frame width."""
    if cv2.getTextSize(text, font, font_scale, thickness)[0][0] <= max_px:
        return text
    trimmed = text
    while len(trimmed) > 8 and cv2.getTextSize(trimmed + "...", font, font_scale, thickness)[0][0] > max_px:
        trimmed = trimmed[:-1]
    return trimmed.rstrip() + "..."


def draw_hud_overlay(
    frame: np.ndarray,
    metrics: FrameAuditMetrics,
    latest_audit: EngineeringAuditResult | None = None,
) -> np.ndarray:
    """Draw a clean, responsive road-safety HUD onto a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    s = max(w / 960.0, 0.72)

    # Draw bounding boxes from Stage-1 detector
    for det in metrics.detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        color = (0, 69, 255) if "vru" in label or label in {"person", "motorcycle", "cow", "bicycle"} else (255, 190, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            f"{label} {det['conf']:.2f}",
            (x1, max(y1 - 6, 16)),
            font,
            0.44 * s,
            color,
            1,
            cv2.LINE_AA,
        )

    # Top semi-transparent status bar
    top_h = int(62 * s)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, top_h), (18, 24, 34), -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)

    risk = metrics.speed_risk_index
    if risk >= 70:
        risk_color = (60, 70, 245)   # Red
        risk_tag = "CRITICAL"
    elif risk >= 45:
        risk_color = (0, 175, 255)   # Amber
        risk_tag = "ELEVATED"
    else:
        risk_color = (85, 215, 95)   # Green
        risk_tag = "LOW"

    badge_r = int(23 * s)
    cx, cy = w - badge_r - int(14 * s), top_h // 2
    max_text_w = cx - badge_r - int(24 * s)

    conf_short = (
        "LOW_VIS" if metrics.confidence_level == "LOW_VISIBILITY_WARNING"
        else ("MED" if metrics.confidence_level == "MEDIUM" else "HIGH")
    )

    title_line = _fit_text(
        f"GramSpeed AI | Risk: {risk:.1f}/100 ({risk_tag})",
        font,
        0.58 * s,
        2,
        max_text_w,
    )
    meta_line = _fit_text(
        f"Cond: {metrics.condition_tag} | Lux: {metrics.luminance_mean:.0f} | Glare: {metrics.glare_ratio*100:.1f}% | Lane: {metrics.lane_visibility:.2f} | Conf: {conf_short}",
        font,
        0.42 * s,
        1,
        max_text_w,
    )

    cv2.putText(out, title_line, (int(12 * s), int(24 * s)), font, 0.58 * s, risk_color, 2, cv2.LINE_AA)
    cv2.putText(out, meta_line, (int(12 * s), int(48 * s)), font, 0.42 * s, (230, 235, 242), 1, cv2.LINE_AA)

    # Speed limit circular badge on top-right (non-overlapping)
    cv2.circle(out, (cx, cy), badge_r, (248, 248, 248), -1)
    cv2.circle(out, (cx, cy), badge_r, (30, 35, 225), max(3, int(3.5 * s)))
    spd_str = str(metrics.recommended_speed_kmph)
    (sw, sh), _ = cv2.getTextSize(spd_str, font, 0.58 * s, 2)
    cv2.putText(out, spd_str, (cx - sw // 2, cy + int(2 * s)), font, 0.58 * s, (15, 15, 15), 2, cv2.LINE_AA)
    (kw, _), _ = cv2.getTextSize("km/h", font, 0.30 * s, 1)
    cv2.putText(out, "km/h", (cx - kw // 2, cy + int(14 * s)), font, 0.30 * s, (60, 60, 60), 1, cv2.LINE_AA)

    # Bottom banner for active IRC engineering recommendation or failure warning
    if latest_audit is not None or metrics.failure_flags:
        bot_h = int(50 * s)
        b_overlay = out.copy()
        cv2.rectangle(b_overlay, (0, h - bot_h), (w, h), (18, 24, 34), -1)
        cv2.addWeighted(b_overlay, 0.84, out, 0.16, 0, out)

        if latest_audit is not None and latest_audit.irc_countermeasures:
            top_fix = latest_audit.irc_countermeasures[0]
            msg1 = f"IRC Fix: {top_fix['intervention']} (INR {top_fix['estimated_cost_inr']:,})"
        else:
            msg1 = f"Recommended Safe Speed: {metrics.recommended_speed_kmph} km/h"

        msg1_fit = _fit_text(msg1, font, 0.44 * s, 1, w - int(24 * s))
        cv2.putText(out, msg1_fit, (int(12 * s), h - int(28 * s)), font, 0.44 * s, (125, 235, 255), 1, cv2.LINE_AA)

        if metrics.failure_flags:
            warn = "Honest Confidence Flag: " + ", ".join(metrics.failure_flags)
            warn_fit = _fit_text(warn, font, 0.40 * s, 1, w - int(24 * s))
            cv2.putText(out, warn_fit, (int(12 * s), h - int(10 * s)), font, 0.40 * s, (0, 195, 255), 1, cv2.LINE_AA)

    return out


def export_pwd_action_sheet(
    audits: List[EngineeringAuditResult],
    output_csv: Path,
) -> pd.DataFrame:
    """Export PWD-ready CSV prioritized by risk-reduction per ₹10,000."""
    rows = [a.to_flat_dict() for a in audits]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["speed_risk_index", "risk_reduction_per_10k_inr"],
            ascending=[False, False],
        ).reset_index(drop=True)
        df.insert(0, "priority_rank", range(1, len(df) + 1))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def export_leaflet_risk_map(
    frame_metrics: List[FrameAuditMetrics],
    audits: List[EngineeringAuditResult],
    output_html: Path,
) -> Path:
    """Export a standalone interactive Leaflet.js HTML corridor risk map."""
    if not frame_metrics:
        center_lat, center_lon = 20.2961, 85.8245
    else:
        center_lat = float(np.mean([m.lat for m in frame_metrics]))
        center_lon = float(np.mean([m.lon for m in frame_metrics]))

    points_js = [
        {
            "lat": m.lat,
            "lon": m.lon,
            "risk": m.speed_risk_index,
            "speed": m.recommended_speed_kmph,
            "cond": m.condition_tag,
            "conf": m.confidence_level,
            "t": m.timestamp_sec,
        }
        for m in frame_metrics
    ]
    audits_js = [a.to_flat_dict() for a in audits]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GramSpeed AI — Rural Highway Speed-Risk Map</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; }}
    #header {{ padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }}
    #map {{ width: 100%; height: calc(100vh - 58px); }}
    .legend {{ background: #1e293b; padding: 10px 12px; border-radius: 8px; border: 1px solid #475569; color: #f8fafc; font-size: 12px; line-height: 1.6; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  </style>
</head>
<body>
  <div id="header">
    <div><strong>GramSpeed AI</strong> — Theme 01 Rural Highway Speed-Risk &amp; Night-Visibility Audit Map</div>
    <div style="font-size: 13px; color: #94a3b8;">Flagged Critical Segments: {len(audits_js)}</div>
  </div>
  <div id="map"></div>
  <script>
    const map = L.map('map').setView([{center_lat}, {center_lon}], 14);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);

    const points = {json.dumps(points_js)};
    const audits = {json.dumps(audits_js)};

    const latlngs = points.map(p => [p.lat, p.lon]);
    if (latlngs.length > 1) {{
      L.polyline(latlngs, {{ color: '#38bdf8', weight: 4, opacity: 0.7 }}).addTo(map);
    }}

    points.forEach(p => {{
      const color = p.risk >= 70 ? '#ef4444' : (p.risk >= 45 ? '#f59e0b' : '#22c55e');
      L.circleMarker([p.lat, p.lon], {{
        radius: 5, fillColor: color, color: '#0f172a', weight: 1, fillOpacity: 0.85
      }}).bindPopup(
        `<b>t=${{p.t}}s | Risk: ${{p.risk}}/100</b><br>Safe Speed: ${{p.speed}} km/h<br>Condition: ${{p.cond}}<br>Confidence: ${{p.conf}}`
      ).addTo(map);
    }});

    audits.forEach((a, idx) => {{
      L.circleMarker([a.lat, a.lon], {{
        radius: 9, fillColor: '#dc2626', color: '#ffffff', weight: 2, fillOpacity: 0.95
      }}).bindPopup(
        `<b>Audit #${{idx+1}} — Risk ${{a.speed_risk_index}}/100</b><br>` +
        `<b>Cause:</b> ${{a.primary_cause}}<br>` +
        `<b>Safe Speed:</b> ${{a.recommended_speed_kmph}} km/h<br>` +
        `<b>IRC Fix:</b> ${{a.irc_countermeasures}}<br>` +
        `<b>Est. Cost:</b> INR ${{a.total_estimated_cost_inr.toLocaleString()}}<br>` +
        `<i>${{a.confidence_note}}</i>`
      ).addTo(map);
    }});

    const legend = L.control({{ position: 'bottomright' }});
    legend.onAdd = function() {{
      const div = L.DomUtil.create('div', 'legend');
      div.innerHTML = '<b>Speed-Risk Legend</b><br>' +
        '<span class="dot" style="background:#ef4444"></span>Critical (&ge;70)<br>' +
        '<span class="dot" style="background:#f59e0b"></span>Elevated (45–69)<br>' +
        '<span class="dot" style="background:#22c55e"></span>Low (&lt;45)';
      return div;
    }};
    legend.addTo(map);
  </script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    return output_html
