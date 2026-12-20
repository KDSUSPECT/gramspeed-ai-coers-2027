"""
Stage 2: Multimodal IRC-Aligned Road Safety Auditor (Gemini 2.5 Flash).

Triggered ONLY on high-risk flagged keyframes or Google Street View frames to
keep API usage near ₹0.
- Explicitly inspects potholes, unmarked speed bumps, faded lane markings,
  shoulder drop-offs, blind curves, missing signage, and night/glare hazards.
- Uses the official `google-genai` SDK when GEMINI_API_KEY is available.
- Falls back cleanly to a transparent IRC:67 / IRC:99 / IRC:35 rule engine
  when running offline without an API key.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

from .visibility_analyzer import FrameAuditMetrics

try:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False


IRC_SYSTEM_PROMPT = """You are a Senior Road Safety Auditor aligned with IIT Madras CoERS,
IRC:67 (Road Signs), IRC:35 (Road Markings), IRC:99 (Traffic Calming), and iRAP standards
for Indian rural roads and National Highways.

Inspect the real road image (dashcam frame or Google Street View capture) and Stage-1 telemetry.
Pay special attention to: potholes, unmarked/unpainted speed bumps, faded or missing lane markings,
unpaved shoulder drop-offs, blind curves without chevron signs, roadside pedestrians/two-wheelers,
and night/glare/rain visibility loss.

Return ONLY valid JSON with these exact keys:
{
  "hazard_summary": "1-2 concise sentences naming exact visible hazards (e.g., potholes, unmarked speed bump, missing edge lines)",
  "primary_cause": "Short category (e.g., Potholes & Unmarked Speed Bump, Unlit Curve & Glare, Faded Lane Markings, Mixed VRU Conflict)",
  "recommended_speed_kmph": 45,
  "irc_countermeasures": [
    {
      "intervention": "Specific low-cost engineering fix (e.g., Cold-mix pothole patching + IRC:99 speed-breaker paint & warning sign)",
      "estimated_cost_inr": 18000,
      "expected_impact": "Short measurable safety outcome"
    }
  ],
  "confidence_note": "Honest statement of any night/rain/glare/occlusion visual uncertainty"
}
Keep countermeasures realistic, low-cost, and deployable by State PWD or NHAI."""


@dataclass
class EngineeringAuditResult:
    frame_idx: int
    timestamp_sec: float
    lat: float
    lon: float
    speed_risk_index: float
    audit_source: str
    hazard_summary: str
    primary_cause: str
    recommended_speed_kmph: int
    irc_countermeasures: List[Dict]
    total_estimated_cost_inr: int
    risk_reduction_per_10k_inr: float
    confidence_note: str

    def to_flat_dict(self) -> Dict:
        fixes = " | ".join(
            f"{c['intervention']} (₹{c['estimated_cost_inr']:,})"
            for c in self.irc_countermeasures
        )
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "lat": self.lat,
            "lon": self.lon,
            "speed_risk_index": self.speed_risk_index,
            "recommended_speed_kmph": self.recommended_speed_kmph,
            "primary_cause": self.primary_cause,
            "hazard_summary": self.hazard_summary,
            "irc_countermeasures": fixes,
            "total_estimated_cost_inr": self.total_estimated_cost_inr,
            "risk_reduction_per_10k_inr": self.risk_reduction_per_10k_inr,
            "audit_source": self.audit_source,
            "confidence_note": self.confidence_note,
        }


class GeminiRoadAuditor:
    """Multimodal engineering auditor with transparent offline IRC fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        self.model_name = model_name
        self.client = None

        if self.api_key and GENAI_AVAILABLE:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None

    @property
    def is_live_gemini(self) -> bool:
        return self.client is not None

    def audit_keyframe(
        self,
        frame: np.ndarray,
        metrics: FrameAuditMetrics,
    ) -> EngineeringAuditResult:
        if self.client is not None:
            try:
                return self._call_gemini(frame, metrics)
            except Exception as exc:
                return self._offline_irc_audit(
                    metrics,
                    fallback_reason=f"Gemini API fallback ({type(exc).__name__})",
                )
        return self._offline_irc_audit(metrics, fallback_reason="Offline IRC Rule-Engine")

    def _call_gemini(
        self,
        frame: np.ndarray,
        metrics: FrameAuditMetrics,
    ) -> EngineeringAuditResult:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError("Failed to encode keyframe to JPEG")

        telemetry_text = (
            f"Telemetry: condition={metrics.condition_tag}, "
            f"speed_risk_index={metrics.speed_risk_index}/100, "
            f"luminance={metrics.luminance_mean}/255, "
            f"glare_ratio={metrics.glare_ratio}, "
            f"lane_visibility={metrics.lane_visibility}, "
            f"surface_anomaly={metrics.surface_anomaly_score}, "
            f"blur_sharpness={metrics.blur_sharpness}, "
            f"vru_count={metrics.vru_count}, "
            f"failure_flags={metrics.failure_flags}."
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                telemetry_text,
            ],
            config=types.GenerateContentConfig(
                system_instruction=IRC_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        parsed = json.loads(response.text)
        countermeasures = parsed.get("irc_countermeasures", [])
        total_cost = int(sum(int(c.get("estimated_cost_inr", 15000)) for c in countermeasures)) or 15000
        rr_per_10k = round((metrics.speed_risk_index * 0.45) / max(total_cost / 10000.0, 0.5), 2)

        return EngineeringAuditResult(
            frame_idx=metrics.frame_idx,
            timestamp_sec=metrics.timestamp_sec,
            lat=metrics.lat,
            lon=metrics.lon,
            speed_risk_index=metrics.speed_risk_index,
            audit_source=f"Gemini ({self.model_name})",
            hazard_summary=parsed.get("hazard_summary", "High-risk rural speed segment detected."),
            primary_cause=parsed.get("primary_cause", "Rural Speed & Surface Hazard"),
            recommended_speed_kmph=int(parsed.get("recommended_speed_kmph", metrics.recommended_speed_kmph)),
            irc_countermeasures=countermeasures,
            total_estimated_cost_inr=total_cost,
            risk_reduction_per_10k_inr=rr_per_10k,
            confidence_note=parsed.get("confidence_note", f"Stage-1 confidence: {metrics.confidence_level}"),
        )

    def _offline_irc_audit(
        self,
        metrics: FrameAuditMetrics,
        fallback_reason: str,
    ) -> EngineeringAuditResult:
        """Deterministic IRC:67 / IRC:35 / IRC:99 engineering prescription."""
        countermeasures: List[Dict] = []
        causes: List[str] = []

        if metrics.surface_anomaly_score > 0.35:
            causes.append("Potholes / Unmarked Speed Bump")
            countermeasures.append(
                {
                    "intervention": "Cold-mix pothole patching + IRC:99 speed-breaker thermoplastic paint & warning sign",
                    "estimated_cost_inr": 18000,
                    "expected_impact": "Prevents sudden braking/loss-of-control on high-speed rural stretch",
                }
            )

        if metrics.glare_ratio > 0.03 or metrics.luminance_mean < 65:
            causes.append("Night Visibility & Oncoming Glare")
            countermeasures.append(
                {
                    "intervention": "Solar retro-reflective road studs (cat's-eyes) + IRC:67 chevron boards",
                    "estimated_cost_inr": 22000,
                    "expected_impact": "Restores night edge/curve guidance under headlight glare",
                }
            )
            if metrics.glare_ratio > 0.045:
                countermeasures.append(
                    {
                        "intervention": "Median anti-glare screens / delineator posts (100m stretch)",
                        "estimated_cost_inr": 28000,
                        "expected_impact": "Cuts oncoming high-beam washout on undivided/divided NH",
                    }
                )

        if metrics.lane_visibility < 0.35:
            causes.append("Faded/Absent Lane Markings")
            countermeasures.append(
                {
                    "intervention": "Thermoplastic retro-reflective edge & center lines (IRC:35, 100m)",
                    "estimated_cost_inr": 16000,
                    "expected_impact": "Reduces lane-departure and head-on overtaking crashes",
                }
            )

        if metrics.vru_count > 0:
            causes.append("Mixed VRU Conflict")
            countermeasures.append(
                {
                    "intervention": "IRC:99 transverse rumble strips + retro-reflective speed-limit signage",
                    "estimated_cost_inr": 14000,
                    "expected_impact": "Forces pre-hazard speed drop before rural junction/settlement",
                }
            )

        if metrics.blur_sharpness < 55:
            causes.append("Wet-Road / Rain Visibility Degradation")
            countermeasures.append(
                {
                    "intervention": "High-contrast wet-reflective signboards + shoulder drainage check",
                    "estimated_cost_inr": 18000,
                    "expected_impact": "Improves stopping-sight distance in monsoon conditions",
                }
            )

        if not countermeasures:
            causes.append("Elevated Rural Operating Speed")
            countermeasures.append(
                {
                    "intervention": "IRC:67 speed-limit & hazard warning signage pair",
                    "estimated_cost_inr": 12000,
                    "expected_impact": "Clarifies safe operating speed on high-speed rural stretch",
                }
            )

        total_cost = int(sum(c["estimated_cost_inr"] for c in countermeasures))
        rr_per_10k = round((metrics.speed_risk_index * 0.45) / max(total_cost / 10000.0, 0.5), 2)
        primary_cause = " + ".join(causes[:2])
        hazard_summary = (
            f"Segment scored {metrics.speed_risk_index}/100 speed-risk "
            f"(luminance={metrics.luminance_mean}, glare={metrics.glare_ratio:.3f}, "
            f"lane_vis={metrics.lane_visibility:.2f}, surface_anomaly={metrics.surface_anomaly_score:.2f}). "
            f"Recommend capping speed at {metrics.recommended_speed_kmph} km/h until low-cost IRC fixes are deployed."
        )
        conf_note = (
            f"Confidence: {metrics.confidence_level}. "
            + (f"Flags: {', '.join(metrics.failure_flags)}." if metrics.failure_flags else "Clear visual capture.")
        )

        return EngineeringAuditResult(
            frame_idx=metrics.frame_idx,
            timestamp_sec=metrics.timestamp_sec,
            lat=metrics.lat,
            lon=metrics.lon,
            speed_risk_index=metrics.speed_risk_index,
            audit_source=fallback_reason,
            hazard_summary=hazard_summary,
            primary_cause=primary_cause,
            recommended_speed_kmph=metrics.recommended_speed_kmph,
            irc_countermeasures=countermeasures,
            total_estimated_cost_inr=total_cost,
            risk_reduction_per_10k_inr=rr_per_10k,
            confidence_note=conf_note,
        )
