"""
Stage 1: Lightweight Computer Vision & Night-Visibility Analyzer.

Designed to run seamlessly on zero-budget hardware (CPU or Google Colab GPU):
- Computes frame-level Night Visibility (luminance), Oncoming Headlight Glare,
  Lane-Marking Visibility, Road-Surface Anomaly cues, and Rain/Blur degradation.
- Optionally loads YOLOv8n (ultralytics) for vulnerable road user (VRU) and
  vehicle density detection when installed; gracefully falls back to OpenCV
  motion/contour cues offline so the repository never crashes on CPU-only setups.
- Explicitly flags low-confidence frames (severe glare, heavy rain/blur, dark
  unlit stretches) in accordance with CoERS Rule #02 (honest failure reporting).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO  # type: ignore
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False


# COCO class IDs relevant to Indian rural highways & NH mixed traffic
RELEVANT_COCO_CLASSES = {
    0: ("person", 18.0),
    1: ("bicycle", 15.0),
    2: ("car", 6.0),
    3: ("motorcycle", 16.0),
    5: ("bus", 8.0),
    7: ("truck", 9.0),
    15: ("cat", 8.0),
    16: ("dog", 12.0),
    17: ("horse", 14.0),
    18: ("sheep", 14.0),
    19: ("cow", 18.0),
}


@dataclass
class FrameAuditMetrics:
    frame_idx: int
    timestamp_sec: float
    lat: float
    lon: float
    condition_tag: str
    luminance_mean: float          # 0–255
    glare_ratio: float             # 0–1 (fraction of blown-out pixels in upper road zone)
    lane_visibility: float         # 0–1 (higher = clearer lane/edge markings)
    surface_anomaly_score: float   # 0–1 (pothole/speed-breaker/rough-shoulder proxy)
    blur_sharpness: float          # Laplacian variance (low = rain/motion blur)
    vru_count: int                 # Pedestrians, two-wheelers, livestock
    vehicle_count: int
    speed_risk_index: float        # 0–100 composite risk
    recommended_speed_kmph: int    # Suggested safe operating speed
    confidence_level: str          # HIGH | MEDIUM | LOW_VISIBILITY_WARNING
    failure_flags: List[str]
    detections: List[Dict]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["failure_flags"] = "; ".join(self.failure_flags) if self.failure_flags else "None"
        d.pop("detections", None)
        return d


class VisibilityAndRiskAnalyzer:
    """Computes real-time speed-risk & visibility metrics from dashcam frames."""

    def __init__(
        self,
        use_yolo: bool = True,
        yolo_weights: str = "yolov8n.pt",
        base_highway_speed: int = 80,
    ) -> None:
        self.base_highway_speed = base_highway_speed
        self.yolo_model = None
        self.detector_backend = "opencv_fallback"

        if use_yolo and YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO(yolo_weights)
                self.detector_backend = f"ultralytics:{yolo_weights}"
            except Exception:
                self.yolo_model = None
                self.detector_backend = "opencv_fallback"

        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def _detect_objects(self, frame: np.ndarray) -> Tuple[int, int, float, List[Dict]]:
        """Returns (vru_count, vehicle_count, hazard_weight, detections)."""
        h, w = frame.shape[:2]
        detections: List[Dict] = []

        if self.yolo_model is not None:
            results = self.yolo_model.predict(frame, verbose=False, conf=0.30)
            vru_count = 0
            vehicle_count = 0
            weight = 0.0
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in RELEVANT_COCO_CLASSES:
                        continue
                    label, w_val = RELEVANT_COCO_CLASSES[cls_id]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    detections.append(
                        {"label": label, "conf": round(conf, 2), "bbox": [x1, y1, x2, y2]}
                    )
                    if label in {"person", "bicycle", "motorcycle", "cow", "dog", "sheep", "horse"}:
                        vru_count += 1
                    else:
                        vehicle_count += 1
                    weight += w_val
            return vru_count, vehicle_count, min(weight, 35.0), detections

        # Deterministic OpenCV fallback: detects moving/salient road-corridor obstacles
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi_y1, roi_y2 = int(h * 0.42), int(h * 0.90)
        roi_gray = gray[roi_y1:roi_y2, :]
        vru_count = 0
        vehicle_count = 0
        weight = 0.0

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            prev_roi = self._prev_gray[roi_y1:roi_y2, :]
            diff = cv2.absdiff(roi_gray, prev_roi)
            _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 450 or area > (w * h * 0.25):
                    continue
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect = ch / max(cw, 1)
                abs_y = y + roi_y1
                if aspect >= 1.25 and area < 6000:
                    label = "vru_candidate"
                    vru_count += 1
                    weight += 12.0
                else:
                    label = "road_obstacle"
                    vehicle_count += 1
                    weight += 7.0
                detections.append(
                    {"label": label, "conf": 0.55, "bbox": [x, abs_y, x + cw, abs_y + ch]}
                )

        self._prev_gray = gray
        return vru_count, vehicle_count, min(weight, 30.0), detections

    def analyze_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        lat: float = 20.2961,
        lon: float = 85.8245,
        condition_tag: str = "auto",
    ) -> FrameAuditMetrics:
        """Analyze a single BGR frame and return structured road safety metrics."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Night / ambient visibility (mean luminance across road horizon)
        road_roi = gray[int(h * 0.35):int(h * 0.92), :]
        luminance_mean = float(np.mean(road_roi))

        # 2. Oncoming headlight glare ratio (saturated bright pixels in mid-horizon band)
        glare_band = gray[int(h * 0.25):int(h * 0.70), :]
        glare_ratio = float(np.mean(glare_band > 240))

        # 3. Lane-marking visibility proxy (white & yellow lane pixels + Hough segments)
        lower_road = frame[int(h * 0.55):int(h * 0.95), :]
        lower_hsv = hsv[int(h * 0.55):int(h * 0.95), :]
        white_mask = cv2.inRange(lower_hsv, np.array([0, 0, 185]), np.array([180, 50, 255]))
        yellow_mask = cv2.inRange(lower_hsv, np.array([15, 70, 120]), np.array([38, 255, 255]))
        lane_mask = cv2.bitwise_or(white_mask, yellow_mask)
        lane_pixel_ratio = float(np.mean(lane_mask > 0))
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(lower_road, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=30, maxLineGap=25)
        line_score = min(len(lines) / 12.0, 1.0) if lines is not None else 0.0
        lane_visibility = float(np.clip(0.55 * min(lane_pixel_ratio / 0.04, 1.0) + 0.45 * line_score, 0.0, 1.0))

        # 4. Road surface anomaly proxy (high-frequency horizontal/irregular texture in center lane)
        center_road = gray[int(h * 0.62):int(h * 0.92), int(w * 0.22):int(w * 0.78)]
        sobel_y = cv2.Sobel(center_road, cv2.CV_64F, 0, 1, ksize=3)
        sobel_energy = float(np.mean(np.abs(sobel_y)))
        surface_anomaly_score = float(np.clip((sobel_energy - 12.0) / 38.0, 0.0, 1.0))

        # 5. Rain / motion blur sharpness (Laplacian variance)
        blur_sharpness = float(cv2.Laplacian(road_roi, cv2.CV_64F).var())

        # 6. Vulnerable road users & traffic conflict detection
        vru_count, vehicle_count, object_weight, detections = self._detect_objects(frame)

        # Auto-classify ambient condition if not provided
        if condition_tag == "auto":
            if luminance_mean < 65:
                condition_tag = "night_glare" if glare_ratio > 0.025 else "night_dark"
            elif blur_sharpness < 75:
                condition_tag = "rain_or_blur"
            else:
                condition_tag = "daylight"

        # 7. Composite Speed-Risk Index (0–100)
        darkness_risk = float(np.clip((95.0 - luminance_mean) / 75.0, 0.0, 1.0)) * 28.0
        glare_risk = float(np.clip(glare_ratio / 0.06, 0.0, 1.0)) * 22.0
        missing_lane_risk = (1.0 - lane_visibility) * 20.0
        surface_risk = surface_anomaly_score * 18.0
        blur_risk = float(np.clip((90.0 - blur_sharpness) / 80.0, 0.0, 1.0)) * 12.0
        conflict_risk = object_weight

        speed_risk_index = float(
            np.clip(
                darkness_risk + glare_risk + missing_lane_risk + surface_risk + blur_risk + conflict_risk,
                5.0,
                100.0,
            )
        )

        # 8. Safe Operating Speed Recommendation (rounded to nearest 5 km/h, floor 25 km/h)
        raw_safe_speed = self.base_highway_speed * (1.0 - 0.62 * (speed_risk_index / 100.0))
        recommended_speed_kmph = int(max(25, min(self.base_highway_speed, 5 * round(raw_safe_speed / 5))))

        # 9. Honest Failure-Mode & Confidence Flagging (CoERS Rule #02)
        failure_flags: List[str] = []
        if luminance_mean < 32:
            failure_flags.append("extreme_low_lux_unlit_road")
        if glare_ratio > 0.045:
            failure_flags.append("high_beam_glare_washout")
        if blur_sharpness < 45:
            failure_flags.append("rain_or_motion_blur_degradation")
        if lane_visibility < 0.20:
            failure_flags.append("absent_or_faded_lane_markings")

        if len(failure_flags) >= 2 or "high_beam_glare_washout" in failure_flags or "rain_or_motion_blur_degradation" in failure_flags:
            confidence_level = "LOW_VISIBILITY_WARNING"
        elif len(failure_flags) == 1:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "HIGH"

        return FrameAuditMetrics(
            frame_idx=frame_idx,
            timestamp_sec=round(timestamp_sec, 2),
            lat=round(lat, 6),
            lon=round(lon, 6),
            condition_tag=condition_tag,
            luminance_mean=round(luminance_mean, 1),
            glare_ratio=round(glare_ratio, 4),
            lane_visibility=round(lane_visibility, 3),
            surface_anomaly_score=round(surface_anomaly_score, 3),
            blur_sharpness=round(blur_sharpness, 1),
            vru_count=vru_count,
            vehicle_count=vehicle_count,
            speed_risk_index=round(speed_risk_index, 1),
            recommended_speed_kmph=recommended_speed_kmph,
            confidence_level=confidence_level,
            failure_flags=failure_flags,
            detections=detections,
        )
