"""
GramSpeed AI — CLI Pipeline Runner.

Supports 4 modes:
  1) Real Google Street View / Road Photo Folder Audit (₹0, no Maps key needed):
     python run_audit.py --images sample_images/

  2) Automated Google Street View Static API Corridor Sweep:
     python run_audit.py --streetview --start 20.2961,85.8245 --end 20.3050,85.8320 --points 8

  3) Single Dashcam Video Audit:
     python run_audit.py --video sample_data/rural_night_glare.mp4

  4) Full 3-Condition Stress-Test Benchmark (Daylight, Night+Glare, Rain+Wet):
     python run_audit.py --run-benchmark
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from src.visibility_analyzer import VisibilityAndRiskAnalyzer, FrameAuditMetrics
from src.gemini_auditor import GeminiRoadAuditor, EngineeringAuditResult
from src.streetview_auditor import fetch_streetview_corridor, load_image_folder
from src.report_generator import (
    draw_hud_overlay,
    export_pwd_action_sheet,
    export_leaflet_risk_map,
)


def run_image_batch_audit(
    image_records: List[Dict],
    output_dir: Path,
    api_key: Optional[str] = None,
    risk_threshold: float = 35.0,
    audit_all_frames: bool = True,
    use_yolo: bool = True,
) -> Dict:
    """Run Stage-1 + Stage-2 audit on real Google Street View captures or road photos."""
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated_frames"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    analyzer = VisibilityAndRiskAnalyzer(use_yolo=use_yolo)
    auditor = GeminiRoadAuditor(api_key=api_key)

    frame_metrics: List[FrameAuditMetrics] = []
    audits: List[EngineeringAuditResult] = []
    annotated_paths: List[str] = []

    t0 = time.perf_counter()
    for idx, rec in enumerate(image_records):
        img_path = Path(rec["path"])
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        metrics = analyzer.analyze_frame(
            frame=frame,
            frame_idx=idx,
            timestamp_sec=float(idx * 5.0),
            lat=float(rec.get("lat", 20.2961)),
            lon=float(rec.get("lon", 85.8245)),
            condition_tag="streetview",
        )
        frame_metrics.append(metrics)

        audit_res: Optional[EngineeringAuditResult] = None
        if audit_all_frames or metrics.speed_risk_index >= risk_threshold:
            audit_res = auditor.audit_keyframe(frame, metrics)
            audits.append(audit_res)

        annotated = draw_hud_overlay(frame, metrics, audit_res)
        out_img = annotated_dir / f"audited_{idx:02d}_{img_path.stem}.png"
        cv2.imwrite(str(out_img), annotated)
        annotated_paths.append(str(out_img))

    elapsed = max(time.perf_counter() - t0, 1e-6)
    telemetry_csv = output_dir / "streetview_telemetry.csv"
    pd.DataFrame([m.to_dict() for m in frame_metrics]).to_csv(telemetry_csv, index=False)

    action_csv = output_dir / "streetview_pwd_action_sheet.csv"
    export_pwd_action_sheet(audits, action_csv)

    map_html = output_dir / "streetview_risk_map.html"
    export_leaflet_risk_map(frame_metrics, audits, map_html)

    low_conf = sum(1 for m in frame_metrics if m.confidence_level == "LOW_VISIBILITY_WARNING")
    return {
        "mode": "streetview_or_real_photos",
        "detector_backend": analyzer.detector_backend,
        "audit_backend": f"Gemini ({auditor.model_name})" if auditor.is_live_gemini else "Offline IRC Rule-Engine",
        "images_audited": len(frame_metrics),
        "elapsed_sec": round(elapsed, 2),
        "avg_speed_risk": round(float(np.mean([m.speed_risk_index for m in frame_metrics])), 1) if frame_metrics else 0.0,
        "max_speed_risk": round(float(np.max([m.speed_risk_index for m in frame_metrics])), 1) if frame_metrics else 0.0,
        "min_recommended_speed_kmph": int(min(m.recommended_speed_kmph for m in frame_metrics)) if frame_metrics else 80,
        "flagged_audits": len(audits),
        "low_confidence_pct": round(100.0 * low_conf / max(len(frame_metrics), 1), 1),
        "outputs": {
            "annotated_frames": annotated_paths,
            "pwd_action_sheet_csv": str(action_csv),
            "risk_map_html": str(map_html),
            "telemetry_csv": str(telemetry_csv),
        },
    }


def run_video_audit(
    video_path: Path,
    output_dir: Path,
    api_key: Optional[str] = None,
    risk_threshold: float = 55.0,
    sample_stride: int = 2,
    max_gemini_calls: int = 5,
    start_lat: float = 20.2961,
    start_lon: float = 85.8245,
    condition_tag: str = "auto",
    use_yolo: bool = True,
) -> Dict:
    """Run Stage-1 + Stage-2 audit on a single dashcam video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video_path = output_dir / f"{video_path.stem}_audited.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    analyzer = VisibilityAndRiskAnalyzer(use_yolo=use_yolo)
    auditor = GeminiRoadAuditor(api_key=api_key)

    frame_metrics: List[FrameAuditMetrics] = []
    audits: List[EngineeringAuditResult] = []
    latest_audit: Optional[EngineeringAuditResult] = None
    last_audit_frame = -999
    min_audit_gap = int(fps * 1.5)

    best_preview_frame: Optional[np.ndarray] = None
    best_preview_risk = -1.0

    t0 = time.perf_counter()
    frame_idx = 0
    processed_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % max(sample_stride, 1) == 0:
            ts = frame_idx / fps
            lat = start_lat + (ts * 0.00011)
            lon = start_lon + (ts * 0.00009)
            metrics = analyzer.analyze_frame(
                frame=frame,
                frame_idx=frame_idx,
                timestamp_sec=ts,
                lat=lat,
                lon=lon,
                condition_tag=condition_tag,
            )
            frame_metrics.append(metrics)
            processed_count += 1

            if (
                metrics.speed_risk_index >= risk_threshold
                and len(audits) < max_gemini_calls
                and (frame_idx - last_audit_frame) >= min_audit_gap
            ):
                latest_audit = auditor.audit_keyframe(frame, metrics)
                audits.append(latest_audit)
                last_audit_frame = frame_idx

            annotated = draw_hud_overlay(frame, metrics, latest_audit)
            if metrics.speed_risk_index > best_preview_risk:
                best_preview_risk = metrics.speed_risk_index
                best_preview_frame = annotated.copy()
        else:
            annotated = (
                draw_hud_overlay(frame, frame_metrics[-1], latest_audit)
                if frame_metrics
                else frame
            )

        writer.write(annotated)
        frame_idx += 1

    elapsed = max(time.perf_counter() - t0, 1e-6)
    cap.release()
    writer.release()

    preview_png = output_dir / f"{video_path.stem}_peak_risk_frame.png"
    if best_preview_frame is not None:
        cv2.imwrite(str(preview_png), best_preview_frame)

    telemetry_csv = output_dir / f"{video_path.stem}_telemetry.csv"
    pd.DataFrame([m.to_dict() for m in frame_metrics]).to_csv(telemetry_csv, index=False)

    action_csv = output_dir / f"{video_path.stem}_pwd_action_sheet.csv"
    export_pwd_action_sheet(audits, action_csv)

    map_html = output_dir / f"{video_path.stem}_risk_map.html"
    export_leaflet_risk_map(frame_metrics, audits, map_html)

    low_conf_count = sum(1 for m in frame_metrics if m.confidence_level == "LOW_VISIBILITY_WARNING")
    failure_counts: Dict[str, int] = {}
    for m in frame_metrics:
        for flag in m.failure_flags:
            failure_counts[flag] = failure_counts.get(flag, 0) + 1

    return {
        "video": video_path.name,
        "condition": condition_tag,
        "detector_backend": analyzer.detector_backend,
        "audit_backend": f"Gemini ({auditor.model_name})" if auditor.is_live_gemini else "Offline IRC Rule-Engine",
        "total_frames": frame_idx,
        "analyzed_frames": processed_count,
        "throughput_fps": round(frame_idx / elapsed, 1),
        "avg_speed_risk": round(float(np.mean([m.speed_risk_index for m in frame_metrics])), 1) if frame_metrics else 0.0,
        "max_speed_risk": round(float(np.max([m.speed_risk_index for m in frame_metrics])), 1) if frame_metrics else 0.0,
        "min_recommended_speed_kmph": int(min(m.recommended_speed_kmph for m in frame_metrics)) if frame_metrics else 80,
        "flagged_audits": len(audits),
        "low_confidence_pct": round(100.0 * low_conf_count / max(len(frame_metrics), 1), 1),
        "failure_flags_breakdown": failure_counts,
        "outputs": {
            "audited_video": str(out_video_path),
            "peak_preview_png": str(preview_png),
            "pwd_action_sheet_csv": str(action_csv),
            "risk_map_html": str(map_html),
            "telemetry_csv": str(telemetry_csv),
        },
    }


def run_benchmark(base_dir: Path, api_key: Optional[str] = None) -> List[Dict]:
    """Run honest multi-condition evaluation across Daylight, Night+Glare, and Rain+Wet."""
    sample_dir = base_dir / "sample_data"
    out_root = base_dir / "outputs" / "benchmark"
    out_root.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("rural_daylight.mp4", "daylight", 20.2961, 85.8245),
        ("rural_night_glare.mp4", "night_glare", 20.3120, 85.8410),
        ("rural_rain_wet.mp4", "rain_wet", 20.3280, 85.8590),
    ]

    results: List[Dict] = []
    for fname, cond, lat, lon in scenarios:
        vpath = sample_dir / fname
        if not vpath.exists():
            raise FileNotFoundError(
                f"Missing sample clip {vpath}. Run `python scripts/generate_sample_clips.py` first."
            )
        res = run_video_audit(
            video_path=vpath,
            output_dir=out_root / cond,
            api_key=api_key,
            start_lat=lat,
            start_lon=lon,
            condition_tag=cond,
        )
        results.append(res)

    (out_root / "benchmark_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    table_rows = [
        {
            "Condition": r["condition"],
            "Throughput_FPS": r["throughput_fps"],
            "Avg_Risk_0_100": r["avg_speed_risk"],
            "Peak_Risk_0_100": r["max_speed_risk"],
            "Min_Safe_Speed_kmph": r["min_recommended_speed_kmph"],
            "Flagged_Audits": r["flagged_audits"],
            "Low_Confidence_Pct": r["low_confidence_pct"],
            "Top_Failure_Modes": ", ".join(r["failure_flags_breakdown"].keys()) or "None",
        }
        for r in results
    ]
    pd.DataFrame(table_rows).to_csv(out_root / "benchmark_table.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="GramSpeed AI — Theme 01 Rural Road Speed-Risk Auditor")
    parser.add_argument("--video", type=str, help="Path to input dashcam .mp4 video")
    parser.add_argument("--images", type=str, help="Folder of real Google Street View screenshots or road photos")
    parser.add_argument("--streetview", action="store_true", help="Fetch real Google Street View corridor via Maps API")
    parser.add_argument("--start", type=str, default="20.2961,85.8245", help="Start lat,lon for Street View sweep")
    parser.add_argument("--end", type=str, default="20.3050,85.8320", help="End lat,lon for Street View sweep")
    parser.add_argument("--points", type=int, default=6, help="Number of Street View waypoints to sample")
    parser.add_argument("--maps-key", type=str, default=None, help="Optional Google Maps API key")
    parser.add_argument("--output-dir", type=str, default="outputs/single_run", help="Output folder")
    parser.add_argument("--api-key", type=str, default=None, help="Optional Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--risk-threshold", type=float, default=55.0, help="Risk threshold to trigger Stage-2 audit")
    parser.add_argument("--run-benchmark", action="store_true", help="Run Day / Night+Glare / Rain benchmark suite")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = Path(args.output_dir)

    if args.run_benchmark:
        print(json.dumps(run_benchmark(base_dir, api_key=args.api_key), indent=2))
    elif args.streetview:
        slat, slon = [float(x.strip()) for x in args.start.split(",")]
        elat, elon = [float(x.strip()) for x in args.end.split(",")]
        records = fetch_streetview_corridor(
            slat, slon, elat, elon, out_dir / "raw_streetview", api_key=args.maps_key, num_points=args.points
        )
        print(json.dumps(run_image_batch_audit(records, out_dir, api_key=args.api_key), indent=2))
    elif args.images:
        slat, slon = [float(x.strip()) for x in args.start.split(",")]
        records = load_image_folder(Path(args.images), start_lat=slat, start_lon=slon)
        print(json.dumps(run_image_batch_audit(records, out_dir, api_key=args.api_key), indent=2))
    elif args.video:
        print(
            json.dumps(
                run_video_audit(
                    video_path=Path(args.video),
                    output_dir=out_dir,
                    api_key=args.api_key,
                    risk_threshold=args.risk_threshold,
                ),
                indent=2,
            )
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
