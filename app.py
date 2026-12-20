"""
GramSpeed AI — Interactive Streamlit Dashboard (Theme 01: Safer Speeds on Rural Roads & Highways).

Supports 3 real-world audit modes:
1. Real Google Street View Screenshots / Road Photos (₹0, no Maps key needed)
2. Automated Google Street View Corridor Sweep (GPS + Google Maps API key)
3. Real Indian Highway Dashcam Video (.mp4)

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from run_audit import run_video_audit, run_image_batch_audit
from src.streetview_auditor import fetch_streetview_corridor

st.set_page_config(
    page_title="GramSpeed AI — Rural Highway Speed-Risk Auditor",
    page_icon="🛣️",
    layout="wide",
)

st.title("GramSpeed AI — Zero-Hardware Rural Highway Speed-Risk & Street View Auditor")
st.caption(
    "IIT Madras CoERS Road Safety Hackathon 2027 · Theme 01: Safer Speeds on Rural Roads and Highways"
)

with st.sidebar:
    st.header("1. Choose Audit Mode")
    mode = st.radio(
        "Input Source",
        [
            "Real Street View / Road Photos (₹0)",
            "Google Street View API Corridor Sweep",
            "Dashcam Video (.mp4)",
        ],
    )

    st.header("2. AI & API Keys")
    gemini_key = st.text_input(
        "Gemini API Key (Free AI Studio)",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Enables live Gemini 2.5 Flash inspection of potholes, unmarked speed bumps, and IRC fixes.",
    )
    maps_key = ""
    if mode == "Google Street View API Corridor Sweep":
        maps_key = st.text_input(
            "Google Maps Static Street View Key",
            value=os.environ.get("GOOGLE_MAPS_API_KEY", ""),
            type="password",
        )

    st.header("3. Corridor Settings")
    start_lat = st.number_input("Start Latitude", value=20.2961, format="%.5f")
    start_lon = st.number_input("Start Longitude", value=85.8245, format="%.5f")
    risk_threshold = st.slider("Stage-2 Audit Risk Threshold", 30, 85, 50, 5)


def _render_image_audit_results(summary: dict) -> None:
    st.success(
        f"Audited {summary['images_audited']} real road frames in {summary['elapsed_sec']}s | "
        f"Detector: {summary['detector_backend']} | Auditor: {summary['audit_backend']}"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Speed-Risk", f"{summary['avg_speed_risk']} / 100")
    c2.metric("Peak Speed-Risk", f"{summary['max_speed_risk']} / 100")
    c3.metric("Min Safe Speed", f"{summary['min_recommended_speed_kmph']} km/h")
    c4.metric("Audited Segments", f"{summary['flagged_audits']}")

    t1, t2, t3 = st.tabs(["Annotated Street View Frames", "Interactive Risk Map", "PWD Action Sheet"])
    with t1:
        cols = st.columns(2)
        for idx, p in enumerate(summary["outputs"]["annotated_frames"]):
            cols[idx % 2].image(p, caption=Path(p).name, use_container_width=True)
    with t2:
        map_html = Path(summary["outputs"]["risk_map_html"])
        if map_html.exists():
            components.html(map_html.read_text(encoding="utf-8"), height=520, scrolling=False)
    with t3:
        action_csv = Path(summary["outputs"]["pwd_action_sheet_csv"])
        if action_csv.exists():
            df = pd.read_csv(action_csv)
            st.dataframe(df, use_container_width=True)
            st.download_button("Download PWD Action Sheet (.csv)", action_csv.read_bytes(), action_csv.name, "text/csv")


if mode == "Real Street View / Road Photos (₹0)":
    st.info(
        "Open Google Maps Street View on any Indian rural highway (e.g., NH-16 Odisha or state highways), "
        "capture 3–8 screenshots showing potholes, unmarked speed bumps, or blind curves, and upload them below."
    )
    uploads = st.file_uploader(
        "Upload Real Google Street View Screenshots or Road Photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Run Street View Pothole & Speed-Risk Audit", type="primary"):
        tmp_dir = Path(tempfile.mkdtemp(prefix="gramspeed_sv_"))
        records = []
        for idx, f in enumerate(uploads):
            p = tmp_dir / f.name
            p.write_bytes(f.read())
            records.append(
                {
                    "path": p,
                    "lat": round(start_lat + idx * 0.0009, 6),
                    "lon": round(start_lon + idx * 0.0007, 6),
                    "heading": 0.0,
                }
            )
        with st.spinner("Inspecting potholes, speed bumps, lane visibility, and IRC fixes..."):
            summary = run_image_batch_audit(
                records, tmp_dir / "out", api_key=gemini_key or None, risk_threshold=float(risk_threshold)
            )
        _render_image_audit_results(summary)

elif mode == "Google Street View API Corridor Sweep":
    c_a, c_b, c_c = st.columns(3)
    end_lat = c_a.number_input("End Latitude", value=20.3050, format="%.5f")
    end_lon = c_b.number_input("End Longitude", value=85.8320, format="%.5f")
    num_pts = c_c.slider("Waypoints to Sample", 3, 15, 6)
    if st.button("Fetch Street View & Audit Corridor", type="primary"):
        if not maps_key:
            st.error("Please enter a Google Maps Static Street View API key in the sidebar (or switch to the ₹0 Screenshot upload mode).")
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="gramspeed_sv_api_"))
            with st.spinner("Fetching real Google Street View panoramas & running AI audit..."):
                records = fetch_streetview_corridor(
                    start_lat, start_lon, end_lat, end_lon, tmp_dir / "raw", api_key=maps_key, num_points=num_pts
                )
                summary = run_image_batch_audit(
                    records, tmp_dir / "out", api_key=gemini_key or None, risk_threshold=float(risk_threshold)
                )
            _render_image_audit_results(summary)

else:
    sample_dir = Path(__file__).resolve().parent / "sample_data"
    sample_files = sorted(sample_dir.glob("*.mp4")) if sample_dir.exists() else []
    sample_choice = st.selectbox(
        "Pick a bundled test clip or upload your own dashcam video:",
        ["-- Upload my own dashcam clip --"] + [f.name for f in sample_files],
    )
    uploaded = st.file_uploader("Upload Indian Rural/Highway Dashcam Clip (.mp4)", type=["mp4", "mov", "avi"])
    video_to_run: Path | None = None
    if uploaded is not None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="gramspeed_vid_"))
        video_to_run = tmp_dir / uploaded.name
        video_to_run.write_bytes(uploaded.read())
    elif sample_choice != "-- Upload my own dashcam clip --":
        video_to_run = sample_dir / sample_choice

    if video_to_run is not None and st.button("Run Dashcam Video Audit", type="primary"):
        out_dir = Path(tempfile.mkdtemp(prefix="gramspeed_out_"))
        with st.spinner("Running Stage-1 Computer Vision + Stage-2 IRC Engineering Auditor..."):
            summary = run_video_audit(
                video_path=video_to_run,
                output_dir=out_dir,
                api_key=gemini_key or None,
                risk_threshold=float(risk_threshold),
                start_lat=float(start_lat),
                start_lon=float(start_lon),
            )
        st.success(f"Audit complete at {summary['throughput_fps']} FPS | Auditor: {summary['audit_backend']}")
        preview_png = Path(summary["outputs"]["peak_preview_png"])
        if preview_png.exists():
            st.image(str(preview_png), caption="Peak-Risk Annotated Frame", use_container_width=True)
        map_html = Path(summary["outputs"]["risk_map_html"])
        if map_html.exists():
            components.html(map_html.read_text(encoding="utf-8"), height=480, scrolling=False)
