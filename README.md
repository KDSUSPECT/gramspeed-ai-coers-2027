# GramSpeed AI — Zero-Hardware Rural Highway Speed-Risk & Street View Auditor

> **IIT Madras CoERS Road Safety Hackathon 2027 · Theme 01: Safer Speeds on Rural Roads and Highways**

## 1. Theme and Problem
- **Theme:** Theme 01 — Safer Speeds on Rural Roads and Highways.
- **Problem:** In 2024, rural areas accounted for **70.8% of road deaths** in India, over-speeding was linked to roughly **70% of crashes**, and National Highways carried **36.6% of deaths on ~31% of accidents** (CoERS IIT Madras / MoRTH data). Rural highways lack speed cameras, street lighting, and regular safety audits—and dedicated road-survey vans cost ₹50+ lakh per unit. Authorities typically identify blackspots *reactively* only after repeated fatalities occur.

## 2. Solution Overview
**GramSpeed AI** is a **₹0-hardware proactive Speed-Risk, Pothole, Speed-Bump & Night-Visibility Auditor** that works on **both Google Street View imagery (for remote pre-field audits) and smartphone dashcam video (for live day/night/rain corridor audits)**.
- **Who uses it:** State Public Works Departments (PWD), NHAI Regional Offices, District Road Safety Committees, and State Transport Corporations (OSRTC/TNSTC).
- **What it outputs:** Annotated HUD frames/videos highlighting potholes, unmarked speed bumps, and visibility hazards, an interactive geospatial Leaflet Risk Map, and a prioritized **PWD Action Sheet (CSV)** with recommended safe operating speeds and low-cost IRC-aligned fixes in ₹.

## 3. How It Works
GramSpeed AI uses a **two-stage hybrid architecture** built for ₹0 hardware cost and near-₹0 API cost:
1. **Input Layer (`src/streetview_auditor.py`, `run_audit.py`):**
   - **Google Street View Static API Corridor Sweep:** Samples GPS waypoints along any Indian highway/rural road, computes forward road bearing (`heading`), sets `pitch=-8` to expose road-surface potholes and unmarked speed bumps, and fetches real Street View imagery.
   - **₹0 Street View Screenshot / Real Photo Folder Mode:** Accepts uploaded Google Street View screenshots or phone road photos (`.jpg`/`.png`) with zero Maps API billing required.
   - **Smartphone Dashcam Video Mode:** Audits `.mp4` footage across daylight, night/glare, and monsoon rain.
2. **Stage 1 — Fast Computer Vision & Visibility Analyzer (`src/visibility_analyzer.py`):**
   - Measures ambient luminance, oncoming headlight glare saturation, lane-marking visibility (HSV + Canny/Hough), road surface anomaly texture (Sobel energy), and rain/motion blur sharpness (Laplacian variance).
   - Runs **YOLOv8n** (`ultralytics`) when installed for vulnerable road user (pedestrian, two-wheeler, livestock) detection, with an automatic CPU-only **OpenCV fallback**.
   - Outputs a composite **Speed-Risk Index (0–100)**, **Recommended Safe Speed (km/h)**, and explicit **Confidence / Failure Flags** (`HIGH`, `MEDIUM`, `LOW_VISIBILITY_WARNING`).
3. **Stage 2 — Multimodal IRC Engineering Auditor (`src/gemini_auditor.py`):**
   - Calls **Gemini 2.5 Flash** (`google-genai` SDK) on Street View captures and flagged high-risk dashcam frames to identify **potholes, unmarked speed bumps, faded markings, shoulder drop-offs, and blind curves**, returning structured **IRC:67 / IRC:35 / IRC:99** countermeasures with ₹ cost estimates.
   - Falls back cleanly to a transparent **Offline IRC Rule-Engine** when `GEMINI_API_KEY` is not set.

## 4. Setup and Run

### Option A: Interactive Streamlit Dashboard (Recommended for Live Demo)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pick **Real Street View / Road Photos (₹0)** to upload real Google Maps Street View screenshots of Indian rural roads (showing potholes & unmarked speed bumps), **Google Street View API Corridor Sweep** for automated GPS scanning, or **Dashcam Video (.mp4)**.

### Option B: CLI Commands
```bash
# 1) Audit a folder of real Google Street View screenshots or phone road photos (₹0)
export GEMINI_API_KEY="your-google-ai-studio-key"
python run_audit.py --images sample_images/ --output-dir outputs/streetview_audit

# 2) Automated Google Street View Static API corridor sweep (requires GOOGLE_MAPS_API_KEY)
export GOOGLE_MAPS_API_KEY="your-maps-static-key"
python run_audit.py --streetview --start 20.2961,85.8245 --end 20.3050,85.8320 --points 8

# 3) Run the offline 3-condition stress-test benchmark (Daylight, Night+Glare, Rain+Wet)
python scripts/generate_sample_clips.py
python run_audit.py --run-benchmark
```

### Option C: Google Colab (Free / Pro GPU)
Open `GramSpeed_AI_Colab.ipynb` in Google Colab, paste your free Google AI Studio `GEMINI_API_KEY`, upload real Street View screenshots or Indian highway dashcam clips, and run all cells.

## 5. Data and Components
- **Software Stack (₹0 Hardware Cost):** Python 3.11, OpenCV, NumPy, Pandas, Streamlit, Leaflet.js (OpenStreetMap), Ultralytics YOLOv8n (COCO weights, CC BY 4.0), Google Gemini 2.5 Flash (`google-genai`), and optional Google Maps Street View Static API.
- **References & Credits:** CoERS IIT Madras / MoRTH 2024 Road Safety Statistics; IRC:67, IRC:35, IRC:99 guidelines; IDD (Indian Driving Dataset, IIIT Hyderabad) and BDD100K problem framing. Bundled `sample_data/*.mp4` clips are lightweight synthetic test fixtures for instant offline reproducibility; real Street View screenshots or dashcam clips should be used for field pilots and the demo video.

## 6. Results & Honest Failure-Mode Analysis (CoERS Rule #02)
Measured on the bundled 3-condition stress-test suite (CPU-only OpenCV fallback + Offline IRC engine; 640×360 @ 20 FPS, stride=2):

| Condition | Throughput (FPS) | Avg Speed-Risk (0–100) | Peak Speed-Risk (0–100) | Min Recommended Speed | Flagged Audits | Low-Confidence Frames (%) | Triggered Failure Flags |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Daylight Rural** | 302.3 | 8.7 | 15.1 | 75 km/h | 0 | 0.0% | None |
| **Night + Oncoming Glare** | 281.1 | 56.0 | 68.8 | 45 km/h | 3 | 82.2% | `high_beam_glare_washout`, `absent_or_faded_lane_markings`, `rain_or_motion_blur_degradation` |
| **Rain + Wet Road** | 257.8 | 40.0 | 40.3 | 60 km/h | 0 | 100.0% | `rain_or_motion_blur_degradation`, `absent_or_faded_lane_markings` |

Raw results: `benchmark_table.csv` and `benchmark_summary.json` (in this repo's root).

### Where the System Fails (Reported Honestly)
1. **Street View Freshness & Coverage:** Google Street View captures are daytime-only and may be months old; newly formed monsoon potholes or night-time headlight glare require the smartphone dashcam video mode for live verification.
2. **Severe Oncoming High-Beam Glare (Night):** When glare saturates >4.5% of the mid-horizon band, lane markings and dark-clothed roadside VRUs behind the glare cone cannot be resolved; the system explicitly raises `high_beam_glare_washout` and lowers confidence to `LOW_VISIBILITY_WARNING`.
3. **Heavy Rain & Wiper Blur:** When Laplacian sharpness drops below 45, surface anomaly and lane-edge detection degrade severely (100% low-confidence rate); the system recommends conservative speed reduction and flags the stretch for dry-weather re-audit.

## 7. Demo and Pitch Links

* 2-Minute Demo Video (Google Drive): <https://drive.google.com/file/d/1Ku_TX5Mab9FUsT-YA3TWAm_YwY0DUppz/view?usp=sharing>
* Pitch Deck PDF/PPT (Google Drive): <https://docs.google.com/presentation/d/1DXG4bHpvvbTYGltI_X4hn_tS-6_PeX_J/edit?usp=sharing&ouid=114873594196816770586&rtpof=true&sd=true>

## 8. Team

**Team Prana Pioneers**, SRM Easwari College, Chennai

* Sushaanth M: Computer Vision & Street View Pipeline
* Bharatwaj V: Multimodal AI, IRC Standards & Benchmarking
* Yogeshwaran S: Dashboard, Pitch Deck & Documentation
