"""
Google Street View & Real Road-Image Corridor Auditor.

Supports two zero-budget modes for real Indian rural roads & highways:
1. Automated Google Street View Static API Corridor Sweep:
   Samples GPS waypoints along a rural highway/NH stretch, computes the
   forward road bearing, sets pitch=-8 (angled toward road surface to expose
   potholes, unmarked speed bumps, and faded lane markings), and fetches real
   Street View imagery via GOOGLE_MAPS_API_KEY.
2. Zero-API-Key Real Photo / Street View Screenshot Mode:
   Audits any folder of real Google Street View screenshots or smartphone road
   photos (.jpg/.png/.webp) directly—no billing or Maps API key required.
"""

from __future__ import annotations

import math
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def compute_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute compass bearing (0-360 deg) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def interpolate_corridor(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    num_points: int = 8,
) -> List[Tuple[float, float, float]]:
    """Return list of (lat, lon, heading_deg) waypoints along a highway segment."""
    heading = compute_bearing(start_lat, start_lon, end_lat, end_lon)
    if num_points <= 1:
        return [(start_lat, start_lon, heading)]
    pts: List[Tuple[float, float, float]] = []
    for i in range(num_points):
        frac = i / (num_points - 1)
        lat = start_lat + frac * (end_lat - start_lat)
        lon = start_lon + frac * (end_lon - start_lon)
        pts.append((round(lat, 6), round(lon, 6), round(heading, 1)))
    return pts


def fetch_streetview_corridor(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    output_dir: Path,
    api_key: Optional[str] = None,
    num_points: int = 8,
    pitch: int = -8,
    fov: int = 90,
    size: str = "640x480",
) -> List[Dict]:
    """
    Fetch real Google Street View frames along a rural highway corridor.
    Returns list of dicts: {path, lat, lon, heading}.
    """
    key = (api_key or os.environ.get("GOOGLE_MAPS_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "GOOGLE_MAPS_API_KEY is required for automated Street View fetching. "
            "For ₹0 no-key usage, save Street View screenshots to a folder and run with --images."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    waypoints = interpolate_corridor(start_lat, start_lon, end_lat, end_lon, num_points=num_points)
    fetched: List[Dict] = []

    for idx, (lat, lon, heading) in enumerate(waypoints):
        params = urllib.parse.urlencode(
            {
                "size": size,
                "location": f"{lat},{lon}",
                "heading": heading,
                "pitch": pitch,
                "fov": fov,
                "source": "outdoor",
                "key": key,
            }
        )
        url = f"https://maps.googleapis.com/maps/api/streetview?{params}"
        img_path = output_dir / f"sv_{idx:02d}_{lat:.5f}_{lon:.5f}.jpg"
        urllib.request.urlretrieve(url, str(img_path))

        # Verify image decoded properly
        img = cv2.imread(str(img_path))
        if img is not None and img.size > 0:
            fetched.append({"path": img_path, "lat": lat, "lon": lon, "heading": heading})

    return fetched


def load_image_folder(
    image_dir: Path,
    start_lat: float = 20.2961,
    start_lon: float = 85.8245,
) -> List[Dict]:
    """Load real road photos or Google Street View screenshots from a folder."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    records: List[Dict] = []
    for idx, p in enumerate(files):
        records.append(
            {
                "path": p,
                "lat": round(start_lat + idx * 0.0009, 6),
                "lon": round(start_lon + idx * 0.0007, 6),
                "heading": 0.0,
            }
        )
    return records
