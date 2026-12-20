"""
Generates 3 lightweight, reproducible synthetic Indian rural highway dashcam
test clips (Daylight, Night + Oncoming Glare, Rain + Wet Road) so any judge
can execute and verify the PoC repository immediately without external downloads.

For your 2-minute Demo Video (Card 03), drop real Creative Commons / self-recorded
Indian highway dashcam clips into `sample_data/` and run `run_audit.py` or `app.py`.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


def _draw_base_road(w: int, h: int, frame_idx: int, mode: str) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if mode == "daylight":
        sky_color = (210, 175, 130)
        ground_color = (65, 115, 70)
        road_color = (82, 84, 88)
    elif mode == "night_glare":
        sky_color = (18, 16, 22)
        ground_color = (16, 20, 18)
        road_color = (28, 30, 34)
    else:  # rain_wet
        sky_color = (125, 128, 132)
        ground_color = (50, 72, 55)
        road_color = (55, 58, 64)

    horizon = int(h * 0.44)
    img[:horizon, :] = sky_color
    img[horizon:, :] = ground_color

    # Perspective rural 2-lane undivided road polygon
    pts = np.array(
        [
            [int(w * 0.43), horizon],
            [int(w * 0.57), horizon],
            [int(w * 0.92), h],
            [int(w * 0.08), h],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], road_color)

    # Moving lane markings (clear in daylight, faded/missing in night & rain)
    if mode == "daylight":
        cv2.line(img, (int(w * 0.435), horizon), (int(w * 0.11), h), (235, 235, 235), 3)
        cv2.line(img, (int(w * 0.565), horizon), (int(w * 0.89), h), (235, 235, 235), 3)
        for seg in range(6):
            t = ((seg * 0.18 + (frame_idx % 20) * 0.009) % 1.0)
            y1 = int(horizon + t * (h - horizon))
            y2 = min(h - 1, y1 + int(12 + 24 * t))
            cv2.line(img, (w // 2, y1), (w // 2, y2), (40, 210, 235), max(2, int(2 + 3 * t)))
    elif mode == "rain_wet":
        # Faint wet reflections instead of crisp markings
        cv2.line(img, (int(w * 0.435), horizon), (int(w * 0.11), h), (105, 108, 112), 2)

    # Unmarked speed breaker / pothole patch approaching in mid-clip
    if 25 <= frame_idx <= 65:
        prog = (frame_idx - 25) / 40.0
        by = int(horizon + (0.25 + 0.65 * prog) * (h - horizon))
        half_w = int(w * (0.08 + 0.25 * prog))
        thickness = max(4, int(5 + 14 * prog))
        cv2.rectangle(img, (w // 2 - half_w, by), (w // 2 + half_w, by + thickness), (45, 42, 40), -1)
        # Rough texture lines across hazard
        for k in range(0, half_w * 2, 12):
            cv2.line(img, (w // 2 - half_w + k, by), (w // 2 - half_w + k + 4, by + thickness), (95, 92, 88), 1)

    # Roadside two-wheeler / pedestrian silhouette encroaching on shoulder
    if 35 <= frame_idx <= 80:
        prog = (frame_idx - 35) / 45.0
        px = int(w * (0.64 + 0.14 * prog))
        py = int(horizon + (0.22 + 0.45 * prog) * (h - horizon))
        rad = max(5, int(6 + 10 * prog))
        col = (35, 45, 190) if mode == "daylight" else (50, 55, 75)
        cv2.rectangle(img, (px - rad, py - rad * 2), (px + rad, py + rad), col, -1)
        cv2.circle(img, (px, py - rad * 2 - 4), max(4, rad // 2), (180, 170, 160), -1)

    # Night oncoming high-beam glare bloom
    if mode == "night_glare":
        # Ego headlight cone on lower road
        cone = np.zeros_like(img)
        cone_pts = np.array([[w // 2 - 90, h], [w // 2 + 90, h], [w // 2 + 160, horizon + 45], [w // 2 - 160, horizon + 45]])
        cv2.fillPoly(cone, [cone_pts], (45, 45, 38))
        img = cv2.add(img, cone)

        if 20 <= frame_idx <= 75:
            prog = (frame_idx - 20) / 55.0
            gx = int(w * (0.46 - 0.12 * prog))
            gy = int(horizon + 12 + 35 * prog)
            bloom_r = int(26 + 52 * prog)
            glare = np.zeros_like(img, dtype=np.float32)
            cv2.circle(glare, (gx - 14, gy), bloom_r, (255, 255, 245), -1)
            cv2.circle(glare, (gx + 14, gy), bloom_r, (255, 255, 245), -1)
            glare = cv2.GaussianBlur(glare, (0, 0), sigmaX=18)
            img = np.clip(img.astype(np.float32) + glare * 1.15, 0, 255).astype(np.uint8)

    # Rain streaks & wiper/haze blur
    if mode == "rain_wet":
        rng = np.random.default_rng(1000 + frame_idx)
        for _ in range(180):
            rx = int(rng.integers(0, w))
            ry = int(rng.integers(0, h))
            cv2.line(img, (rx, ry), (rx - 4, ry + 18), (175, 185, 195), 1)
        img = cv2.GaussianBlur(img, (9, 9), 0)

    return img


def generate_all(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    w, h, fps, n_frames = 640, 360, 20.0, 90  # 4.5 seconds each

    clips = [
        ("rural_daylight.mp4", "daylight"),
        ("rural_night_glare.mp4", "night_glare"),
        ("rural_rain_wet.mp4", "rain_wet"),
    ]
    for fname, mode in clips:
        out_path = output_dir / fname
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for idx in range(n_frames):
            writer.write(_draw_base_road(w, h, idx, mode))
        writer.release()
        print(f"Generated {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_all(root / "sample_data")
