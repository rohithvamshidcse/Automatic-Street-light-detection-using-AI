"""Synthetic roadside camera renderer and computer vision detector.

Performs pixel-level analysis on rendered RGB road frames (using Pillow only)
to automatically detect:
  1. Ambient light level & atmospheric haze
  2. Individual street light lamp illumination state (OFF / DIM / MEDIUM / BRIGHT)
  3. Vehicles (headlights/taillights at night, silhouette contrast by day)
  4. Pedestrians along the sidewalk corridor
  5. Street light faults by comparing commanded power vs CV-detected output
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from .config import (
    CLASS_NAMES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    NUM_POLES,
    POLE_POSITIONS_M,
    ROAD_LENGTH_M,
    WEATHER_PROFILES,
)


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    """Load DejaVu fonts if available, falling back cleanly to Pillow default."""
    if mono:
        candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        )
    elif bold:
        candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
    else:
        candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class Vehicle:
    x_m: float
    speed_mps: float
    direction: int  # +1 rightbound (lower lane), -1 leftbound (upper lane)
    kind: str = "car"  # "car", "truck", "bike"
    color: Tuple[int, int, int] = (72, 118, 178)

    @property
    def length_m(self) -> float:
        return {"car": 4.4, "truck": 7.6, "bike": 2.1}.get(self.kind, 4.4)


@dataclass
class Pedestrian:
    x_m: float
    speed_mps: float
    direction: int  # +1 or -1
    coat_color: Tuple[int, int, int] = (210, 95, 80)


@dataclass
class SceneState:
    hour: float
    weather: str
    ambient_lux: float
    commanded_levels: List[float]  # Commanded dim ratio per pole [0..1]
    actual_faults: List[str]       # Ground-truth fault per pole: HEALTHY/BULB_OUT/LOW_OUTPUT/STUCK_ON
    vehicles: List[Vehicle] = field(default_factory=list)
    pedestrians: List[Pedestrian] = field(default_factory=list)
    frame_index: int = 0

    def physical_output(self, pole_idx: int) -> float:
        """True emitted light fraction of pole after applying physical fault."""
        cmd = self.commanded_levels[pole_idx]
        fault = self.actual_faults[pole_idx]
        if fault == "BULB_OUT":
            return 0.0
        if fault == "LOW_OUTPUT":
            return cmd * 0.28
        if fault == "STUCK_ON":
            return 1.0
        return cmd


@dataclass
class PoleCVResult:
    pole_idx: int
    lamp_x: int
    lamp_y: int
    center_lum: float
    ring_lum: float
    contrast_score: float
    estimated_output: float
    detected_state: str
    commanded_level: float
    fault_status: str
    detected_vehicles: int
    detected_pedestrian: bool
    confidence: float


@dataclass
class FrameDetectionReport:
    estimated_ambient_lum: float
    estimated_haze: float
    poles: List[PoleCVResult]
    vehicle_boxes: List[Tuple[int, int, int, int]]
    pedestrian_boxes: List[Tuple[int, int, int, int]]
    total_detected_vehicles: int
    total_detected_pedestrians: int


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _pole_screen_xy(pole_idx: int, w: int = FRAME_WIDTH, h: int = FRAME_HEIGHT) -> Tuple[int, int, int]:
    """Return (pole_base_x, lamp_x, lamp_y) in pixels."""
    margin = 36
    span = w - 2 * margin
    frac = POLE_POSITIONS_M[pole_idx] / ROAD_LENGTH_M
    base_x = int(margin + frac * span)
    lamp_x = base_x
    lamp_y = int(h * 0.34)
    return base_x, lamp_x, lamp_y


def _meters_to_px(x_m: float, w: int = FRAME_WIDTH) -> int:
    margin = 36
    span = w - 2 * margin
    return int(margin + (x_m / ROAD_LENGTH_M) * span)


def _pixel_lum(rgb: Tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def render_road_frame(
    scene: SceneState,
    w: int = FRAME_WIDTH,
    h: int = FRAME_HEIGHT,
) -> Image.Image:
    """Render a clean 2D synthetic camera RGB frame without HUD overlays."""
    base = Image.new("RGBA", (w, h), (10, 14, 24, 255))
    draw = ImageDraw.Draw(base)

    # Sky brightness parameter in [0, 1]
    solar = math.sin(math.pi * (scene.hour - 6.0) / 12.5)
    day_t = max(0.0, min(1.0, (solar + 0.12) / 0.55))
    twilight_t = math.exp(-((solar - 0.02) / 0.18) ** 2)
    weather_sev = WEATHER_PROFILES[scene.weather]["severity"]

    sky_top = _lerp_color((8, 12, 26), (56, 124, 198), day_t)
    sky_bot = _lerp_color((16, 22, 42), (176, 210, 236), day_t)
    if twilight_t > 0.15:
        sky_bot = _lerp_color(sky_bot, (214, 118, 72), twilight_t * 0.55)
        sky_top = _lerp_color(sky_top, (54, 42, 92), twilight_t * 0.45)

    # Desaturate & darken slightly in cloudy/rain/fog weather
    overcast_col = _lerp_color((28, 34, 44), (156, 166, 178), day_t)
    sky_top = _lerp_color(sky_top, overcast_col, weather_sev * 0.72)
    sky_bot = _lerp_color(sky_bot, overcast_col, weather_sev * 0.78)

    horizon_y = int(h * 0.60)
    sidewalk_y = int(h * 0.60)
    road_top_y = int(h * 0.68)
    road_bot_y = int(h * 0.94)

    # Vertical sky gradient
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        col = _lerp_color(sky_top, sky_bot, t)
        draw.line([(0, y), (w, y)], fill=col)

    # Stars & Moon at night
    rng = random.Random(101)
    if day_t < 0.35 and weather_sev < 0.55:
        star_alpha = int(200 * (1.0 - day_t / 0.35) * (1.0 - weather_sev))
        for _ in range(42):
            sx = rng.randint(8, w - 8)
            sy = rng.randint(8, int(horizon_y * 0.58))
            sr = rng.choice([1, 1, 1, 2])
            draw.ellipse([sx, sy, sx + sr, sy + sr], fill=(235, 240, 255, star_alpha))
        moon_x, moon_y = int(w * 0.87), int(h * 0.14)
        draw.ellipse([moon_x - 13, moon_y - 13, moon_x + 13, moon_y + 13], fill=(235, 238, 224, 210))
        draw.ellipse([moon_x - 8, moon_y - 15, moon_x + 16, moon_y + 9], fill=(*sky_top, 230))
    elif day_t >= 0.45 and weather_sev < 0.65:
        sun_frac = max(0.1, min(0.9, (scene.hour - 6.0) / 12.5))
        sun_x = int(w * (0.1 + 0.8 * sun_frac))
        sun_y = int(horizon_y * (0.62 - 0.45 * max(0.0, solar)))
        draw.ellipse([sun_x - 18, sun_y - 18, sun_x + 18, sun_y + 18], fill=(255, 242, 190, 220))

    # Distant city silhouette (gives realistic urban horizon)
    b_col = _lerp_color((14, 18, 30), (92, 106, 126), day_t)
    b_col = _lerp_color(b_col, overcast_col, weather_sev * 0.35)
    bx = 0
    b_rng = random.Random(77)
    while bx < w:
        bw = b_rng.randint(24, 54)
        bh = b_rng.randint(22, 62)
        draw.rectangle([bx, horizon_y - bh, bx + bw - 2, horizon_y], fill=b_col)
        # Subtle lit windows at night
        if day_t < 0.45:
            win_col = (242, 208, 122, int(140 * (1.0 - day_t)))
            for wy in range(horizon_y - bh + 8, horizon_y - 8, 11):
                for wx in range(bx + 5, bx + bw - 9, 9):
                    if b_rng.random() < 0.28:
                        draw.rectangle([wx, wy, wx + 4, wy + 5], fill=win_col)
        bx += bw

    # Sidewalk & grass verge
    sw_col = _lerp_color((36, 40, 48), (146, 148, 146), day_t)
    draw.rectangle([0, sidewalk_y, w, road_top_y], fill=sw_col)
    draw.line([(0, road_top_y - 1), (w, road_top_y - 1)], fill=_lerp_color((64, 70, 80), (195, 195, 190), day_t), width=2)

    # Asphalt road surface
    road_col = _lerp_color((24, 27, 34), (82, 86, 94), day_t)
    draw.rectangle([0, road_top_y, w, road_bot_y], fill=road_col)
    draw.rectangle([0, road_bot_y, w, h], fill=_lerp_color((16, 20, 26), (56, 72, 52), day_t))

    # Lane divider dashes
    mid_lane_y = (road_top_y + road_bot_y) // 2
    dash_col = _lerp_color((130, 134, 120), (225, 224, 212), day_t)
    for dx in range(10, w, 46):
        draw.rectangle([dx, mid_lane_y - 2, dx + 26, mid_lane_y + 1], fill=dash_col)
    draw.line([(0, road_bot_y - 2), (w, road_bot_y - 2)], fill=dash_col, width=2)

    # Draw additive illumination cones on a separate overlay layer
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)

    pole_col = _lerp_color((54, 60, 72), (105, 114, 128), day_t)

    # 1. Draw poles & arms first (behind bright bulbs)
    for idx in range(NUM_POLES):
        base_x, lamp_x, lamp_y = _pole_screen_xy(idx, w, h)
        # Pole shaft
        draw.rectangle([base_x - 3, lamp_y + 4, base_x + 3, road_top_y + 2], fill=pole_col)
        # Pole base plinth
        draw.rectangle([base_x - 6, road_top_y - 7, base_x + 6, road_top_y + 2], fill=_lerp_color((38, 42, 52), (88, 94, 102), day_t))
        # Curved/T luminaire arm & housing
        draw.rectangle([lamp_x - 16, lamp_y - 4, lamp_x + 16, lamp_y + 3], fill=(42, 46, 56))
        draw.rectangle([lamp_x - 12, lamp_y + 2, lamp_x + 12, lamp_y + 8], fill=(32, 36, 44))

        out = scene.physical_output(idx)
        if out > 0.05:
            # Soft warm-amber / cool-white LED cone extending down to road
            cone_half_w = int(42 + 44 * out)
            cone_alpha = int((46 + 98 * out) * (1.0 - 0.35 * day_t))
            cone_color = (255, 224, 146, max(12, cone_alpha))
            gdraw.polygon(
                [
                    (lamp_x - 10, lamp_y + 8),
                    (lamp_x + 10, lamp_y + 8),
                    (lamp_x + cone_half_w, road_bot_y - 4),
                    (lamp_x - cone_half_w, road_bot_y - 4),
                ],
                fill=cone_color,
            )
            # Ground illumination pool ellipse
            pool_alpha = int((55 + 115 * out) * (1.0 - 0.45 * day_t))
            gdraw.ellipse(
                [lamp_x - cone_half_w, road_top_y + 4, lamp_x + cone_half_w, road_bot_y - 2],
                fill=(255, 232, 168, max(10, pool_alpha)),
            )
            # Halo around lamp head
            halo_r = int(14 + 14 * out)
            gdraw.ellipse(
                [lamp_x - halo_r, lamp_y + 4 - halo_r // 2, lamp_x + halo_r, lamp_y + 10 + halo_r // 2],
                fill=(255, 240, 185, int(75 + 110 * out)),
            )

    # Composite light cones before vehicles/pedestrians so vehicles stand out crisply
    base = Image.alpha_composite(base, glow_layer)
    draw = ImageDraw.Draw(base)

    # Re-draw crisp lamp LED emitter cores so CV ROI sees accurate brightness
    for idx in range(NUM_POLES):
        _, lamp_x, lamp_y = _pole_screen_xy(idx, w, h)
        out = scene.physical_output(idx)
        if out <= 0.02:
            emitter = (36, 40, 48, 255)
        else:
            # Map output [0..1] to bright yellow-white intensity (clearly distinguishable from sky)
            lum_r = int(145 + 110 * out)
            lum_g = int(130 + 122 * out)
            lum_b = int(75 + 150 * out)
            emitter = (min(255, lum_r), min(255, lum_g), min(255, lum_b), 255)
        draw.rectangle([lamp_x - 11, lamp_y + 2, lamp_x + 11, lamp_y + 10], fill=emitter)

    # 2. Draw pedestrians along sidewalk
    for ped in scene.pedestrians:
        px = _meters_to_px(ped.x_m, w)
        py_foot = road_top_y - 2
        # Body coat + legs + head
        draw.rectangle([px - 4, py_foot - 17, px + 4, py_foot - 7], fill=ped.coat_color)
        stride = 2 if (scene.frame_index // 2) % 2 == 0 else -2
        draw.line([(px - 2, py_foot - 7), (px - 2 + stride, py_foot)], fill=(26, 30, 42), width=2)
        draw.line([(px + 2, py_foot - 7), (px + 2 - stride, py_foot)], fill=(26, 30, 42), width=2)
        draw.ellipse([px - 3, py_foot - 24, px + 3, py_foot - 18], fill=(224, 188, 158))

    # 3. Draw vehicles with headlights & taillights
    hl_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hl_layer)

    for veh in scene.vehicles:
        cx = _meters_to_px(veh.x_m, w)
        vw = int(max(16, (veh.length_m / ROAD_LENGTH_M) * (w - 72) * 1.15))
        if veh.direction > 0:
            y_bot = road_bot_y - 8
        else:
            y_bot = mid_lane_y - 4
        vh = 22 if veh.kind == "truck" else (12 if veh.kind == "bike" else 16)
        x0, x1 = cx - vw // 2, cx + vw // 2
        y0, y1 = y_bot - vh, y_bot

        # Vehicle shadow
        draw.ellipse([x0 - 2, y1 - 3, x1 + 2, y1 + 3], fill=(8, 10, 14, 180))
        # Vehicle body
        draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=veh.color)
        if veh.kind == "car":
            cabin_x0 = x0 + int(vw * 0.20)
            cabin_x1 = x1 - int(vw * 0.22)
            draw.rounded_rectangle([cabin_x0, y0 - 7, cabin_x1, y0 + 2], radius=3, fill=veh.color)
            draw.rectangle([cabin_x0 + 3, y0 - 5, cabin_x1 - 3, y0 + 1], fill=(155, 200, 232))
        elif veh.kind == "truck":
            cab_w = max(12, vw // 4)
            if veh.direction > 0:
                draw.rectangle([x1 - cab_w, y0 + 2, x1 - 2, y1 - 2], fill=(204, 212, 224))
                draw.rectangle([x1 - cab_w + 2, y0 + 4, x1 - 4, y0 + 10], fill=(130, 178, 214))
            else:
                draw.rectangle([x0 + 2, y0 + 2, x0 + cab_w, y1 - 2], fill=(204, 212, 224))
                draw.rectangle([x0 + 4, y0 + 4, x0 + cab_w - 2, y0 + 10], fill=(130, 178, 214))

        # Headlights (front) and taillights (rear)
        front_x = x1 if veh.direction > 0 else x0
        rear_x = x0 if veh.direction > 0 else x1
        beam_dir = veh.direction
        hy = y1 - vh // 2 + 1

        # Emit crisp headlight beam especially visible in dusk/night
        beam_alpha = int(50 + 125 * (1.0 - day_t))
        hdraw.polygon(
            [
                (front_x, hy - 3),
                (front_x + beam_dir * 46, hy - 12),
                (front_x + beam_dir * 46, hy + 10),
                (front_x, hy + 3),
            ],
            fill=(255, 246, 198, beam_alpha),
        )
        draw.ellipse([front_x - 3, hy - 3, front_x + 3, hy + 3], fill=(255, 250, 210))
        draw.ellipse([rear_x - 2, hy - 3, rear_x + 2, hy + 3], fill=(245, 56, 56))

        # Wheels
        wr = 3 if veh.kind == "bike" else 4
        draw.ellipse([x0 + 4, y1 - wr, x0 + 4 + wr * 2, y1 + wr - 1], fill=(18, 20, 26))
        draw.ellipse([x1 - 4 - wr * 2, y1 - wr, x1 - 4, y1 + wr - 1], fill=(18, 20, 26))

    base = Image.alpha_composite(base, hl_layer)
    draw = ImageDraw.Draw(base)

    # 4. Weather effects (rain streaks & fog haze veil)
    w_rng = random.Random(scene.frame_index * 19 + 7)
    if scene.weather == "rain":
        rain_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rain_layer)
        for _ in range(95):
            rx = w_rng.randint(0, w)
            ry = w_rng.randint(0, h)
            rdraw.line([(rx, ry), (rx - 6, ry + 18)], fill=(195, 218, 245, 92), width=1)
        base = Image.alpha_composite(base, rain_layer)
    elif scene.weather == "fog":
        fog_col = _lerp_color((108, 118, 132), (218, 224, 232), day_t)
        fog_layer = Image.new("RGBA", (w, h), (*fog_col, 78))
        base = Image.alpha_composite(base, fog_layer)

    return base.convert("RGB")


def _mean_luminance(
    pixels,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    w: int,
    h: int,
) -> float:
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    total = 0.0
    count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            total += _pixel_lum(pixels[x, y])
            count += 1
    return total / count


def classify_visual_state(estimated_output: float) -> str:
    if estimated_output < 0.14:
        return "OFF"
    if estimated_output < 0.52:
        return "DIM"
    if estimated_output < 0.82:
        return "MEDIUM"
    return "BRIGHT"


def detect_fault(commanded_level: float, estimated_output: float) -> str:
    """Compare commanded LED duty cycle against CV-measured lamp output."""
    if commanded_level >= 0.30 and estimated_output < 0.13:
        return "BULB_OUT"
    if commanded_level >= 0.65 and estimated_output < 0.44:
        return "LOW_OUTPUT"
    if commanded_level <= 0.05 and estimated_output > 0.50:
        return "STUCK_ON"
    return "HEALTHY"


def analyze_frame(
    frame: Image.Image,
    commanded_levels: List[float],
    expected_weather: str = "clear",
    background_frame: Optional[Image.Image] = None,
) -> FrameDetectionReport:
    """Run pixel-based CV detection on a synthetic roadside RGB frame.

    When a static CCTV reference `background_frame` (empty corridor under the
    same lighting) is provided, foreground subtraction cleanly isolates moving
    vehicles and pedestrians even beneath overlapping street light pools.
    """
    w, h = frame.size
    px = frame.load()
    bg_px = background_frame.load() if background_frame is not None else None

    # 1. Estimate ambient sky luminance avoiding lamp head positions
    sky_samples = []
    for y in range(12, int(h * 0.28), 6):
        for x in range(16, w - 16, 14):
            sky_samples.append(_pixel_lum(px[x, y]))
    ambient_lum = sum(sky_samples) / max(1, len(sky_samples))
    lum_var = sum((v - ambient_lum) ** 2 for v in sky_samples) / max(1, len(sky_samples))
    # Lower sky gradient variance indicates stronger atmospheric haze / fog
    haze_est = max(0.0, min(1.0, 1.0 - (math.sqrt(lum_var) / 28.0)))

    # 2. Detect vehicle blobs on road band
    road_top_y = int(h * 0.68)
    road_bot_y = int(h * 0.94)
    sidewalk_y = int(h * 0.60)
    mid_y = (road_top_y + road_bot_y) // 2

    vehicle_boxes: List[Tuple[int, int, int, int]] = []
    if bg_px is not None:
        # Static-camera foreground subtraction (robust against wide lamp pools!)
        fg_cols: List[Tuple[int, int, int]] = []  # (count, min_y, max_y)
        for x in range(0, w, 2):
            cnt = 0
            ymin, ymax = h, 0
            for y in range(road_top_y - 6, road_bot_y + 2, 2):
                r1, g1, b1 = px[x, y]
                r2, g2, b2 = bg_px[x, y]
                diff = abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
                # Ignore translucent headlight beam wash (low saturation warm tint) while keeping solid bodies & taillights
                sat_diff = abs((max(r1, g1, b1) - min(r1, g1, b1)) - (max(r2, g2, b2) - min(r2, g2, b2)))
                if diff > 95 or (diff > 62 and sat_diff > 28):
                    cnt += 1
                    if y < ymin:
                        ymin = y
                    if y > ymax:
                        ymax = y
            fg_cols.append((cnt, ymin, ymax))

        in_blob = False
        b_start = 0
        b_ymin, b_ymax = h, 0
        for i, (cnt, ymin, ymax) in enumerate(fg_cols):
            if cnt >= 3 and not in_blob:
                in_blob = True
                b_start = i
                b_ymin, b_ymax = ymin, ymax
            elif cnt >= 3 and in_blob:
                b_ymin = min(b_ymin, ymin)
                b_ymax = max(b_ymax, ymax)
            elif cnt < 2 and in_blob:
                in_blob = False
                x0, x1 = b_start * 2, i * 2
                if (x1 - x0) >= 12:
                    vehicle_boxes.append((max(0, x0 - 3), max(road_top_y - 8, b_ymin - 3), min(w, x1 + 3), min(h - 2, b_ymax + 3)))
        if in_blob:
            x0, x1 = b_start * 2, len(fg_cols) * 2
            if (x1 - x0) >= 12:
                vehicle_boxes.append((max(0, x0 - 3), max(road_top_y - 8, b_ymin - 3), min(w, x1 + 3), min(h - 2, b_ymax + 3)))
    else:
        # Fallback single-frame taillight & painted-body detector (no background ref needed)
        veh_col_scores: List[float] = []
        for x in range(0, w, 2):
            hit = 0.0
            for y in range(road_top_y + 5, road_bot_y - 4, 2):
                if abs(y - mid_y) <= 2:
                    continue
                r, g, b = px[x, y]
                if r > 155 and (r - g) > 80 and (r - b) > 80:
                    hit += 4.5
                elif (b > r + 22 and b > 105) or (g > r + 18 and g > 105):
                    hit += 1.6
            veh_col_scores.append(hit)
        in_blob = False
        start_i = 0
        for i, sc in enumerate(veh_col_scores):
            if sc >= 2.2 and not in_blob:
                in_blob = True
                start_i = i
            elif sc < 1.0 and in_blob:
                in_blob = False
                x0, x1 = start_i * 2, i * 2
                if x1 - x0 >= 10:
                    vehicle_boxes.append((max(0, x0 - 4), road_top_y + 4, min(w, x1 + 4), road_bot_y - 6))
        if in_blob:
            x0, x1 = start_i * 2, len(veh_col_scores) * 2
            if x1 - x0 >= 10:
                vehicle_boxes.append((max(0, x0 - 4), road_top_y + 4, min(w, x1 + 4), road_bot_y - 6))

    # 3. Detect pedestrian silhouettes along sidewalk band
    pole_xs = {_pole_screen_xy(i, w, h)[0] for i in range(NUM_POLES)}
    pedestrian_boxes: List[Tuple[int, int, int, int]] = []
    if bg_px is not None:
        p_cols: List[Tuple[int, int, int]] = []
        for x in range(0, w, 2):
            if any(abs(x - pxs) <= 7 for pxs in pole_xs):
                p_cols.append((0, h, 0))
                continue
            cnt = 0
            ymin, ymax = h, 0
            for y in range(sidewalk_y - 6, road_top_y - 1, 2):
                r1, g1, b1 = px[x, y]
                r2, g2, b2 = bg_px[x, y]
                if (abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)) > 75:
                    cnt += 1
                    ymin = min(ymin, y)
                    ymax = max(ymax, y)
            p_cols.append((cnt, ymin, ymax))
        in_ped = False
        p_start = 0
        py0, py1 = h, 0
        for i, (cnt, ymin, ymax) in enumerate(p_cols):
            if cnt >= 3 and not in_ped:
                in_ped = True
                p_start = i
                py0, py1 = ymin, ymax
            elif cnt >= 3 and in_ped:
                py0 = min(py0, ymin)
                py1 = max(py1, ymax)
            elif cnt < 2 and in_ped:
                in_ped = False
                x0, x1 = p_start * 2, i * 2
                if 4 <= (x1 - x0) <= 24:
                    pedestrian_boxes.append((max(0, x0 - 3), max(sidewalk_y - 10, py0 - 3), min(w, x1 + 3), min(road_top_y, py1 + 2)))
    else:
        ped_col_hits: List[bool] = []
        for x in range(0, w, 2):
            if any(abs(x - pxs) <= 7 for pxs in pole_xs):
                ped_col_hits.append(False)
                continue
            lx, rx = max(2, x - 14), min(w - 3, x + 14)
            local_sw = 0.5 * (_pixel_lum(px[lx, sidewalk_y + 8]) + _pixel_lum(px[rx, sidewalk_y + 8]))
            diff_px = 0
            for y in range(sidewalk_y - 1, road_top_y - 3, 2):
                r, g, b = px[x, y]
                lum = _pixel_lum((r, g, b))
                sat = max(r, g, b) - min(r, g, b)
                if abs(lum - local_sw) > 36 or (sat > 55 and y >= sidewalk_y + 2):
                    diff_px += 1
            ped_col_hits.append(diff_px >= 4)
        in_ped = False
        p_start = 0
        for i, active in enumerate(ped_col_hits):
            if active and not in_ped:
                in_ped = True
                p_start = i
            elif not active and in_ped:
                in_ped = False
                x0, x1 = p_start * 2, i * 2
                if 4 <= (x1 - x0) <= 22:
                    pedestrian_boxes.append((max(0, x0 - 4), sidewalk_y - 6, min(w, x1 + 4), road_top_y - 1))

    # 4. Street light ROI ring-contrast detection for each pole
    poles: List[PoleCVResult] = []
    zone_half_px = (w - 72) / (2 * NUM_POLES)

    # Atmospheric fog veil alpha inversion (veil blends scene toward fog color with alpha ~0.306)
    fog_alpha = (78.0 / 255.0) if expected_weather == "fog" else 0.0
    inv_trans = 1.0 / max(0.35, 1.0 - fog_alpha)

    for idx in range(NUM_POLES):
        base_x, lamp_x, lamp_y = _pole_screen_xy(idx, w, h)
        # Inner bulb emitter ROI
        center_lum = _mean_luminance(px, lamp_x - 9, lamp_y + 3, lamp_x + 9, lamp_y + 9, w, h)
        # Surrounding sky reference patches (left & right of housing)
        left_lum = _mean_luminance(px, lamp_x - 32, lamp_y - 2, lamp_x - 18, lamp_y + 10, w, h)
        right_lum = _mean_luminance(px, lamp_x + 18, lamp_y - 2, lamp_x + 32, lamp_y + 10, w, h)
        ring_lum = 0.5 * (left_lum + right_lum)

        # Invert fog transmission loss for contrast & emitter intensity
        raw_contrast = (center_lum - ring_lum) * inv_trans
        # Adjust effective center luminance above dark sky background during fog
        if expected_weather == "fog" and ring_lum > 45.0:
            # Estimate fog-free emitter luminance relative to ambient sky
            de_fog_center = max(0.0, min(255.0, (center_lum - fog_alpha * ring_lum * 1.15) * inv_trans))
        else:
            de_fog_center = center_lum

        if raw_contrast < 28.0 and de_fog_center < 145.0:
            est_out = 0.0
        elif ring_lum > 155.0 and center_lum < 185.0:
            # Bright daytime sky + unlit dark housing
            est_out = 0.0
        else:
            # Matches emitter formula: lum_r=145+110*out, lum_g=130+122*out, lum_b=75+150*out
            # => pixel_lum(out) ≈ 128.2 + 121.6 * out  (0.0->OFF~38, 0.28->162, 0.35->171, 0.70->213, 1.0->250)
            abs_norm = (de_fog_center - 128.2) / 121.6
            # Blend slightly with contrast only when sky isn't overwhelmingly bright
            if ring_lum > 130.0:
                est_out = max(0.0, min(1.0, abs_norm))
            else:
                contrast_norm = (raw_contrast - (128.2 - ring_lum)) / 121.6
                est_out = max(0.0, min(1.0, 0.72 * abs_norm + 0.28 * contrast_norm))

        det_state = classify_visual_state(est_out)
        cmd = commanded_levels[idx]
        fault_status = detect_fault(cmd, est_out)

        # Confidence higher when far from state transition thresholds
        conf = min(0.99, 0.78 + 0.21 * min(1.0, abs(raw_contrast) / 150.0))

        # Assign detected vehicles & pedestrians to nearest pole zone
        det_vehs = sum(
            1 for (vx0, _, vx1, _) in vehicle_boxes
            if abs(((vx0 + vx1) * 0.5) - base_x) <= zone_half_px
        )
        det_ped = any(
            abs(((px0 + px1) * 0.5) - base_x) <= zone_half_px * 1.1
            for (px0, _, px1, _) in pedestrian_boxes
        )

        poles.append(
            PoleCVResult(
                pole_idx=idx,
                lamp_x=lamp_x,
                lamp_y=lamp_y,
                center_lum=round(center_lum, 1),
                ring_lum=round(ring_lum, 1),
                contrast_score=round(raw_contrast, 1),
                estimated_output=round(est_out, 3),
                detected_state=det_state,
                commanded_level=round(cmd, 2),
                fault_status=fault_status,
                detected_vehicles=det_vehs,
                detected_pedestrian=det_ped,
                confidence=round(conf, 3),
            )
        )

    return FrameDetectionReport(
        estimated_ambient_lum=round(ambient_lum, 1),
        estimated_haze=round(haze_est, 3),
        poles=poles,
        vehicle_boxes=vehicle_boxes,
        pedestrian_boxes=pedestrian_boxes,
        total_detected_vehicles=len(vehicle_boxes),
        total_detected_pedestrians=len(pedestrian_boxes),
    )


def annotate_frame(
    frame: Image.Image,
    scene: SceneState,
    report: FrameDetectionReport,
    controller_name: str = "AI Adaptive MLP",
    show_overlay: bool = True,
) -> Image.Image:
    """Draw crisp computer vision HUD overlays onto a rendered frame."""
    img = frame.copy().convert("RGBA")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    font_sm = load_font(10, bold=True)
    font_xs = load_font(9, mono=True)
    font_hdr = load_font(11, bold=True)

    # Top telemetry HUD bar
    draw.rectangle([0, 0, w, 30], fill=(10, 15, 28, 222))
    draw.line([(0, 30), (w, 30)], fill=(56, 189, 248, 120), width=1)
    hh = int(scene.hour) % 24
    mm = int((scene.hour - int(scene.hour)) * 60) % 60
    fault_count = sum(1 for p in report.poles if p.fault_status != "HEALTHY")
    hud_left = (
        f"TIME {hh:02d}:{mm:02d}  |  WEATHER: {scene.weather.upper()}  |  "
        f"LUX: {scene.ambient_lux:.1f}  |  MODE: {controller_name}"
    )
    draw.text((12, 8), hud_left, fill=(226, 236, 248), font=font_hdr)

    status_color = (248, 113, 113) if fault_count > 0 else (74, 222, 128)
    hud_right = (
        f"VEH:{report.total_detected_vehicles}  PED:{report.total_detected_pedestrians}  "
        f"FAULTS:{fault_count}"
    )
    draw.text((w - 175, 8), hud_right, fill=status_color, font=font_hdr)

    if show_overlay:
        # Vehicle bounding boxes
        for (vx0, vy0, vx1, vy1) in report.vehicle_boxes:
            draw.rectangle([vx0, vy0, vx1, vy1], outline=(56, 189, 248, 220), width=2)
            draw.rectangle([vx0, vy0 - 12, vx0 + 28, vy0], fill=(14, 116, 144, 210))
            draw.text((vx0 + 3, vy0 - 11), "VEH", fill=(240, 249, 255), font=font_xs)

        # Pedestrian bounding boxes
        for (px0, py0, px1, py1) in report.pedestrian_boxes:
            draw.rectangle([px0, py0, px1, py1], outline=(167, 139, 250, 220), width=2)
            draw.rectangle([px0, py0 - 12, px0 + 28, py0], fill=(109, 40, 217, 210))
            draw.text((px0 + 3, py0 - 11), "PED", fill=(245, 243, 255), font=font_xs)

        # Street light ROI boxes & badges
        for pole in report.poles:
            lx, ly = pole.lamp_x, pole.lamp_y
            is_fault = pole.fault_status != "HEALTHY"
            if is_fault:
                box_col = (248, 113, 113, 255)
            elif pole.detected_state == "OFF":
                box_col = (148, 163, 184, 210)
            elif pole.detected_state == "DIM":
                box_col = (56, 189, 248, 240)
            elif pole.detected_state == "MEDIUM":
                box_col = (251, 191, 36, 245)
            else:
                box_col = (249, 115, 22, 255)

            # ROI reticle around lamp head
            draw.rectangle([lx - 18, ly - 8, lx + 18, ly + 15], outline=box_col, width=2)

            # Compact status badge above pole
            badge_w = 66
            bx0 = lx - badge_w // 2
            by0 = ly - 44
            draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + 30], radius=4, fill=(10, 15, 28, 215), outline=box_col, width=1)
            label = pole.fault_status if is_fault else f"P{pole.pole_idx+1} {pole.detected_state}"
            pct = int(round(pole.commanded_level * 100))
            draw.text((bx0 + 6, by0 + 3), label[:9], fill=box_col, font=font_xs)
            # Mini power bar
            bar_x0, bar_y0, bar_w = bx0 + 6, by0 + 18, badge_w - 12
            draw.rectangle([bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + 5], fill=(40, 48, 64))
            fill_w = int(bar_w * max(0.0, min(1.0, pole.estimated_output)))
            draw.rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + 5], fill=box_col)
            # Commanded marker tick
            cmd_x = bar_x0 + int(bar_w * pole.commanded_level)
            draw.line([(cmd_x, bar_y0 - 2), (cmd_x, bar_y0 + 7)], fill=(255, 255, 255), width=1)
            _ = pct

    # Subtle legend footer
    draw.rectangle([0, h - 18, w, h], fill=(10, 15, 28, 200))
    draw.text(
        (12, h - 14),
        "CV ROI Detection: [White tick = Commanded] [Filled bar = Visually detected output]  |  Fault = Commanded vs CV mismatch",
        fill=(180, 196, 216),
        font=font_xs,
    )
    return img.convert("RGB")
