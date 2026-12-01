#!/usr/bin/env python3
"""Generate a drone-only portrait preview or MP4 animation."""

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


QUALITY_PRESETS = {
    "preview": {"width": 960, "height": 540, "fps": 18, "drone_count": 900},
    "standard": {"width": 1280, "height": 720, "fps": 24, "drone_count": 4500},
    "high": {"width": 1920, "height": 1080, "fps": 30, "drone_count": 8000},
}


@dataclass(frozen=True)
class Config:
    input_image: Path
    output_file: Path
    width: int
    height: int
    fps: int
    drone_count: int
    duration: float
    formation_seconds: float
    hold_seconds: float
    camera_sweep: float
    seed: int
    debug_dir: Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Turn a portrait photograph into a 3D-style drone formation preview."
    )
    parser.add_argument("input_image", nargs="?", help="Reference photograph")
    parser.add_argument("-o", "--output", default="output/drone_portrait.mp4")
    parser.add_argument("--mode", choices=QUALITY_PRESETS, default="standard")
    parser.add_argument("--preview", action="store_true", help="Generate a still-frame preview")
    parser.add_argument("--render", action="store_true", help="Render the MP4 animation")
    parser.add_argument("--drones", type=int, help="Override the drone count")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--hold", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def resolve_input(requested):
    if requested:
        path = Path(requested)
        if path.is_file():
            return path
        raise FileNotFoundError(f"Reference image not found: {path}")

    candidates = list(Path("assets/reference").glob("*")) if Path("assets/reference").exists() else []
    candidates += [p for p in Path(".").iterdir() if p.is_file()]
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    for path in candidates:
        if path.suffix.lower() in image_extensions:
            return path
    raise FileNotFoundError(
        "No reference image found. Pass a path, or place an image in assets/reference/"
    )


def build_config(args):
    preset = QUALITY_PRESETS[args.mode]
    drone_count = args.drones if args.drones is not None else preset["drone_count"]
    if drone_count < 100:
        raise ValueError("Drone count must be at least 100.")
    if args.duration < args.hold + 4.0:
        raise ValueError("Duration must allow at least 4 seconds for arrival plus hold time.")

    return Config(
        input_image=resolve_input(args.input_image),
        output_file=Path(args.output),
        width=preset["width"],
        height=preset["height"],
        fps=preset["fps"],
        drone_count=drone_count,
        duration=args.duration,
        formation_seconds=args.duration - args.hold - 1.0,
        hold_seconds=args.hold,
        camera_sweep=0.06,
        seed=args.seed,
        debug_dir=Path("debug"),
    )


def segment_subject(image):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    rect = (
        int(width * 0.08),
        int(height * 0.02),
        int(width * 0.84),
        int(height * 0.96),
    )

    try:
        init_with_rect = getattr(cv2, "GC_INIT_WITH_RECT", 0)
        cv2.grabCut(
            image, mask, rect, bg_model, fg_model, 8, init_with_rect
        )
        foreground = np.where(
            (mask == 1) | (mask == 3), 255, 0
        ).astype(np.uint8)
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        if cv2.countNonZero(foreground) < 500:
            raise ValueError("Foreground mask was too small.")
    except (cv2.error, ValueError):
        foreground = np.zeros((height, width), np.uint8)
        cv2.ellipse(
            foreground,
            (width // 2, height // 2),
            (int(width * 0.34), int(height * 0.46)),
            0,
            0,
            360,
            255,
            -1,
        )

    return foreground


def generate_targets(image, foreground, config):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth_gray = cv2.GaussianBlur(gray, (3, 3), 0.7)

    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("No subject silhouette detected.")

    largest = max(contours, key=cv2.contourArea)
    x0, y0, box_width, box_height = cv2.boundingRect(largest)
    subject_mask = np.zeros_like(foreground)
    cv2.drawContours(subject_mask, [largest], -1, 255, -1)

    detail_edges = cv2.Canny(smooth_gray, 25, 85)
    detail_edges = cv2.dilate(detail_edges, np.ones((3, 3), np.uint8))
    edge_mask = (detail_edges > 0) & (subject_mask > 0)
    edge_y, edge_x = np.where(edge_mask)
    fill_y, fill_x = np.where(subject_mask > 0)

    if len(fill_x) < 100:
        raise ValueError("Detected subject is too small.")

    edge_count = min(int(config.drone_count * 0.42), len(edge_x))
    fill_count = config.drone_count - edge_count
    rng = np.random.default_rng(config.seed)

    edge_indices = rng.choice(len(edge_x), edge_count, replace=False)
    fill_gray = smooth_gray[fill_y, fill_x].astype(np.float32)
    weights = 0.12 + 0.88 * np.power(fill_gray / 255.0, 1.7)
    weights /= weights.sum()
    fill_indices = rng.choice(
        len(fill_x),
        fill_count,
        replace=len(fill_x) < fill_count,
        p=weights,
    )

    xs = np.concatenate((edge_x[edge_indices], fill_x[fill_indices])).astype(np.float32)
    ys = np.concatenate((edge_y[edge_indices], fill_y[fill_indices])).astype(np.float32)
    brightness = smooth_gray[ys.astype(int), xs.astype(int)].astype(np.float32)

    scale = 4.8 / max(box_width, box_height)
    target_x = (xs - (x0 + box_width / 2)) * scale
    target_y = -(ys - (y0 + box_height / 2)) * scale
    target_z = rng.normal(0, 0.012, len(xs))
    targets = np.column_stack((target_x, target_y, target_z))

    colors = np.empty((len(brightness), 3), dtype=np.uint8)
    colors[brightness > 210] = (255, 255, 255)
    colors[(brightness > 165) & (brightness <= 210)] = (220, 245, 255)
    colors[(brightness > 115) & (brightness <= 165)] = (120, 210, 255)
    colors[(brightness > 65) & (brightness <= 115)] = (255, 190, 150)
    colors[brightness <= 65] = (190, 120, 90)

    edge_debug = np.zeros_like(subject_mask)
    edge_debug[edge_mask] = 255

    target_debug = np.zeros((*foreground.shape, 3), dtype=np.uint8)
    target_debug[:] = (8, 12, 16)
    for px, py in zip(xs, ys):
        cv2.circle(
            target_debug,
            (int(px), int(py)),
            1,
            (180, 210, 240),
            -1,
            cv2.LINE_AA,
        )

    return targets, colors, edge_debug, target_debug


def normalize(vector):
    return vector / (np.linalg.norm(vector) + 1e-9)


def project(points, camera_angle, config):
    camera_position = np.array(
        [math.sin(camera_angle) * 8.5, 0.15, math.cos(camera_angle) * 8.5]
    )
    forward = normalize(-camera_position)
    right = normalize(np.cross(forward, np.array([0, 1, 0])))
    up = normalize(np.cross(right, forward))
    relative = points - camera_position
    camera_x = relative @ right
    camera_y = relative @ up
    depth = np.maximum(relative @ forward, 0.5)
    focal = 850
    px = config.width / 2 + focal * camera_x / depth
    py = config.height / 2 - focal * camera_y / depth
    return np.column_stack((px, py)), depth


def make_background(config):
    yy, xx = np.mgrid[0 : config.height, 0 : config.width]
    distance = np.sqrt(
        ((xx - config.width / 2) / config.width) ** 2
        + ((yy - config.height / 2) / config.height) ** 2
    )
    background = np.zeros((config.height, config.width, 3), np.uint8)
    background[:, :, 0] = np.clip(17 - distance * 20, 4, 255)
    background[:, :, 1] = np.clip(10 - distance * 10, 3, 255)
    background[:, :, 2] = np.clip(7 - distance * 8, 2, 255)
    return background


def draw_drone(frame, glow, center, depth, color, phase):
    x, y = center
    if x < -30 or x > frame.shape[1] + 30 or y < -30 or y > frame.shape[0] + 30:
        return

    size = float(np.clip(6.0 / max(depth, 1), 0.55, 0.85))
    arm = 4.0 * size
    rotor = 1.8 * size
    center_point = (int(x), int(y))
    c = tuple(int(value) for value in color)

    for ox, oy in ((-arm, -arm), (arm, -arm), (-arm, arm), (arm, arm)):
        rx, ry = int(x + ox), int(y + oy)
        cv2.line(frame, center_point, (rx, ry), (155, 185, 205), 1, cv2.LINE_AA)
        cv2.circle(glow, (rx, ry), max(2, int(rotor + 2)), c, -1, cv2.LINE_AA)
        cv2.circle(
            frame, (rx, ry), max(2, int(rotor)), (220, 235, 255), 1, cv2.LINE_AA
        )
        prop_angle = phase + (ox + oy) * 0.03
        dx = int(math.cos(prop_angle) * rotor)
        dy = int(math.sin(prop_angle) * rotor)
        cv2.line(
            frame,
            (rx - dx, ry - dy),
            (rx + dx, ry + dy),
            c,
            1,
            cv2.LINE_AA,
        )

    cv2.circle(glow, center_point, max(3, int(4 * size)), c, -1, cv2.LINE_AA)
    cv2.circle(
        frame, center_point, max(2, int(2.3 * size)), (255, 255, 255), -1, cv2.LINE_AA
    )


def render_frame(time, targets, colors, starts, arrival_offsets, config, background):
    progress = np.clip(time / config.formation_seconds, 0.0, 1.0)
    local = np.clip((progress - arrival_offsets * 0.12) / 0.88, 0.0, 1.0)
    eased = local * local * (3 - 2 * local)
    positions = starts * (1 - eased[:, None]) + targets * eased[:, None]

    movement = (1 - eased) * 0.16
    indices = np.arange(len(targets))
    positions[:, 0] += np.sin(time * 3 + indices) * movement
    positions[:, 1] += np.cos(time * 2 + indices * 0.3) * movement

    hover = eased >= 1
    positions[hover, 0] += np.sin(time * 1.7 + indices[hover]) * 0.008
    positions[hover, 1] += np.cos(time * 1.5 + indices[hover]) * 0.008

    ending_start = config.duration - 1.0
    alpha = 1.0
    if time >= ending_start:
        alpha = np.clip((config.duration - time), 0.0, 1.0)

    camera_fraction = np.clip(time / config.duration, 0.0, 1.0)
    camera_angle = -config.camera_sweep / 2 + config.camera_sweep * camera_fraction
    projected, depths = project(positions, camera_angle, config)
    order = np.argsort(depths)[::-1]

    canvas = background.copy()
    glow_layer = np.zeros_like(canvas)
    for index in order:
        x, y = projected[index]
        draw_drone(
            canvas,
            glow_layer,
            (int(x), int(y)),
            depths[index],
            colors[index],
            time * 24 + index,
        )

    glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), 3)
    canvas = cv2.addWeighted(canvas, 1.0, glow_layer, 0.85, 0)
    if alpha < 1.0:
        canvas = cv2.convertScaleAbs(canvas, alpha=alpha, beta=0)
    return canvas


def save_preview(config, canvas):
    config.debug_dir.mkdir(parents=True, exist_ok=True)
    config.output_file.parent.mkdir(parents=True, exist_ok=True)
    preview_path = config.debug_dir / "debug_final_frame.png"
    cv2.imwrite(str(preview_path), canvas)
    print("Preview:", preview_path.resolve())


def main():
    args = parse_args()
    config = build_config(args)
    random.seed(config.seed)
    np.random.seed(config.seed)

    image = cv2.imread(str(config.input_image))
    if image is None:
        raise ValueError(f"Could not read source image: {config.input_image}")

    config.debug_dir.mkdir(parents=True, exist_ok=True)
    foreground = segment_subject(image)
    cv2.imwrite(str(config.debug_dir / "debug_subject_mask.png"), foreground)
    targets, colors, edge_debug, target_debug = generate_targets(
        image, foreground, config
    )
    cv2.imwrite(str(config.debug_dir / "debug_edges.png"), edge_debug)
    cv2.imwrite(str(config.debug_dir / "debug_drone_targets.png"), target_debug)

    rng = np.random.default_rng(config.seed)
    angles = rng.uniform(0, 2 * np.pi, len(targets))
    radii = rng.uniform(5.5, 9.0, len(targets))
    starts = np.column_stack(
        (
            np.cos(angles) * radii,
            rng.uniform(-4.5, 4.5, len(targets)),
            np.sin(angles) * radii,
        )
    )
    arrival_offsets = rng.uniform(0, 0.7, len(targets))
    background = make_background(config)

    print("Analysing portrait:", config.input_image)
    print("Mode:", args.mode)
    print("Resolution:", config.width, "x", config.height)
    print("Drones:", len(targets))
    print("Hold:", config.hold_seconds, "seconds")

    preview = render_frame(
        config.formation_seconds,
        targets,
        colors,
        starts,
        arrival_offsets,
        config,
        background,
    )
    save_preview(config, preview)

    if not args.render:
        print("Still preview complete. Use --render to create the MP4.")
        return

    config.output_file.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(config.output_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        config.fps,
        (config.width, config.height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video file: {config.output_file}")

    total_frames = int(config.fps * config.duration)
    for frame_number in range(total_frames):
        time = frame_number / config.fps
        frame = render_frame(
            time, targets, colors, starts, arrival_offsets, config, background
        )
        writer.write(frame)
        if frame_number % config.fps == 0:
            print(f"Rendering: {frame_number / total_frames * 100:.0f}%")

    writer.release()
    print("Output:", config.output_file.resolve())


if __name__ == "__main__":
    main()
