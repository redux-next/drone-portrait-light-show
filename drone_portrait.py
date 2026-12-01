
import cv2
import numpy as np
import math
import random
from pathlib import Path

# =====================================================
# 3D DRONE PORTRAIT — HIGH DETAIL EDITION
# =====================================================

INPUT = "diwali_fitcheck1.jpg"
OUTPUT = "drone_portrait_3d.mp4"

WIDTH, HEIGHT = 1280, 720
FPS = 24
DURATION = 12

DRONE_COUNT = 4500
FORMATION_TIME = 7.5
CAMERA_SWEEP = 0.06

random.seed(17)
np.random.seed(17)


# =====================================================
# 1. LOAD SOURCE IMAGE
# =====================================================

if not Path(INPUT).exists():
    raise FileNotFoundError(
        f"Image not found: {INPUT}"
    )

image = cv2.imread(INPUT)

if image is None:
    raise ValueError("Could not read source image.")

original_h, original_w = image.shape[:2]

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Analysing portrait...")


# =====================================================
# 2. SUBJECT SEGMENTATION
# =====================================================

mask = np.zeros((original_h, original_w), np.uint8)

bg_model = np.zeros((1, 65), np.float64)
fg_model = np.zeros((1, 65), np.float64)

rect = (
    int(original_w * 0.10),
    int(original_h * 0.025),
    int(original_w * 0.80),
    int(original_h * 0.95)
)

try:
    cv2.grabCut(
        image,
        mask,
        rect,
        bg_model,
        fg_model,
        8,
        cv2.GC_INIT_WITH_RECT
    )

    foreground = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FFGD),
        255,
        0
    ).astype(np.uint8)

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )

    if cv2.countNonZero(foreground) < 500:
        raise ValueError("Invalid foreground mask.")

except Exception:
    print("Using central silhouette fallback.")

    foreground = np.zeros(
        (original_h, original_w), np.uint8
    )

    cv2.ellipse(
        foreground,
        (original_w // 2, original_h // 2),
        (int(original_w * 0.36),
         int(original_h * 0.47)),
        0, 0, 360, 255, -1
    )

cv2.imwrite("debug_subject_mask.png", foreground)


# =====================================================
# 3. CREATE HIGH-DETAIL DRONE TARGETS
# =====================================================

contours, _ = cv2.findContours(
    foreground,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise ValueError(
        "No subject detected. Check debug_subject_mask.png"
    )

largest = max(contours, key=cv2.contourArea)

x0, y0, bw, bh = cv2.boundingRect(largest)

subject_mask = np.zeros_like(foreground)

cv2.drawContours(
    subject_mask,
    [largest],
    -1,
    255,
    -1
)

# Preserve fine facial and clothing details.
smooth_gray = cv2.GaussianBlur(
    gray, (3, 3), 0.7
)

detail_edges = cv2.Canny(
    smooth_gray, 25, 85
)

detail_edges = cv2.dilate(
    detail_edges,
    np.ones((3, 3), np.uint8)
)

edge_y, edge_x = np.where(
    (detail_edges > 0) & (subject_mask > 0)
)

fill_y, fill_x = np.where(
    subject_mask > 0
)

if len(fill_x) < 100:
    raise ValueError("Detected subject is too small.")

edge_count = min(
    int(DRONE_COUNT * 0.40),
    len(edge_x)
)

fill_count = DRONE_COUNT - edge_count

edge_indices = np.random.choice(
    len(edge_x),
    edge_count,
    replace=False
)

# Weight the remaining drones using image brightness.
fill_gray = smooth_gray[
    fill_y, fill_x
].astype(np.float32)

weights = (
    0.12 +
    0.88 * np.power(fill_gray / 255.0, 1.7)
)

weights /= weights.sum()

fill_indices = np.random.choice(
    len(fill_x),
    fill_count,
    replace=len(fill_x) < fill_count,
    p=weights
)

xs = np.concatenate([
    edge_x[edge_indices],
    fill_x[fill_indices]
]).astype(np.float32)

ys = np.concatenate([
    edge_y[edge_indices],
    fill_y[fill_indices]
]).astype(np.float32)

brightness = smooth_gray[
    ys.astype(int),
    xs.astype(int)
].astype(np.float32)

# Fit the complete subject into a portrait-shaped formation.
scale = 4.8 / max(bw, bh)

target_x = (
    xs - (x0 + bw / 2)
) * scale

target_y = -(
    ys - (y0 + bh / 2)
) * scale

# Very shallow depth keeps the face recognizable.
target_z = np.random.normal(
    0, 0.012, len(xs)
)

targets = np.column_stack([
    target_x,
    target_y,
    target_z
])

# Tonal light mapping.
colors = []

for value in brightness:

    if value > 210:
        colors.append((255, 255, 255))

    elif value > 165:
        colors.append((255, 245, 220))

    elif value > 115:
        colors.append((255, 210, 120))

    elif value > 65:
        colors.append((150, 190, 255))

    else:
        colors.append((90, 120, 190))

colors = np.array(colors, dtype=np.uint8)

ACTUAL_DRONES = len(targets)

print("Portrait targets:", ACTUAL_DRONES)
print("Subject dimensions:", bw, "x", bh)


# =====================================================
# 4. DRONE STARTING POSITIONS
# =====================================================

angles = np.random.uniform(
    0, 2 * np.pi, ACTUAL_DRONES
)

radii = np.random.uniform(
    5.5, 9.0, ACTUAL_DRONES
)

starts = np.column_stack([
    np.cos(angles) * radii,
    np.random.uniform(-4.5, 4.5, ACTUAL_DRONES),
    np.sin(angles) * radii
])

arrival_offsets = np.random.uniform(
    0, 0.7, ACTUAL_DRONES
)


# =====================================================
# 5. 3D CAMERA
# =====================================================

def normalize(vector):
    return vector / (
        np.linalg.norm(vector) + 1e-9
    )


def project(points, camera_angle):

    camera_position = np.array([
        math.sin(camera_angle) * 8.5,
        0.15,
        math.cos(camera_angle) * 8.5
    ])

    forward = normalize(-camera_position)

    right = normalize(
        np.cross(
            forward,
            np.array([0, 1, 0])
        )
    )

    up = normalize(
        np.cross(right, forward)
    )

    relative = points - camera_position

    camera_x = relative @ right
    camera_y = relative @ up

    depth = relative @ forward

    depth = np.maximum(depth, 0.5)

    focal = 850

    px = (
        WIDTH / 2 +
        focal * camera_x / depth
    )

    py = (
        HEIGHT / 2 -
        focal * camera_y / depth
    )

    return np.column_stack((px, py)), depth


# =====================================================
# 6. CINEMATIC BACKGROUND
# =====================================================

yy, xx = np.mgrid[
    0:HEIGHT,
    0:WIDTH
]

distance = np.sqrt(
    ((xx - WIDTH / 2) / WIDTH) ** 2 +
    ((yy - HEIGHT / 2) / HEIGHT) ** 2
)

background = np.zeros(
    (HEIGHT, WIDTH, 3), np.uint8
)

background[:, :, 0] = np.clip(
    17 - distance * 20, 4, 255
)

background[:, :, 1] = np.clip(
    10 - distance * 10, 3, 255
)

background[:, :, 2] = np.clip(
    7 - distance * 8, 2, 255
)

stars = [
    (
        random.randint(0, WIDTH - 1),
        random.randint(0, HEIGHT - 1),
        random.choice([1, 1, 1, 2])
    )
    for _ in range(170)
]


# =====================================================
# 7. DRAW INDIVIDUAL QUADCOPTERS
# =====================================================

def draw_drone(
    frame,
    glow,
    center,
    depth,
    color,
    phase
):

    x, y = center

    if (
        x < -30 or x > WIDTH + 30 or
        y < -30 or y > HEIGHT + 30
    ):
        return

    size = np.clip(
        6.0 / max(depth, 1),
        0.55,
        0.85
    )

    arm = 4.0 * size
    rotor = 1.8 * size

    c = tuple(
        int(v) for v in color
    )

    center_point = (
        int(x),
        int(y)
    )

    offsets = [
        (-arm, -arm),
        (arm, -arm),
        (-arm, arm),
        (arm, arm)
    ]

    for ox, oy in offsets:

        rx = int(x + ox)
        ry = int(y + oy)

        # Drone arms.
        cv2.line(
            frame,
            center_point,
            (rx, ry),
            (155, 185, 205),
            1,
            cv2.LINE_AA
        )

        # Rotor light.
        cv2.circle(
            glow,
            (rx, ry),
            max(2, int(rotor + 2)),
            c,
            -1,
            cv2.LINE_AA
        )

        # Rotor ring.
        cv2.circle(
            frame,
            (rx, ry),
            max(2, int(rotor)),
            (220, 235, 255),
            1,
            cv2.LINE_AA
        )

        prop_angle = (
            phase + (ox + oy) * 0.03
        )

        dx = int(
            math.cos(prop_angle) * rotor
        )

        dy = int(
            math.sin(prop_angle) * rotor
        )

        cv2.line(
            frame,
            (rx - dx, ry - dy),
            (rx + dx, ry + dy),
            c,
            1,
            cv2.LINE_AA
        )

    # Central drone body.
    cv2.circle(
        glow,
        center_point,
        max(3, int(4 * size)),
        c,
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        center_point,
        max(2, int(2.3 * size)),
        (255, 255, 255),
        -1,
        cv2.LINE_AA
    )


# =====================================================
# 8. RENDER VIDEO
# =====================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

writer = cv2.VideoWriter(
    OUTPUT,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

if not writer.isOpened():
    raise RuntimeError(
        "Could not create video file."
    )

total_frames = FPS * DURATION

print("\nStarting drone rendering...")
print("Resolution:", WIDTH, "x", HEIGHT)
print("Drones:", ACTUAL_DRONES)
print("Duration:", DURATION, "seconds")


for frame_number in range(total_frames):

    time = frame_number / FPS

    progress = min(
        time / FORMATION_TIME,
        1.0
    )

    canvas = background.copy()

    # Background stars.
    for sx, sy, radius in stars:

        cv2.circle(
            canvas,
            (sx, sy),
            radius,
            (45, 55, 65),
            -1
        )

    positions = np.empty_like(targets)

    # Animate the arrival of every drone.
    for i in range(ACTUAL_DRONES):

        local = np.clip(
            (
                progress -
                arrival_offsets[i] * 0.12
            ) / 0.88,
            0,
            1
        )

        eased = local * local * (
            3 - 2 * local
        )

        positions[i] = (
            starts[i] * (1 - eased) +
            targets[i] * eased
        )

        movement = (1 - eased) * 0.16

        positions[i, 0] += (
            math.sin(time * 3 + i) * movement
        )

        positions[i, 1] += (
            math.cos(time * 2 + i * 0.3)
            * movement
        )

        # Tiny hover after formation.
        if eased >= 1:

            positions[i, 0] += (
                math.sin(time * 1.7 + i)
                * 0.008
            )

            positions[i, 1] += (
                math.cos(time * 1.5 + i)
                * 0.008
            )

    camera_angle = (
        -CAMERA_SWEEP / 2 +
        CAMERA_SWEEP * min(
            time / DURATION,
            1
        )
    )

    projected, depths = project(
        positions,
        camera_angle
    )

    # Render far drones first.
    order = np.argsort(depths)[::-1]

    glow_layer = np.zeros_like(canvas)

    for i in order:

        x, y = projected[i]

        draw_drone(
            canvas,
            glow_layer,
            (int(x), int(y)),
            depths[i],
            colors[i],
            time * 24 + i
        )

    # Drone light glow.
    glow_layer = cv2.GaussianBlur(
        glow_layer,
        (0, 0),
        3
    )

    canvas = cv2.addWeighted(
        canvas,
        1.0,
        glow_layer,
        0.85,
        0
    )

    if progress >= 1:

        cv2.putText(
            canvas,
            "DRONE LIGHT FORMATION",
            (WIDTH // 2 - 145, HEIGHT - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (150, 190, 215),
            1,
            cv2.LINE_AA
        )

    writer.write(canvas)

    if frame_number % FPS == 0:

        percent = (
            frame_number / total_frames
        ) * 100

        print(
            f"Rendering: {percent:.0f}%"
        )


# =====================================================
# 9. FINISH
# =====================================================

writer.release()

print("\n================================")
print("DRONE PORTRAIT COMPLETE")
print("================================")
print("Output:", Path(OUTPUT).resolve())
print("Mask:", Path("debug_subject_mask.png").resolve())
