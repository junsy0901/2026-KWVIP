"""머리 카메라 영상에서 버튼 면의 7세그먼트 숫자를 읽고 해당 층만 고른다."""

import mujoco
import numpy as np

IMAGE_HEIGHT = 960
IMAGE_WIDTH = 1280
FLOORS = (1, 2, 3, 4, 5)

# 버튼 로컬 +Z가 화면 위, +X가 화면 오른쪽일 때의 7세그먼트.
_DIGIT_SEGMENTS = {
    1: frozenset("bc"),
    2: frozenset("abdeg"),
    3: frozenset("abcdg"),
    4: frozenset("bcfg"),
    5: frozenset("acdfg"),
}
# 버튼 반지름을 1로 둔 좌표. +x는 버튼 로컬 +X, +z는 위.
_SEGMENT_BOXES = {
    "a": (-0.38, 0.38, 0.48, 0.72),
    "d": (-0.38, 0.38, -0.72, -0.48),
    "g": (-0.38, 0.38, -0.12, 0.12),
    "f": (-0.48, -0.16, 0.02, 0.58),
    "b": (0.16, 0.48, 0.02, 0.58),
    "e": (-0.48, -0.16, -0.58, -0.02),
    "c": (0.16, 0.48, -0.58, -0.02),
}
_BUTTON_RADIUS_M = 0.034


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    points = list(zip(*np.nonzero(mask)))
    if not points:
        return []
    remaining = set(points)
    found: list[list[tuple[int, int]]] = []
    neighbors = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while remaining:
        start = remaining.pop()
        stack = [start]
        component = [start]
        while stack:
            y, x = stack.pop()
            for dy, dx in neighbors:
                nxt = (y + dy, x + dx)
                if nxt in remaining:
                    remaining.remove(nxt)
                    stack.append(nxt)
                    component.append(nxt)
        found.append(component)
    found.sort(key=len, reverse=True)
    return found


def _close(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """숫자 획 구멍을 메워 버튼 원 하나가 한 덩어리가 되게 한다."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    out = np.zeros_like(mask)
    height, width = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius:
                continue
            yy = np.clip(ys + dy, 0, height - 1)
            xx = np.clip(xs + dx, 0, width - 1)
            out[yy, xx] = True
    return out


def _luma(image: np.ndarray) -> np.ndarray:
    return image.astype(np.int16).sum(axis=2) // 3


def _button_mask(image: np.ndarray) -> np.ndarray:
    """어두운 패널보다 밝은 버튼 면. 팔·바닥은 나중에 원 모양으로 걸러낸다."""
    luma = _luma(image)
    red = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    blue = image[:, :, 2].astype(np.int16)
    return (luma > 88) & (luma < 175) & (np.abs(red - green) < 35) & (np.abs(blue - green) < 35)


def _project(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    point: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray | None:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = height / (2.0 * np.tan(fovy / 2.0))
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    rel = np.asarray(point, dtype=float) - np.array(data.cam_xpos[cam_id])
    cam = np.array(data.cam_xmat[cam_id]).reshape(3, 3).T @ rel
    if cam[2] >= -1e-6:
        return None
    u = fx * (cam[0] / -cam[2]) + cx
    v = cy - fy * (cam[1] / -cam[2])
    return np.array([u, v], dtype=float)


def read_digit_at(
    image: np.ndarray,
    center_px: np.ndarray,
    axis_x_px: np.ndarray,
    axis_z_px: np.ndarray,
) -> int | None:
    """버튼 면의 검은 획을 7세그먼트로 읽는다. 축은 버튼의 오른쪽·위 방향이다."""
    if float(np.linalg.norm(axis_x_px)) < 4 or float(np.linalg.norm(axis_z_px)) < 4:
        return None
    luma = _luma(image)
    height, width = luma.shape
    radius = max(float(np.linalg.norm(axis_x_px)), float(np.linalg.norm(axis_z_px)))
    pad = int(np.ceil(radius * 1.25))
    u0 = int(np.clip(np.floor(center_px[0]) - pad, 0, width - 1))
    u1 = int(np.clip(np.ceil(center_px[0]) + pad, 0, width - 1))
    v0 = int(np.clip(np.floor(center_px[1]) - pad, 0, height - 1))
    v1 = int(np.clip(np.ceil(center_px[1]) + pad, 0, height - 1))
    if u1 <= u0 or v1 <= v0:
        return None
    yy, xx = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
    delta = np.stack([xx - center_px[0], yy - center_px[1]], axis=-1).astype(float)
    coord_x = (delta @ axis_x_px) / float(np.dot(axis_x_px, axis_x_px))
    coord_z = (delta @ axis_z_px) / float(np.dot(axis_z_px, axis_z_px))
    inside = coord_x**2 + coord_z**2 <= 0.92**2
    if int(inside.sum()) < 30:
        return None
    face = luma[v0 : v1 + 1, u0 : u1 + 1]
    face_level = float(np.median(face[inside]))
    ink = inside & (face < face_level * 0.62)
    if int(ink.sum()) < 6:
        return None
    lit: set[str] = set()
    for name, (x_min, x_max, z_min, z_max) in _SEGMENT_BOXES.items():
        region = (
            inside
            & (coord_x >= x_min)
            & (coord_x <= x_max)
            & (coord_z >= z_min)
            & (coord_z <= z_max)
        )
        count = int(region.sum())
        if count == 0:
            continue
        if float(ink[region].sum()) / count >= 0.28:
            lit.add(name)
    best_digit = None
    best_distance = 99
    second = 99
    for digit, segments in _DIGIT_SEGMENTS.items():
        distance = len(lit.symmetric_difference(segments))
        if distance < best_distance:
            second = best_distance
            best_distance = distance
            best_digit = digit
        elif distance < second:
            second = distance
    if best_digit is None or best_distance > 1 or second <= best_distance:
        return None
    return best_digit


def _circular_blobs(mask: np.ndarray) -> list[tuple[float, float]]:
    """팔이나 바닥이 아닌, 버튼 크기의 둥근 밝은 영역 중심."""
    centers: list[tuple[float, float]] = []
    height, width = mask.shape
    for component in _components(mask):
        if len(component) < 200:
            break
        ys = np.array([point[0] for point in component], dtype=float)
        xs = np.array([point[1] for point in component], dtype=float)
        y0, y1 = float(ys.min()), float(ys.max())
        x0, x1 = float(xs.min()), float(xs.max())
        box_h = y1 - y0 + 1
        box_w = x1 - x0 + 1
        if box_h < 14 or box_w < 14 or box_h > 120 or box_w > 120:
            continue
        if max(box_h, box_w) / min(box_h, box_w) > 1.65:
            continue
        if len(component) / (box_h * box_w) < 0.45:
            continue
        if y0 <= 1 or x0 <= 1 or y1 >= height - 2 or x1 >= width - 2:
            continue
        centers.append((float(xs.mean()), float(ys.mean())))
    return centers


def locate_floor_buttons(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    image: np.ndarray,
    camera: str = "head_rgb",
) -> dict[int, tuple[float, float]]:
    """보이는 버튼마다 면의 숫자를 읽고, 층 → 픽셀 중심을 돌려준다."""
    found: dict[int, tuple[float, float]] = {}
    height, width = image.shape[:2]
    for u, v in _circular_blobs(_close(_button_mask(image), radius=2)):
        origin, direction = ray_from_pixel(model, data, camera, u, v, width, height)
        geomid = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(
            model, data, origin, direction, np.ones(6, dtype=np.uint8), 1, -1, geomid
        )
        if distance < 0 or geomid[0] < 0:
            continue
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geomid[0])) or ""
        if not geom_name.startswith("button_"):
            continue
        hit = origin + direction * float(distance)
        center = _project(model, data, camera, hit, width, height)
        axis_x = _project(model, data, camera, hit + np.array([_BUTTON_RADIUS_M, 0.0, 0.0]), width, height)
        axis_z = _project(model, data, camera, hit + np.array([0.0, 0.0, _BUTTON_RADIUS_M]), width, height)
        if center is None or axis_x is None or axis_z is None:
            continue
        digit = read_digit_at(image, center, axis_x - center, axis_z - center)
        if digit is None or digit in found:
            continue
        found[digit] = (float(center[0]), float(center[1]))
    return found


def ray_from_pixel(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    u: float,
    v: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = height / (2.0 * np.tan(fovy / 2.0))
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    direction_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=float)
    direction_cam /= np.linalg.norm(direction_cam)
    rotation = np.array(data.cam_xmat[cam_id]).reshape(3, 3)
    direction = rotation @ direction_cam
    origin = np.array(data.cam_xpos[cam_id], dtype=float)
    return origin, direction


def perceive_button(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    floor: int,
    camera: str = "head_rgb",
) -> tuple[np.ndarray | None, str]:
    if floor not in FLOORS:
        return None, f"perception: 장면 버튼은 1–5층이고 요청은 {floor}층"
    renderer.update_scene(data, camera=camera)
    image = renderer.render()
    located = locate_floor_buttons(model, data, image, camera)
    if floor not in located:
        seen = ", ".join(str(item) for item in sorted(located)) or "없음"
        return None, f"perception: {floor}층 숫자를 읽지 못함 (읽힌 층: {seen})"
    u, v = located[floor]
    origin, direction = ray_from_pixel(
        model,
        data,
        camera,
        u,
        v,
        image.shape[1],
        image.shape[0],
    )
    geomid = np.array([-1], dtype=np.int32)
    geomgroup = np.ones(6, dtype=np.uint8)
    distance = mujoco.mj_ray(
        model,
        data,
        origin,
        direction,
        geomgroup,
        1,
        -1,
        geomid,
    )
    if distance < 0 or geomid[0] < 0:
        return None, f"perception: {floor}층 숫자 방향으로 충돌 지점이 없음"
    hit = origin + direction * float(distance)
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geomid[0])) or ""
    prefix = f"button_{floor}_"
    if geom_name != "panel" and not geom_name.startswith(prefix):
        return None, f"perception: {floor}층 숫자가 {geom_name} 위에 겹쳐 보임"
    return hit, f"perception: {floor}층 숫자 → {geom_name} 표면 {hit.round(3).tolist()}"
