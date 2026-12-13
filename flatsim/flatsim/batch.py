"""Many planar worlds stepped together on one Warp device: robots, occupancy grid maps, discs, pedestrians and 2D lidar."""

# pyright: reportInvalidTypeForm=false

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import attrs
import numpy as np
import warp as wp

from flatsim.drive import DriveModel

wp.config.quiet = True
wp.set_module_options({'enable_backward': False})

BIG = wp.constant(1.0e30)
HULL = 8
CLEARANCE_CAP = wp.constant(255)


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.copysign(BIG, value)


@attrs.frozen
class Edges:
    """Wall segments with their z extents and floor bitmasks, and the flat grid cells each segment crosses."""

    a: np.ndarray
    b: np.ndarray
    z: np.ndarray
    levels: np.ndarray
    cells: np.ndarray
    index: np.ndarray


@attrs.frozen
class GridMap:
    """Occupancy grid, row 0 at the lowest y, with optional spawn mask, per-cell z extents, floor bitmasks, wall segments and clearance."""

    occupied: np.ndarray
    resolution: float
    origin: tuple[float, float] = (0.0, 0.0)
    spawn: np.ndarray | None = None
    z: tuple[np.ndarray, np.ndarray] | None = None
    levels: np.ndarray | None = None
    edges: Edges | None = None
    clearance: np.ndarray | None = None


@attrs.frozen
class Lidar:
    """Planar beam fan of a lidar mounted at `offset` (x, y, yaw) in the base frame."""

    beams: int = 640
    angle_min: float = -math.pi
    angle_increment: float = 2.0 * math.pi / 640
    range_max: float = 12.0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@attrs.frozen
class Robot:
    """Body (the convex hull of `footprint`, a disc of `radius` without one), drive response and lidar shared by every env."""

    radius: float
    drive: DriveModel
    lidar: Lidar = Lidar()
    footprint: tuple[tuple[float, float], ...] | None = None


@attrs.frozen
class Episodes:
    """How resets place the robot, its goal, static obstacle discs and pedestrians."""

    start_clearance: float = 1.0
    goal_distance: tuple[float, float] = (2.0, 1.0e9)
    obstacles: tuple[int, int] = (0, 0)
    obstacle_radius: tuple[float, float] = (0.2, 0.5)
    obstacle_clearance: float = 1.0
    peds: tuple[int, int] = (0, 0)
    ped_radius: float = 0.3
    ped_speed: tuple[float, float] = (0.5, 1.2)
    ped_clearance: float = 1.0
    tries: int = 64


@wp.struct
class Placement:
    start_clearance: float
    goal_min: float
    goal_max: float
    obstacles_min: int
    obstacles_max: int
    obstacle_radius_min: float
    obstacle_radius_max: float
    obstacle_clearance: float
    peds_min: int
    peds_max: int
    ped_radius: float
    ped_speed_min: float
    ped_speed_max: float
    ped_clearance: float
    tries: int


def placement(episodes: Episodes) -> Placement:
    """Kernel form of `episodes`."""
    out = Placement()
    out.start_clearance = episodes.start_clearance
    out.goal_min, out.goal_max = (_finite(d) for d in episodes.goal_distance)
    out.obstacles_min, out.obstacles_max = episodes.obstacles
    out.obstacle_radius_min, out.obstacle_radius_max = episodes.obstacle_radius
    out.obstacle_clearance = episodes.obstacle_clearance
    out.peds_min, out.peds_max = episodes.peds
    out.ped_radius = episodes.ped_radius
    out.ped_speed_min, out.ped_speed_max = episodes.ped_speed
    out.ped_clearance = episodes.ped_clearance
    out.tries = episodes.tries
    return out


@wp.struct
class Drive:
    low: wp.vec3
    high: wp.vec3
    accel: wp.vec3
    gain: wp.vec3
    lag: float
    traction: float
    pivot: float
    timeout: float
    min_turning_radius: float


@wp.struct
class Maps:
    occupied: wp.array(dtype=wp.uint8)
    clearance: wp.array(dtype=wp.uint8)
    offset: wp.array(dtype=int)
    width: wp.array(dtype=int)
    height: wp.array(dtype=int)
    origin: wp.array(dtype=wp.vec2)
    free_offset: wp.array(dtype=int)
    free_count: wp.array(dtype=int)
    free: wp.array(dtype=int)
    lo: wp.array(dtype=float)
    hi: wp.array(dtype=float)
    mask: wp.array(dtype=int)
    edge_start: wp.array(dtype=int)
    edge_index: wp.array(dtype=int)
    edge_a: wp.array(dtype=wp.vec2)
    edge_b: wp.array(dtype=wp.vec2)
    edge_lo: wp.array(dtype=float)
    edge_hi: wp.array(dtype=float)
    edge_mask: wp.array(dtype=int)
    resolution: float


@wp.struct
class Discs:
    pos: wp.array(dtype=wp.vec2)
    vel: wp.array(dtype=wp.vec2)
    goal: wp.array(dtype=wp.vec2)
    speed: wp.array(dtype=float)
    radius: wp.array(dtype=float)
    ped: wp.array(dtype=int)
    lo: wp.array(dtype=float)
    hi: wp.array(dtype=float)
    mask: wp.array(dtype=int)
    per_env: int


@wp.struct
class Boxes:
    center: wp.array(dtype=wp.vec2)
    axis: wp.array(dtype=wp.vec2)
    half: wp.array(dtype=wp.vec2)
    lo: wp.array(dtype=float)
    hi: wp.array(dtype=float)
    mask: wp.array(dtype=int)
    velocity: wp.array(dtype=wp.vec2)
    count: int


@wp.struct
class SocialForce:
    tau: float
    ped_a: float
    ped_b: float
    robot_a: float
    robot_b: float
    wall_a: float
    wall_b: float
    wall_reach: float
    goal_radius: float


def drive_struct(model: DriveModel) -> Drive:
    """Kernel form of a drive model, infinities clamped to BIG."""
    axes = (model.linear, model.lateral, model.angular)
    drive = Drive()
    drive.low = wp.vec3(*(_finite(axis.low) for axis in axes))
    drive.high = wp.vec3(*(_finite(axis.high) for axis in axes))
    drive.accel = wp.vec3(*(_finite(axis.accel) for axis in axes))
    drive.gain = wp.vec3(*model.gain)
    drive.lag = model.lag
    drive.traction = _finite(model.traction)
    drive.pivot = model.pivot
    drive.timeout = model.timeout
    drive.min_turning_radius = model.min_turning_radius
    return drive


def box_struct(center: np.ndarray, yaw: np.ndarray, half: np.ndarray, z: np.ndarray, device: str, levels: np.ndarray | None = None, velocity: np.ndarray | None = None) -> Boxes:
    """Kernel form of oriented boxes shared by every env."""
    n = len(yaw)
    pad = max(1, n)

    def column(values: np.ndarray, width: int) -> np.ndarray:
        out = np.zeros((pad, width) if width else pad, dtype=np.float32)
        out[:n] = values
        return out

    boxes = Boxes()
    boxes.center = wp.array(column(center, 2), dtype=wp.vec2, device=device)
    boxes.axis = wp.array(column(np.stack([np.cos(yaw), np.sin(yaw)], axis=-1).reshape(n, 2), 2), dtype=wp.vec2, device=device)
    boxes.half = wp.array(column(half, 2), dtype=wp.vec2, device=device)
    boxes.lo = wp.array(column(np.asarray(z).reshape(n, 2)[:, 0], 0), dtype=float, device=device)
    boxes.hi = wp.array(column(np.asarray(z).reshape(n, 2)[:, 1], 0), dtype=float, device=device)
    mask = np.ones(pad, dtype=np.int32)
    if levels is not None:
        mask[:n] = levels
    boxes.mask = wp.array(mask, dtype=int, device=device)
    boxes.velocity = wp.array(column(np.zeros((n, 2)) if velocity is None else velocity, 2), dtype=wp.vec2, device=device)
    boxes.count = n
    return boxes


def clearance(occupied: np.ndarray, cap: int = CLEARANCE_CAP) -> np.ndarray:
    """Chebyshev distance in cells from each cell to the nearest occupied one, 0 on occupied cells, capped."""
    out = np.full(occupied.shape, cap, dtype=np.uint8)
    reach = occupied.astype(bool)
    out[reach] = 0
    for ring in range(1, cap):
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= grown[:, :-1].copy()
        grown[:, :-1] |= grown[:, 1:].copy()
        fresh = grown & ~reach
        if not fresh.any():
            break
        out[fresh] = ring
        reach = grown
    return out


@wp.func
def _cell(maps: Maps, m: int, x: int, y: int) -> int:
    if x < 0 or y < 0 or x >= maps.width[m] or y >= maps.height[m]:
        return -1
    return maps.offset[m] + y * maps.width[m] + x


@wp.func
def _wall_hit(maps: Maps, m: int, p: wp.vec2, r: float, bit: int) -> int:
    res = maps.resolution
    o = maps.origin[m]
    x0 = int(wp.floor((p[0] - r - o[0]) / res))
    x1 = int(wp.floor((p[0] + r - o[0]) / res))
    y0 = int(wp.floor((p[1] - r - o[1]) / res))
    y1 = int(wp.floor((p[1] + r - o[1]) / res))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            c = _cell(maps, m, x, y)
            if c >= 0:
                if maps.occupied[c] != wp.uint8(0) and (maps.mask[c] & bit) != 0:
                    nx = wp.clamp(p[0], o[0] + float(x) * res, o[0] + float(x + 1) * res)
                    ny = wp.clamp(p[1], o[1] + float(y) * res, o[1] + float(y + 1) * res)
                    if (nx - p[0]) * (nx - p[0]) + (ny - p[1]) * (ny - p[1]) < r * r:
                        return 1
    return 0


@wp.func
def _disc_hit(discs: Discs, env: int, p: wp.vec2, r: float, peds: int, bit: int) -> int:
    for k in range(env * discs.per_env, (env + 1) * discs.per_env):
        rk = discs.radius[k]
        if rk > 0.0 and (peds == 1 or discs.ped[k] == 0) and (discs.mask[k] & bit) != 0:
            if wp.length(p - discs.pos[k]) < r + rk:
                return 1
    return 0


@wp.func
def _box_near(boxes: Boxes, k: int, p: wp.vec2) -> wp.vec2:
    a = boxes.axis[k]
    h = boxes.half[k]
    q = p - boxes.center[k]
    u = wp.clamp(q[0] * a[0] + q[1] * a[1], -h[0], h[0])
    v = wp.clamp(-q[0] * a[1] + q[1] * a[0], -h[1], h[1])
    return boxes.center[k] + wp.vec2(u * a[0] - v * a[1], u * a[1] + v * a[0])


@wp.func
def _carry(boxes: Boxes, p: wp.vec2, reach: float, out: wp.vec2, bit: int) -> float:
    speed = wp.float32(0.0)
    for k in range(boxes.count):
        if (boxes.mask[k] & bit) != 0 and wp.length(_box_near(boxes, k, p) - p) < reach:
            speed = wp.max(speed, wp.dot(boxes.velocity[k], out))
    return speed


@wp.func
def _box_hit(boxes: Boxes, p: wp.vec2, r: float, bit: int) -> int:
    for k in range(boxes.count):
        if (boxes.mask[k] & bit) != 0 and wp.length(_box_near(boxes, k, p) - p) < r:
            return 1
    return 0


def convex_hull(points: np.ndarray) -> np.ndarray | None:
    """Counter-clockwise convex hull of 2D points, None unless it has 3 to HULL corners."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=np.float64).reshape(-1, 2)})
    if len(pts) < 3:
        return None

    def half(seq: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for q in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 1.0e-12:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(pts), half(pts[::-1])
    hull = np.array(lower[:-1] + upper[:-1])
    return hull if 3 <= len(hull) <= HULL else None


def body_hull(footprint: Sequence[tuple[float, float]] | None, radius: float) -> tuple[np.ndarray | None, float]:
    """Convex hull of `footprint` and its circumradius, None and `radius` without one."""
    hull = convex_hull(np.asarray(footprint, dtype=np.float64)) if footprint else None
    return hull, float(np.linalg.norm(hull, axis=1).max()) if hull is not None else float(radius)


def hull_arrays(hulls: Sequence[np.ndarray | None], device: str) -> tuple[wp.array, wp.array]:
    """Padded body-frame corners and corner counts of each robot, 0 for a disc."""
    corners = np.zeros((len(hulls), HULL, 2), dtype=np.float32)
    counts = np.zeros(len(hulls), dtype=np.int32)
    for k, hull in enumerate(hulls):
        if hull is not None:
            corners[k, : len(hull)] = hull
            counts[k] = len(hull)
    return wp.array(corners, dtype=wp.vec2, device=device), wp.array(counts, dtype=int, device=device)


@wp.func
def _corner(hulls: wp.array2d(dtype=wp.vec2), i: int, k: int, p: wp.vec2, c: float, s: float, grow: float) -> wp.vec2:
    h = hulls[i, k] * grow
    return p + wp.vec2(c * h[0] - s * h[1], s * h[0] + c * h[1])


@wp.func
def _apart(hulls: wp.array2d(dtype=wp.vec2), n: int, i: int, p: wp.vec2, c: float, s: float, grow: float, q0: wp.vec2, q1: wp.vec2, q2: wp.vec2, q3: wp.vec2, axis: wp.vec2) -> int:
    lo = wp.float32(BIG)
    hi = wp.float32(-BIG)
    for k in range(n):
        d = wp.dot(_corner(hulls, i, k, p, c, s, grow), axis)
        lo = wp.min(lo, d)
        hi = wp.max(hi, d)
    qlo = wp.min(wp.min(wp.dot(q0, axis), wp.dot(q1, axis)), wp.min(wp.dot(q2, axis), wp.dot(q3, axis)))
    qhi = wp.max(wp.max(wp.dot(q0, axis), wp.dot(q1, axis)), wp.max(wp.dot(q2, axis), wp.dot(q3, axis)))
    if hi <= qlo or qhi <= lo:
        return 1
    return 0


@wp.func
def _hull_quad(hulls: wp.array2d(dtype=wp.vec2), n: int, i: int, p: wp.vec2, c: float, s: float, grow: float, q0: wp.vec2, q1: wp.vec2, q2: wp.vec2, q3: wp.vec2) -> int:
    if _apart(hulls, n, i, p, c, s, grow, q0, q1, q2, q3, q1 - q0) == 1:
        return 0
    if _apart(hulls, n, i, p, c, s, grow, q0, q1, q2, q3, q3 - q0) == 1:
        return 0
    for k in range(n):
        e = _corner(hulls, i, (k + 1) % n, p, c, s, grow) - _corner(hulls, i, k, p, c, s, grow)
        if _apart(hulls, n, i, p, c, s, grow, q0, q1, q2, q3, wp.vec2(e[1], -e[0])) == 1:
            return 0
    return 1


@wp.func
def _hull_disc(hulls: wp.array2d(dtype=wp.vec2), n: int, i: int, p: wp.vec2, c: float, s: float, grow: float, q: wp.vec2, r: float) -> int:
    inside = wp.int32(1)
    best = wp.float32(BIG)
    for k in range(n):
        a = _corner(hulls, i, k, p, c, s, grow)
        e = _corner(hulls, i, (k + 1) % n, p, c, s, grow) - a
        if wp.dot(q - a, wp.vec2(e[1], -e[0])) > 0.0:
            inside = 0
        t = wp.clamp(wp.dot(q - a, e) / wp.max(wp.dot(e, e), 1.0e-12), 0.0, 1.0)
        best = wp.min(best, wp.length(a + e * t - q))
    if inside == 1 or best < r:
        return 1
    return 0


@wp.func
def _body_hit(maps: Maps, discs: Discs, boxes: Boxes, hulls: wp.array2d(dtype=wp.vec2), hull_n: wp.array(dtype=int), env: int, m: int, p: wp.vec2, yaw: float, r: float, grow: float, peds: int, bit: int) -> int:
    n = hull_n[env]
    if n == 0:
        reach = r * grow
        if _wall_hit(maps, m, p, reach, bit) == 1:
            return 1
        if _box_hit(boxes, p, reach, bit) == 1:
            return 1
        return _disc_hit(discs, env, p, reach, peds, bit)
    c = wp.cos(yaw)
    s = wp.sin(yaw)
    reach = r * grow
    res = maps.resolution
    o = maps.origin[m]
    x0 = int(wp.floor((p[0] - reach - o[0]) / res))
    x1 = int(wp.floor((p[0] + reach - o[0]) / res))
    y0 = int(wp.floor((p[1] - reach - o[1]) / res))
    y1 = int(wp.floor((p[1] + reach - o[1]) / res))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            cell = _cell(maps, m, x, y)
            if cell >= 0:
                if maps.occupied[cell] != wp.uint8(0) and (maps.mask[cell] & bit) != 0:
                    ax = o[0] + float(x) * res
                    ay = o[1] + float(y) * res
                    if _hull_quad(hulls, n, env, p, c, s, grow, wp.vec2(ax, ay), wp.vec2(ax + res, ay), wp.vec2(ax + res, ay + res), wp.vec2(ax, ay + res)) == 1:
                        return 1
    for k in range(boxes.count):
        if (boxes.mask[k] & bit) != 0 and wp.length(_box_near(boxes, k, p) - p) < reach:
            a = boxes.axis[k]
            h = boxes.half[k]
            u = wp.vec2(a[0], a[1]) * h[0]
            v = wp.vec2(-a[1], a[0]) * h[1]
            ctr = boxes.center[k]
            if _hull_quad(hulls, n, env, p, c, s, grow, ctr - u - v, ctr + u - v, ctr + u + v, ctr - u + v) == 1:
                return 1
    for k in range(env * discs.per_env, (env + 1) * discs.per_env):
        rk = discs.radius[k]
        if rk > 0.0 and (peds == 1 or discs.ped[k] == 0) and (discs.mask[k] & bit) != 0:
            if wp.length(p - discs.pos[k]) < reach + rk:
                if _hull_disc(hulls, n, env, p, c, s, grow, discs.pos[k], rk) == 1:
                    return 1
    return 0


@wp.func
def _away(p: wp.vec2, q: wp.vec2, reach: float) -> wp.vec2:
    d = wp.length(p - q)
    if d >= reach or d <= 0.0:
        return wp.vec2(0.0, 0.0)
    return (p - q) * ((reach - d) / d)


@wp.func
def _normal(maps: Maps, discs: Discs, boxes: Boxes, env: int, m: int, p: wp.vec2, reach: float, bit: int) -> wp.vec2:
    res = maps.resolution
    o = maps.origin[m]
    acc = wp.vec2(0.0, 0.0)
    x0 = int(wp.floor((p[0] - reach - o[0]) / res))
    x1 = int(wp.floor((p[0] + reach - o[0]) / res))
    y0 = int(wp.floor((p[1] - reach - o[1]) / res))
    y1 = int(wp.floor((p[1] + reach - o[1]) / res))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            c = _cell(maps, m, x, y)
            if c >= 0:
                if maps.occupied[c] != wp.uint8(0) and (maps.mask[c] & bit) != 0:
                    q = wp.vec2(wp.clamp(p[0], o[0] + float(x) * res, o[0] + float(x + 1) * res), wp.clamp(p[1], o[1] + float(y) * res, o[1] + float(y + 1) * res))
                    acc = acc + _away(p, q, reach)
    for k in range(boxes.count):
        if (boxes.mask[k] & bit) != 0:
            acc = acc + _away(p, _box_near(boxes, k, p), reach)
    for k in range(env * discs.per_env, (env + 1) * discs.per_env):
        rk = discs.radius[k]
        if rk > 0.0 and discs.ped[k] == 0 and (discs.mask[k] & bit) != 0:
            gap = p - discs.pos[k]
            d = wp.length(gap)
            if d > rk:
                acc = acc + _away(p, discs.pos[k] + gap * (rk / d), reach)
    n = wp.length(acc)
    if n <= 0.0:
        return wp.vec2(0.0, 0.0)
    return acc / n


@wp.func
def _round_hit(maps: Maps, discs: Discs, boxes: Boxes, env: int, m: int, p: wp.vec2, r: float, peds: int, bit: int) -> int:
    if _wall_hit(maps, m, p, r, bit) == 1:
        return 1
    if _box_hit(boxes, p, r, bit) == 1:
        return 1
    return _disc_hit(discs, env, p, r, peds, bit)


@wp.func
def _toward(current: float, target: float, step: float) -> float:
    return current + wp.clamp(target - current, -step, step)


@wp.func
def _wrap(angle: float) -> float:
    return wp.atan2(wp.sin(angle), wp.cos(angle))


@functools.cache
def drive_kernel(hull: bool, push: bool, touch: bool) -> wp.Kernel:
    """Drive kernel for hulls or discs, optionally pushing robots out of moved shapes and flagging touches in `contact`."""

    @wp.func
    def hit(maps: Maps, discs: Discs, boxes: Boxes, hulls: wp.array2d(dtype=wp.vec2), hull_n: wp.array(dtype=int), env: int, m: int, p: wp.vec2, yaw: float, r: float, grow: float, peds: int, bit: int) -> int:
        if wp.static(hull):
            return _body_hit(maps, discs, boxes, hulls, hull_n, env, m, p, yaw, r, grow, peds, bit)
        return _round_hit(maps, discs, boxes, env, m, p, r * grow, peds, bit)

    @wp.kernel
    def drive(
        drives: wp.array(dtype=Drive),
        dt: float,
        rigid: int,
        radii: wp.array(dtype=float),
        hulls: wp.array2d(dtype=wp.vec2),
        hull_n: wp.array(dtype=int),
        maps: Maps,
        discs: Discs,
        boxes: Boxes,
        bits: wp.array(dtype=int),
        map_of: wp.array(dtype=int),
        command: wp.array(dtype=wp.vec3),
        age: wp.array(dtype=float),
        setpoint: wp.array(dtype=wp.vec3),
        twist: wp.array(dtype=wp.vec3),
        pose: wp.array(dtype=wp.vec3),
        contact: wp.array(dtype=int),
    ):
        i = wp.tid()
        drive = drives[i]
        radius = radii[i]
        bit = bits[i]
        a = age[i]
        age[i] = a + dt
        cmd = command[i]
        if a > drive.timeout:
            cmd = wp.vec3(0.0, 0.0, 0.0)
        sp = setpoint[i]
        sp = wp.vec3(
            _toward(sp[0], wp.clamp(cmd[0], drive.low[0], drive.high[0]), drive.accel[0] * dt),
            _toward(sp[1], wp.clamp(cmd[1], drive.low[1], drive.high[1]), drive.accel[1] * dt),
            _toward(sp[2], wp.clamp(cmd[2], drive.low[2], drive.high[2]), drive.accel[2] * dt),
        )
        setpoint[i] = sp
        tw = twist[i]
        turn = sp[2] * drive.gain[2]
        target = wp.vec3(sp[0] * drive.gain[0], sp[1] * drive.gain[1] - drive.pivot * turn, turn)
        if drive.lag > 0.0:
            target = tw + (target - tw) * (1.0 - wp.exp(-dt / drive.lag))
        dvx = target[0] - tw[0]
        dvy = target[1] - tw[1]
        change = wp.sqrt(dvx * dvx + dvy * dvy)
        scale = wp.float32(0.0)
        if change > 0.0:
            scale = wp.min(1.0, drive.traction * dt / change)
        vx = tw[0] + dvx * scale
        vy = tw[1] + dvy * scale
        wz = target[2]
        if drive.min_turning_radius > 0.0:
            limit = wp.abs(vx) / drive.min_turning_radius
            capped = wp.clamp(wz, -limit, limit)
            vy = vy + drive.pivot * (wz - capped)
            wz = capped
        ps = pose[i]
        c = wp.cos(ps[2])
        s = wp.sin(ps[2])
        old = wp.vec2(ps[0], ps[1])
        new = old + wp.vec2(c * vx - s * vy, s * vx + c * vy) * dt
        m = map_of[i]
        yaw = _wrap(ps[2] + wz * dt)
        start = old
        carried = wp.vec2(0.0, 0.0)
        corrected = wp.int32(0)
        if wp.static(push):
            if rigid == 1:
                if hit(maps, discs, boxes, hulls, hull_n, i, m, old, ps[2], radius, 1.0, 0, bit) == 1:
                    out = _normal(maps, discs, boxes, i, m, old, radius + 2.0 * maps.resolution, bit)
                    far = old + out * (radius + maps.resolution)
                    if wp.length(out) > 0.0 and hit(maps, discs, boxes, hulls, hull_n, i, m, far, ps[2], radius, 1.0, 0, bit) == 0:
                        inner = wp.float32(0.0)
                        outer = wp.float32(1.0)
                        for _k in range(10):
                            mid = 0.5 * (inner + outer)
                            if hit(maps, discs, boxes, hulls, hull_n, i, m, old + (far - old) * mid, ps[2], radius, 1.0, 0, bit) == 1:
                                inner = mid
                            else:
                                outer = mid
                        shift = (far - old) * outer
                        carried = out * _carry(boxes, start, radius + 2.0 * maps.resolution, out, bit)
                        old = old + shift
                        new = new + shift
                        start = old
                        corrected = 1
        if wp.static(hull):
            if rigid == 1 and hull_n[i] > 0:
                if hit(maps, discs, boxes, hulls, hull_n, i, m, old, yaw, radius, 1.0, 0, bit) == 1 and hit(maps, discs, boxes, hulls, hull_n, i, m, old, ps[2], radius, 1.0, 0, bit) == 0:
                    yaw = ps[2]
                    wz = wp.float32(0.0)
        if rigid == 1:
            if hit(maps, discs, boxes, hulls, hull_n, i, m, new, yaw, radius, 1.0, 0, bit) == 1:
                free = wp.float32(0.0)
                stuck = wp.float32(1.0)
                if hit(maps, discs, boxes, hulls, hull_n, i, m, old, yaw, radius, 1.0, 0, bit) == 0:
                    for _k in range(8):
                        mid = 0.5 * (free + stuck)
                        if hit(maps, discs, boxes, hulls, hull_n, i, m, old + (new - old) * mid, yaw, radius, 1.0, 0, bit) == 1:
                            stuck = mid
                        else:
                            free = mid
                stop = old + (new - old) * free
                normal = _normal(maps, discs, boxes, i, m, stop, radius + 2.0 * maps.resolution, bit)
                rest = new - stop
                along = rest - normal * wp.min(wp.dot(rest, normal), 0.0)
                slide_n = stop + along + normal * (0.5 * maps.resolution)
                slide_x = wp.vec2(new[0], stop[1])
                slide_y = wp.vec2(stop[0], new[1])
                best = stop
                gain = wp.float32(0.0)
                if wp.dot(slide_x - stop, along) > gain and hit(maps, discs, boxes, hulls, hull_n, i, m, slide_x, yaw, radius, 1.0, 0, bit) == 0:
                    best = slide_x
                    gain = wp.dot(slide_x - stop, along)
                if wp.dot(slide_y - stop, along) > gain and hit(maps, discs, boxes, hulls, hull_n, i, m, slide_y, yaw, radius, 1.0, 0, bit) == 0:
                    best = slide_y
                    gain = wp.dot(slide_y - stop, along)
                if wp.length(normal) > 0.0:
                    if hit(maps, discs, boxes, hulls, hull_n, i, m, stop + along, yaw, radius, 1.0, 0, bit) == 0:
                        slide_n = stop + along
                    elif hit(maps, discs, boxes, hulls, hull_n, i, m, slide_n, yaw, radius, 1.0, 0, bit) == 1:
                        reach = wp.float32(0.0)
                        short = wp.float32(1.0)
                        for _k in range(8):
                            mid = 0.5 * (reach + short)
                            if hit(maps, discs, boxes, hulls, hull_n, i, m, stop + (slide_n - stop) * mid, yaw, radius, 1.0, 0, bit) == 1:
                                short = mid
                            else:
                                reach = mid
                        slide_n = stop + (slide_n - stop) * reach
                    if wp.dot(slide_n - stop, along) > gain * 1.01 + 1.0e-9 and hit(maps, discs, boxes, hulls, hull_n, i, m, slide_n, yaw, radius, 1.0, 0, bit) == 0:
                        best = slide_n
                new = best
                corrected = 1
        if corrected == 1:
            moved = (new - start) / dt + carried
            vx = c * moved[0] + s * moved[1]
            vy = -s * moved[0] + c * moved[1]
        pose[i] = wp.vec3(new[0], new[1], yaw)
        twist[i] = wp.vec3(vx, vy, wz)
        if wp.static(touch):
            contact[i] = hit(maps, discs, boxes, hulls, hull_n, i, m, new, yaw, radius, (radius + 1.0e-3) / radius, 1, bit)

    return drive


@wp.kernel
def _command(twist: wp.array(dtype=wp.vec3), command: wp.array(dtype=wp.vec3), age: wp.array(dtype=float)):
    i = wp.tid()
    t = twist[i]
    if wp.isfinite(t):
        command[i] = t
        age[i] = 0.0


@wp.func
def _clear_at(maps: Maps, m: int, p: wp.vec2) -> int:
    o = maps.origin[m]
    c = _cell(maps, m, int(wp.floor((p[0] - o[0]) / maps.resolution)), int(wp.floor((p[1] - o[1]) / maps.resolution)))
    if c < 0:
        return CLEARANCE_CAP
    return int(maps.clearance[c])


@wp.kernel
def _peds(
    dt: float,
    sf: SocialForce,
    maps: Maps,
    map_of: wp.array(dtype=int),
    robot: wp.array(dtype=wp.vec3),
    robot_radius: float,
    seed: int,
    tick: int,
    pos_in: wp.array(dtype=wp.vec2),
    vel_in: wp.array(dtype=wp.vec2),
    discs: Discs,
):
    k = wp.tid()
    if discs.ped[k] == 0 or discs.radius[k] <= 0.0:
        discs.pos[k] = pos_in[k]
        discs.vel[k] = vel_in[k]
        return
    env = k // discs.per_env
    m = map_of[env]
    p = pos_in[k]
    v = vel_in[k]
    rk = discs.radius[k]
    to_goal = discs.goal[k] - p
    dist_goal = wp.length(to_goal)
    desired = wp.vec2(0.0, 0.0)
    if dist_goal > 1.0e-6:
        desired = to_goal / dist_goal * discs.speed[k]
    f = (desired - v) / sf.tau
    for q in range(env * discs.per_env, (env + 1) * discs.per_env):
        if q != k and discs.radius[q] > 0.0:
            d = p - pos_in[q]
            n = wp.length(d)
            if n > 1.0e-6:
                a = sf.ped_a
                if discs.ped[q] == 0:
                    a = sf.wall_a
                f = f + d / n * a * wp.exp((rk + discs.radius[q] - n) / sf.ped_b)
    rp = robot[env]
    d = p - wp.vec2(rp[0], rp[1])
    n = wp.length(d)
    if n > 1.0e-6:
        f = f + d / n * sf.robot_a * wp.exp((rk + robot_radius - n) / sf.robot_b)
    for j in range(8):
        ang = float(j) * 0.7853981633974483
        u = wp.vec2(wp.cos(ang), wp.sin(ang))
        t = float(maps.resolution)
        while t <= sf.wall_reach:
            if _clear_at(maps, m, p + u * t) == 0:
                f = f - u * sf.wall_a * wp.exp((rk - t) / sf.wall_b)
                break
            t = t + maps.resolution
    v = v + f * dt
    speed = wp.length(v)
    vmax = 1.5 * discs.speed[k]
    if speed > vmax:
        v = v / speed * vmax
    p = p + v * dt
    if _clear_at(maps, m, p) == 0:
        p = pos_in[k]
        v = wp.vec2(0.0, 0.0)
    discs.pos[k] = p
    discs.vel[k] = v
    if wp.length(discs.goal[k] - p) < sf.goal_radius:
        state = wp.rand_init(seed, k * 7919 + tick)
        count = maps.free_count[m]
        if count > 0:
            discs.goal[k] = _free_point(maps, m, wp.randi(state, 0, count), wp.randf(state), wp.randf(state))


@wp.func
def _free_point(maps: Maps, m: int, pick: int, fx: float, fy: float) -> wp.vec2:
    c = maps.free[maps.free_offset[m] + pick]
    w = maps.width[m]
    o = maps.origin[m]
    return wp.vec2(o[0] + (float(c % w) + fx) * maps.resolution, o[1] + (float(c // w) + fy) * maps.resolution)


@wp.func
def _sample_clear(maps: Maps, m: int, key: int, need: float, tries: int) -> wp.vec2:
    state = wp.rand_init(key)
    count = maps.free_count[m]
    best = wp.vec2(0.0, 0.0)
    if count == 0:
        return best
    widest = wp.int32(-1)
    for _t in range(tries):
        p = _free_point(maps, m, wp.randi(state, 0, count), wp.randf(state), wp.randf(state))
        c = _clear_at(maps, m, p)
        if float(c - 1) * maps.resolution >= need:
            return p
        if c > widest:
            best = p
            widest = c
    return best


@wp.kernel
def _reset(
    ep: Placement,
    maps: Maps,
    discs: Discs,
    radius: float,
    seed: int,
    mask: wp.array(dtype=int),
    episode: wp.array(dtype=int),
    next_map: wp.array(dtype=int),
    map_of: wp.array(dtype=int),
    pose: wp.array(dtype=wp.vec3),
    twist: wp.array(dtype=wp.vec3),
    setpoint: wp.array(dtype=wp.vec3),
    command: wp.array(dtype=wp.vec3),
    age: wp.array(dtype=float),
    goal: wp.array(dtype=wp.vec2),
    contact: wp.array(dtype=int),
):
    i = wp.tid()
    if mask[i] == 0:
        return
    e = episode[i] + 1
    episode[i] = e
    state = wp.rand_init(seed, i * 7919 + e * 104729)
    m = next_map[i]
    map_of[i] = m
    zero = wp.vec3(0.0, 0.0, 0.0)
    twist[i] = zero
    setpoint[i] = zero
    command[i] = zero
    age[i] = 0.0
    contact[i] = 0
    first = i * discs.per_env
    for k in range(first, first + discs.per_env):
        discs.radius[k] = 0.0
        discs.vel[k] = wp.vec2(0.0, 0.0)
    start = _sample_clear(maps, m, wp.randi(state), ep.start_clearance + radius, ep.tries)
    target = wp.vec2(start)
    miss = float(BIG)
    for _t in range(ep.tries):
        g = _sample_clear(maps, m, wp.randi(state), ep.start_clearance + radius, 4)
        d = wp.length(g - start)
        off = wp.max(wp.max(ep.goal_min - d, d - ep.goal_max), 0.0)
        if off < miss:
            target = g
            miss = off
        if off == 0.0:
            break
    pose[i] = wp.vec3(start[0], start[1], wp.randf(state, -3.141592653589793, 3.141592653589793))
    goal[i] = target
    n_obs = wp.randi(state, ep.obstacles_min, ep.obstacles_max + 1)
    n_ped = wp.randi(state, ep.peds_min, ep.peds_max + 1)
    slot = int(first)
    for _o in range(n_obs):
        if slot < first + discs.per_env:
            r = wp.randf(state, ep.obstacle_radius_min, ep.obstacle_radius_max)
            for _t in range(ep.tries):
                p = _sample_clear(maps, m, wp.randi(state), r, 4)
                if wp.length(p - start) >= r + radius + ep.obstacle_clearance and wp.length(p - target) >= r + radius + ep.obstacle_clearance:
                    discs.pos[slot] = p
                    discs.goal[slot] = p
                    discs.radius[slot] = r
                    discs.ped[slot] = 0
                    discs.speed[slot] = 0.0
                    slot = slot + 1
                    break
    for _o in range(n_ped):
        if slot < first + discs.per_env:
            for _t in range(ep.tries):
                p = _sample_clear(maps, m, wp.randi(state), ep.ped_radius, 4)
                if wp.length(p - start) >= ep.ped_radius + radius + ep.ped_clearance:
                    discs.pos[slot] = p
                    discs.goal[slot] = _sample_clear(maps, m, wp.randi(state), ep.ped_radius, 4)
                    discs.radius[slot] = ep.ped_radius
                    discs.ped[slot] = 1
                    discs.speed[slot] = wp.randf(state, ep.ped_speed_min, ep.ped_speed_max)
                    slot = slot + 1
                    break


@wp.func
def _band(t_in: float, lo: float, hi: float, slope: float) -> float:
    rise = slope * t_in
    if lo <= rise and rise <= hi:
        return t_in
    return BIG


@wp.func
def _ray_circle(o: wp.vec2, d: wp.vec2, c: wp.vec2, r: float, lo: float, hi: float, slope: float) -> float:
    oc = o - c
    b = wp.dot(oc, d)
    disc = b * b - (wp.dot(oc, oc) - r * r)
    if disc < 0.0:
        return BIG
    root = wp.sqrt(disc)
    if root - b < 0.0:
        return BIG
    return _band(wp.max(0.0, -b - root), lo, hi, slope)


@wp.func
def _ray_box(boxes: Boxes, k: int, o: wp.vec2, d: wp.vec2, lo: float, hi: float, slope: float) -> float:
    a = boxes.axis[k]
    h = boxes.half[k]
    q = o - boxes.center[k]
    ol = wp.vec2(q[0] * a[0] + q[1] * a[1], -q[0] * a[1] + q[1] * a[0])
    dl = wp.vec2(d[0] * a[0] + d[1] * a[1], -d[0] * a[1] + d[1] * a[0])
    t_in = wp.float32(0.0)
    t_out = BIG
    for axis in range(2):
        if wp.abs(dl[axis]) < 1.0e-12:
            if wp.abs(ol[axis]) > h[axis]:
                return BIG
        else:
            ta = (-h[axis] - ol[axis]) / dl[axis]
            tb = (h[axis] - ol[axis]) / dl[axis]
            t_in = wp.max(t_in, wp.min(ta, tb))
            t_out = wp.min(t_out, wp.max(ta, tb))
    if t_in > t_out:
        return BIG
    return _band(t_in, lo, hi, slope)


@wp.func
def _ray_segment(o: wp.vec2, d: wp.vec2, a: wp.vec2, b: wp.vec2) -> float:
    e = b - a
    den = d[0] * e[1] - d[1] * e[0]
    if wp.abs(den) < 1.0e-12:
        return BIG
    w = a - o
    s = (w[0] * e[1] - w[1] * e[0]) / den
    u = (w[0] * d[1] - w[1] * d[0]) / den
    if s < 0.0 or u < 0.0 or u > 1.0:
        return BIG
    return s


@wp.func
def _march(maps: Maps, m: int, o: wp.vec2, d: wp.vec2, reach: float, sz: float, slope: float, bit: int) -> float:
    res = maps.resolution
    org = maps.origin[m]
    w = maps.width[m]
    h = maps.height[m]
    gx = (o[0] - org[0]) / res
    gy = (o[1] - org[1]) / res
    dx = d[0]
    dy = d[1]
    lo = wp.float32(0.0)
    hi = reach / res
    if wp.abs(dx) < 1.0e-12:
        if gx < 0.0 or gx >= float(w):
            return BIG
    else:
        ta = (0.0 - gx) / dx
        tb = (float(w) - gx) / dx
        lo = wp.max(lo, wp.min(ta, tb))
        hi = wp.min(hi, wp.max(ta, tb))
    if wp.abs(dy) < 1.0e-12:
        if gy < 0.0 or gy >= float(h):
            return BIG
    else:
        ta = (0.0 - gy) / dy
        tb = (float(h) - gy) / dy
        lo = wp.max(lo, wp.min(ta, tb))
        hi = wp.min(hi, wp.max(ta, tb))
    if lo > hi:
        return BIG
    t = lo
    step_x = 1
    if dx < 0.0:
        step_x = -1
    step_y = 1
    if dy < 0.0:
        step_y = -1
    inv_x = BIG
    if wp.abs(dx) > 1.0e-12:
        inv_x = wp.abs(1.0 / dx)
    inv_y = BIG
    if wp.abs(dy) > 1.0e-12:
        inv_y = wp.abs(1.0 / dy)
    restart = wp.int32(1)
    x = wp.int32(0)
    y = wp.int32(0)
    next_x = wp.float32(0.0)
    next_y = wp.float32(0.0)
    while t <= hi:
        if restart == 1:
            px = gx + dx * t
            py = gy + dy * t
            x = wp.clamp(int(wp.floor(px)), 0, w - 1)
            y = wp.clamp(int(wp.floor(py)), 0, h - 1)
            next_x = BIG
            if step_x > 0 and inv_x < BIG:
                next_x = t + (float(x + 1) - px) * inv_x
            elif inv_x < BIG:
                next_x = t + (px - float(x)) * inv_x
            next_y = BIG
            if step_y > 0 and inv_y < BIG:
                next_y = t + (float(y + 1) - py) * inv_y
            elif inv_y < BIG:
                next_y = t + (py - float(y)) * inv_y
            restart = 0
        if x < 0 or y < 0 or x >= w or y >= h:
            return BIG
        c = maps.offset[m] + y * w + x
        if maps.occupied[c] != wp.uint8(0) and (maps.mask[c] & bit) != 0:
            first = maps.edge_start[c]
            last = maps.edge_start[c + 1]
            if last > first:
                leave = wp.min(wp.min(next_x, next_y), hi) * res + 1.0e-5
                best = BIG
                for k in range(first, last):
                    j = maps.edge_index[k]
                    if (maps.edge_mask[j] & bit) != 0:
                        s = _ray_segment(o, d, maps.edge_a[j], maps.edge_b[j])
                        if s >= t * res - 1.0e-5 and s <= leave:
                            best = wp.min(best, _band(s, maps.edge_lo[j] - sz, maps.edge_hi[j] - sz, slope))
                if best < BIG:
                    return best
            else:
                hit = _band(t * res, maps.lo[c] - sz, maps.hi[c] - sz, slope)
                if hit < BIG:
                    return hit
        skip = int(maps.clearance[c]) - 1
        if skip >= 2:
            t = t + float(skip)
            restart = 1
        elif next_x < next_y:
            t = next_x
            next_x = next_x + inv_x
            x = x + step_x
        else:
            t = next_y
            next_y = next_y + inv_y
            y = y + step_y
    return BIG


@wp.func
def _first_hit(maps: Maps, discs: Discs, boxes: Boxes, env: int, m: int, o: wp.vec2, d: wp.vec2, reach: float, sz: float, slope: float, bit: int) -> float:
    best = _march(maps, m, o, d, reach, sz, slope, bit)
    for k in range(env * discs.per_env, (env + 1) * discs.per_env):
        if discs.radius[k] > 0.0 and (discs.mask[k] & bit) != 0:
            best = wp.min(best, _ray_circle(o, d, discs.pos[k], discs.radius[k], discs.lo[k] - sz, discs.hi[k] - sz, slope))
    for k in range(boxes.count):
        if (boxes.mask[k] & bit) != 0:
            best = wp.min(best, _ray_box(boxes, k, o, d, boxes.lo[k] - sz, boxes.hi[k] - sz, slope))
    if best > reach:
        best = wp.inf
    return best


@wp.kernel
def _scan(
    maps: Maps,
    discs: Discs,
    boxes: Boxes,
    bits: wp.array(dtype=int),
    map_of: wp.array(dtype=int),
    pose: wp.array(dtype=wp.vec3),
    offset: wp.vec3,
    angle_min: float,
    increment: float,
    range_max: float,
    beams: int,
    ranges: wp.array(dtype=float),
):
    i, j = wp.tid()
    ps = pose[i]
    c = wp.cos(ps[2])
    s = wp.sin(ps[2])
    o = wp.vec2(ps[0] + c * offset[0] - s * offset[1], ps[1] + s * offset[0] + c * offset[1])
    ang = ps[2] + offset[2] + angle_min + float(j) * increment
    ranges[i * beams + j] = _first_hit(maps, discs, boxes, i, map_of[i], o, wp.vec2(wp.cos(ang), wp.sin(ang)), range_max, 0.0, 0.0, bits[i])


@wp.kernel
def _rays(
    maps: Maps,
    discs: Discs,
    boxes: Boxes,
    bits: wp.array(dtype=int),
    pose: wp.array(dtype=wp.vec3),
    base_z: wp.array(dtype=float),
    floor_z: wp.array(dtype=float),
    env: wp.array(dtype=int),
    mount: wp.array(dtype=wp.vec3),
    height: wp.array(dtype=float),
    slope: wp.array(dtype=float),
    reach: wp.array(dtype=float),
    top: float,
    out: wp.array(dtype=float),
):
    r = wp.tid()
    i = env[r]
    ps = pose[i]
    mt = mount[r]
    c = wp.cos(ps[2])
    s = wp.sin(ps[2])
    o = wp.vec2(ps[0] + c * mt[0] - s * mt[1], ps[1] + s * mt[0] + c * mt[1])
    ang = ps[2] + mt[2]
    sz = base_z[i] + height[r]
    rise = slope[r]
    floor = floor_z[i] - sz
    ground = wp.inf
    if rise < 0.0 and floor < 0.0:
        ground = floor / rise
    span = reach[r]
    if rise > 0.0:
        span = wp.min(span, wp.max(0.0, top - sz) / rise)
    elif rise < 0.0 and floor < 0.0:
        span = wp.min(span, ground)
    best = wp.inf
    if span > 0.0 or rise == 0.0:
        best = _first_hit(maps, discs, boxes, i, 0, o, wp.vec2(wp.cos(ang), wp.sin(ang)), span, sz, rise, bits[i])
    out[r] = wp.min(best, ground)


def _pack_maps(grid_maps: Sequence[GridMap], need: float, device: str) -> tuple[Maps, list[np.ndarray]]:
    occupied, clear, free, lows, highs, masks = [], [], [], [], [], []
    offsets, widths, heights, origins, free_offsets, free_counts = [], [], [], [], [], []
    starts, indices, ends_a, ends_b, edge_z, edge_levels = [], [], [], [], [], []
    total = free_total = edge_total = edge_count = 0
    resolution = grid_maps[0].resolution
    for grid in grid_maps:
        if not math.isclose(grid.resolution, resolution):
            raise ValueError(f'every map needs resolution {resolution}, got {grid.resolution}')
        occ = np.ascontiguousarray(grid.occupied, dtype=bool)
        cl = clearance(occ) if grid.clearance is None else np.asarray(grid.clearance, dtype=np.uint8)
        h, w = occ.shape
        allowed = (cl.astype(float) - 1.0) * resolution >= need
        if grid.spawn is not None:
            allowed &= np.asarray(grid.spawn, dtype=bool)
        cells = np.flatnonzero(allowed).astype(np.int32)
        occupied.append(occ.astype(np.uint8).ravel())
        lows.append(np.full(h * w, -BIG, np.float32) if grid.z is None else np.asarray(grid.z[0], np.float32).ravel())
        highs.append(np.full(h * w, BIG, np.float32) if grid.z is None else np.asarray(grid.z[1], np.float32).ravel())
        masks.append(np.ones(h * w, np.int32) if grid.levels is None else np.asarray(grid.levels, np.int32).ravel())
        clear.append(cl.ravel())
        free.append(cells)
        edges = grid.edges
        if edges is None:
            starts.append(np.full(h * w, edge_total, np.int32))
        else:
            order = np.argsort(edges.cells, kind='stable')
            starts.append((np.searchsorted(edges.cells[order], np.arange(h * w)) + edge_total).astype(np.int32))
            indices.append((edges.index[order] + edge_count).astype(np.int32))
            ends_a.append(np.asarray(edges.a, np.float32).reshape(-1, 2))
            ends_b.append(np.asarray(edges.b, np.float32).reshape(-1, 2))
            edge_z.append(np.asarray(edges.z, np.float32).reshape(-1, 2))
            edge_levels.append(np.asarray(edges.levels, np.int32).ravel())
            edge_total += len(order)
            edge_count += len(edges.a)
        offsets.append(total)
        widths.append(w)
        heights.append(h)
        origins.append(grid.origin)
        free_offsets.append(free_total)
        free_counts.append(len(cells))
        total += h * w
        free_total += len(cells)
    maps = Maps()
    maps.occupied = wp.array(np.concatenate(occupied), dtype=wp.uint8, device=device)
    maps.clearance = wp.array(np.concatenate(clear), dtype=wp.uint8, device=device)
    maps.offset = wp.array(offsets, dtype=int, device=device)
    maps.width = wp.array(widths, dtype=int, device=device)
    maps.height = wp.array(heights, dtype=int, device=device)
    maps.origin = wp.array(np.asarray(origins, dtype=np.float32), dtype=wp.vec2, device=device)
    maps.free_offset = wp.array(free_offsets, dtype=int, device=device)
    maps.free_count = wp.array(free_counts, dtype=int, device=device)
    maps.free = wp.array(np.concatenate(free) if free_total else np.zeros(1, np.int32), dtype=int, device=device)
    maps.lo = wp.array(np.concatenate(lows), dtype=float, device=device)
    maps.hi = wp.array(np.concatenate(highs), dtype=float, device=device)
    maps.mask = wp.array(np.concatenate(masks), dtype=int, device=device)
    maps.edge_start = wp.array(np.concatenate([*starts, np.array([edge_total], np.int32)]), dtype=int, device=device)
    maps.edge_index = wp.array(np.concatenate(indices) if indices else np.zeros(1, np.int32), dtype=int, device=device)
    maps.edge_a = wp.array(np.concatenate(ends_a) if ends_a else np.zeros((1, 2), np.float32), dtype=wp.vec2, device=device)
    maps.edge_b = wp.array(np.concatenate(ends_b) if ends_b else np.zeros((1, 2), np.float32), dtype=wp.vec2, device=device)
    maps.edge_lo = wp.array(np.concatenate(edge_z)[:, 0] if edge_z else np.zeros(1, np.float32), dtype=float, device=device)
    maps.edge_hi = wp.array(np.concatenate(edge_z)[:, 1] if edge_z else np.zeros(1, np.float32), dtype=float, device=device)
    maps.edge_mask = wp.array(np.concatenate(edge_levels) if edge_levels else np.zeros(1, np.int32), dtype=int, device=device)
    maps.resolution = resolution
    return maps, clear


def social_force(tau: float = 0.5, ped_a: float = 2.0, ped_b: float = 0.3, robot_a: float = 2.0, robot_b: float = 0.3, wall_a: float = 2.0, wall_b: float = 0.2, wall_reach: float = 1.0, goal_radius: float = 0.5) -> SocialForce:
    """Social force parameters of the pedestrian stand-in."""
    sf = SocialForce()
    sf.tau, sf.ped_a, sf.ped_b, sf.robot_a, sf.robot_b = tau, ped_a, ped_b, robot_a, robot_b
    sf.wall_a, sf.wall_b, sf.wall_reach, sf.goal_radius = wall_a, wall_b, wall_reach, goal_radius
    return sf


class BatchSim:
    """`n_envs` independent worlds, each a robot on one of `maps` with its goal, obstacle discs and pedestrians."""

    def __init__(
        self,
        maps: Sequence[GridMap],
        robot: Robot,
        n_envs: int,
        *,
        dt: float = 0.0333,
        episodes: Episodes | None = None,
        rigid: bool = True,
        device: str | None = None,
        seed: int = 0,
        sf: SocialForce | None = None,
        contacts: bool = True,
    ) -> None:
        wp.init()
        self._device = str(wp.get_device(device))
        self._robot = robot
        self._n = n_envs
        self._dt = dt
        self._rigid = int(rigid)
        self._seed = seed
        self._tick = 0
        episodes = episodes if episodes is not None else Episodes()
        self._episodes = episodes
        self._ep = placement(episodes)
        self._drives = wp.array([drive_struct(robot.drive)] * n_envs, dtype=Drive, device=self._device)
        hull, self._reach = body_hull(robot.footprint, robot.radius)
        self._drive = drive_kernel(hull is not None, False, contacts)
        self._radii = wp.full(n_envs, self._reach, dtype=float, device=self._device)
        self._hulls, self._hull_n = hull_arrays([hull] * n_envs, self._device)
        self._boxes = box_struct(np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2)), self._device)
        self._sf = sf if sf is not None else social_force()
        self._maps, _ = _pack_maps(maps, self._reach, self._device)
        per_env = max(1, episodes.obstacles[1] + episodes.peds[1])
        dev = self._device
        self._discs = Discs()
        self._discs.per_env = per_env
        for name, dtype in (('pos', wp.vec2), ('vel', wp.vec2), ('goal', wp.vec2), ('speed', float), ('radius', float), ('ped', int)):
            setattr(self._discs, name, wp.zeros(n_envs * per_env, dtype=dtype, device=dev))
        self._discs.lo = wp.full(n_envs * per_env, -BIG, dtype=float, device=dev)
        self._discs.hi = wp.full(n_envs * per_env, BIG, dtype=float, device=dev)
        self._discs.mask = wp.ones(n_envs * per_env, dtype=int, device=dev)
        self._bits = wp.ones(n_envs, dtype=int, device=dev)
        self._pos_in = wp.zeros(n_envs * per_env, dtype=wp.vec2, device=dev)
        self._vel_in = wp.zeros(n_envs * per_env, dtype=wp.vec2, device=dev)
        self._map_count = len(maps)
        rng = np.random.default_rng(seed)
        self.map_of = wp.array(rng.integers(0, len(maps), n_envs).astype(np.int32), dtype=int, device=dev)
        self._next_map = wp.clone(self.map_of)
        self.episode = wp.zeros(n_envs, dtype=int, device=dev)
        self.pose = wp.zeros(n_envs, dtype=wp.vec3, device=dev)
        self.twist = wp.zeros(n_envs, dtype=wp.vec3, device=dev)
        self.setpoint = wp.zeros(n_envs, dtype=wp.vec3, device=dev)
        self.command = wp.zeros(n_envs, dtype=wp.vec3, device=dev)
        self.age = wp.zeros(n_envs, dtype=float, device=dev)
        self.goal = wp.zeros(n_envs, dtype=wp.vec2, device=dev)
        self.contact = wp.zeros(n_envs, dtype=int, device=dev)
        self.ranges = wp.zeros(n_envs * robot.lidar.beams, dtype=float, device=dev)
        self._all = wp.ones(n_envs, dtype=int, device=dev)

    @property
    def n_envs(self) -> int:
        return self._n

    @property
    def device(self) -> str:
        return self._device

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def robot(self) -> Robot:
        return self._robot

    @property
    def discs(self) -> Discs:
        return self._discs

    def seed(self, seed: int) -> None:
        """Restart the episode stream from `seed` and redraw each env's map, both taking effect at the next reset."""
        self._seed = seed
        self._tick = 0
        self.episode.zero_()
        self._next_map.assign(np.random.default_rng(seed).integers(0, self._map_count, self._n).astype(np.int32))

    def reset(self, mask: wp.array | None = None) -> None:
        """New episodes for the envs whose `mask` entry is nonzero, every env without a mask, then a fresh scan."""
        wp.launch(
            _reset,
            dim=self._n,
            inputs=[self._ep, self._maps, self._discs, self._reach, self._seed, self._all if mask is None else mask, self.episode, self._next_map, self.map_of, self.pose, self.twist, self.setpoint, self.command, self.age, self.goal, self.contact],
            device=self._device,
        )
        self.cast()

    def set_command(self, twist: wp.array) -> None:
        """Body twist commands (vx, vy, wz) per env, each finite one restarting its command timeout."""
        wp.launch(_command, dim=self._n, inputs=[twist, self.command, self.age], device=self._device)

    def step(self, steps: int = 1) -> None:
        """Advance every env by `steps` physics steps, pedestrians first, then scan once."""
        for _ in range(steps):
            self._tick += 1
            if self._episodes.peds[1] > 0:
                wp.copy(self._pos_in, self._discs.pos)
                wp.copy(self._vel_in, self._discs.vel)
                wp.launch(_peds, dim=self._n * self._discs.per_env, inputs=[self._dt, self._sf, self._maps, self.map_of, self.pose, self._reach, self._seed, self._tick, self._pos_in, self._vel_in, self._discs], device=self._device)
            wp.launch(
                self._drive,
                dim=self._n,
                inputs=[self._drives, self._dt, self._rigid, self._radii, self._hulls, self._hull_n, self._maps, self._discs, self._boxes, self._bits, self.map_of, self.command, self.age, self.setpoint, self.twist, self.pose, self.contact],
                device=self._device,
            )
        self.cast()

    def cast(self) -> None:
        """Scan every env's lidar into `ranges`, inf where nothing lies within range_max."""
        lidar = self._robot.lidar
        wp.launch(
            _scan,
            dim=(self._n, lidar.beams),
            inputs=[self._maps, self._discs, self._boxes, self._bits, self.map_of, self.pose, wp.vec3(*lidar.offset), lidar.angle_min, lidar.angle_increment, lidar.range_max, lidar.beams, self.ranges],
            device=self._device,
        )
