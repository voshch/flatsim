"""The FlatWorld API on flatsim's batched core: one env per robot, outlines rasterized into a grid, boxes and discs analytic."""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence

import attrs
import numpy as np
import warp as wp

from flatsim.batch import BIG, CLEARANCE_CAP, Boxes, Discs, Drive, Edges, GridMap, _pack_maps, _rays, body_hull, box_struct, drive_kernel, drive_struct, hull_arrays
from flatsim.drive import DriveModel
from flatsim.world import _CONTACT_MARGIN, _LEVEL_EPS, _STEP_EPS, GROUND_SLAB, ROBOT_HEIGHT, Dynamics, Point, Pose2D, RobotState, ScanSpec, Touch, Twist2D

_NEVER = -1.0e9


@attrs.define
class _Shape:
    z: tuple[float, float]
    segments: np.ndarray | None = None
    half: Point | None = None
    radius: float = 0.0
    pose: Pose2D = (0.0, 0.0, 0.0)
    velocity: Point = (0.0, 0.0)


def _edges(corners: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(corners) == 1:
        return [(corners[0], corners[0])]
    return [(corners[k], corners[(k + 1) % len(corners)]) for k in range(len(corners) if len(corners) > 2 else 1)]


def _on_segment(a: np.ndarray, b: np.ndarray, q: np.ndarray) -> np.ndarray:
    e = b - a
    return a + e * float(np.clip(np.dot(q - a, e) / max(float(np.dot(e, e)), 1.0e-18), 0.0, 1.0))


def _inside(corners: np.ndarray, q: np.ndarray) -> bool:
    return len(corners) >= 3 and all((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) >= 0.0 for a, b in _edges(corners))


def _closest(a_corners: np.ndarray, a_radius: float, b_corners: np.ndarray, b_radius: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Gap between two convex shapes (counter-clockwise corners grown by a radius), the nearest surface point on each and the unit normal out of the first."""
    best = (math.inf, a_corners[0], b_corners[0])
    for q in a_corners:
        for u, v in _edges(b_corners):
            w = _on_segment(u, v, q)
            d = float(np.linalg.norm(w - q))
            if d < best[0]:
                best = (d, q, w)
    for q in b_corners:
        for u, v in _edges(a_corners):
            w = _on_segment(u, v, q)
            d = float(np.linalg.norm(q - w))
            if d < best[0]:
                best = (d, w, q)
    d, pa, pb = best
    away = (pb - pa) / d if d > 0.0 else np.zeros(2)
    gap = d - a_radius - b_radius
    if any(_inside(b_corners, q) for q in a_corners) or any(_inside(a_corners, q) for q in b_corners):
        return min(gap, 0.0), pa, pb, -away
    return gap, pa + away * a_radius, pb - away * b_radius, away


@attrs.define
class _Body:
    drive: DriveModel
    radius: float
    height: float
    z: float
    hull: np.ndarray | None = None
    command: Twist2D = (0.0, 0.0, 0.0)
    command_time: float = _NEVER


@attrs.frozen
class _Cells:
    segments: np.ndarray
    z: tuple[float, float]
    mask: int
    cells: np.ndarray
    index: np.ndarray


@attrs.frozen
class _Plan:
    keys: tuple[tuple[str, ScanSpec, int, int], ...]
    arrays: tuple[np.ndarray, ...]
    shapes: tuple[tuple[int, ...], ...]
    env: wp.array
    mount: wp.array
    height: wp.array
    slope: wp.array
    reach: wp.array
    out: wp.array


@wp.kernel
def _robot_discs(pose: wp.array[wp.vec3], first: int, discs: Discs):
    i, j = wp.tid()
    discs.pos[i * discs.per_env + first + j] = wp.vec2(pose[j][0], pose[j][1])


@wp.kernel
def _drift_boxes(boxes: Boxes, dt: float):
    k = wp.tid()
    boxes.center[k] = boxes.center[k] + boxes.velocity[k] * dt


@wp.kernel
def _drift_discs(discs: Discs, dt: float):
    i, k = wp.tid()
    slot = i * discs.per_env + k
    discs.pos[slot] = discs.pos[slot] + discs.vel[slot] * dt


def _crossed(a: np.ndarray, b: np.ndarray, low: np.ndarray, resolution: float) -> np.ndarray:
    """(col, row) of every grid cell the segment a to b passes through."""
    ga, gb = (a - low) / resolution, (b - low) / resolution
    span = gb - ga
    cuts = [np.array([0.0, 1.0])]
    for axis in range(2):
        if span[axis] != 0.0:
            lines = np.arange(math.floor(min(ga[axis], gb[axis])) + 1, math.ceil(max(ga[axis], gb[axis])))
            cuts.append((lines - ga[axis]) / span[axis])
    u = np.unique(np.clip(np.concatenate(cuts), 0.0, 1.0))
    mids = np.concatenate([u[:1], (u[:-1] + u[1:]) / 2.0, u[-1:]])
    return np.unique(np.floor(ga + span * mids[:, None]).astype(int), axis=0)


def _frame(segments: np.ndarray, resolution: float) -> tuple[np.ndarray, int, int]:
    """Origin, width and height of a grid covering `segments` with two cells of margin."""
    if len(segments):
        low = segments.reshape(-1, 2).min(axis=0) - 2 * resolution
        high = segments.reshape(-1, 2).max(axis=0) + 2 * resolution
    else:
        low, high = np.zeros(2), np.full(2, resolution)
    width, height = (np.ceil((high - low) / resolution).astype(int) + 1).tolist()
    return low, width, height


def _cells(segments: np.ndarray, z: tuple[float, float], mask: int, low: np.ndarray, width: int, height: int, resolution: float) -> _Cells | None:
    """Flat cells each placed segment of one outline crosses, None if one falls outside the grid."""
    cells, index = [], []
    for j, (a, b) in enumerate(segments):
        crossed = _crossed(a, b, low, resolution)
        cols, rows = crossed[:, 0], crossed[:, 1]
        if cols.min() < 0 or rows.min() < 0 or cols.max() >= width or rows.max() >= height:
            return None
        flat = np.unique(rows * width + cols)
        cells.append(flat)
        index.append(np.full(len(flat), j))
    empty = np.zeros(0, dtype=np.int64)
    return _Cells(segments, z, mask, np.concatenate(cells) if cells else empty, np.concatenate(index) if index else empty)


def _compose(parts: Sequence[_Cells], low: np.ndarray, width: int, height: int, resolution: float, clear: np.ndarray | None) -> GridMap:
    """Grid of the outline cells, with the z extent union and floor bitmask union per cell."""
    occupied = np.zeros(width * height, dtype=bool)
    lo = np.full(width * height, BIG, dtype=np.float32)
    hi = np.full(width * height, -BIG, dtype=np.float32)
    levels = np.zeros(width * height, dtype=np.int32)
    cells, index, offset = [], [], 0
    for part in parts:
        occupied[part.cells] = True
        np.minimum.at(lo, part.cells, part.z[0])
        np.maximum.at(hi, part.cells, part.z[1])
        np.bitwise_or.at(levels, part.cells, part.mask)
        cells.append(part.cells)
        index.append(part.index + offset)
        offset += len(part.segments)
    segments = np.concatenate([part.segments for part in parts]) if parts else np.zeros((0, 2, 2))
    edges = Edges(
        a=segments[:, 0].reshape(-1, 2),
        b=segments[:, 1].reshape(-1, 2),
        z=np.array([part.z for part in parts for _ in part.segments], dtype=np.float64).reshape(-1, 2),
        levels=np.array([part.mask for part in parts for _ in part.segments], dtype=np.int64),
        cells=np.concatenate(cells) if cells else np.zeros(0, dtype=np.int64),
        index=np.concatenate(index) if index else np.zeros(0, dtype=np.int64),
    )
    shape = (height, width)
    return GridMap(
        occupied=occupied.reshape(shape),
        resolution=resolution,
        origin=(float(low[0]), float(low[1])),
        z=(lo.reshape(shape), hi.reshape(shape)),
        levels=levels.reshape(shape),
        edges=edges,
        clearance=clear,
    )


def _closer(clear: np.ndarray, occupied: np.ndarray, cells: np.ndarray, width: int) -> np.ndarray:
    """Clearance lowered to the Chebyshev distance from the bounding box of `cells`, at least 1 on free cells."""
    if not len(cells):
        return clear
    rows, cols = cells // width, cells % width
    y = np.arange(clear.shape[0])[:, None]
    x = np.arange(clear.shape[1])[None, :]
    dy = np.maximum(np.maximum(rows.min() - y, y - rows.max()), 0)
    dx = np.maximum(np.maximum(cols.min() - x, x - cols.max()), 0)
    out = np.minimum(clear, np.minimum(np.maximum(dx, dy), CLEARANCE_CAP).astype(np.uint8))
    out[(out == 0) & ~occupied] = 1
    return out


def _placed(segments: np.ndarray, pose: Pose2D) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return segments @ np.array([[c, s], [-s, c]]) + (pose[0], pose[1])


def _patch(array: wp.array, index: int, value: object) -> None:
    host = array.numpy()
    host[index] = value
    array.assign(host)


class BatchWorld:
    """Robots, static outlines, kinematic boxes and discs of one world, stepped and cast by flatsim's batched kernels with one env per robot."""

    def __init__(self, dt: float, dynamics: Dynamics = Dynamics.RIGID, device: str = 'cpu', resolution: float = 0.05) -> None:
        if dt <= 0:
            raise ValueError(f'dt must be positive, got {dt}')
        wp.init()
        self._dt = dt
        self._dynamics = dynamics
        self._device = str(wp.get_device(device))
        self._resolution = resolution
        self._levels: list[float] = []
        self._shapes: dict[str, _Shape] = {}
        self._bodies: dict[str, _Body] = {}
        self._parts: dict[str, _Cells] = {}
        self._moved: set[str] = set()
        self._freed = False
        self._clear: np.ndarray | None = None
        self._grid: GridMap | None = None
        self._maps = None
        self._boxes = None
        self._discs: Discs | None = None
        self._unplaced = False
        self._plan: _Plan | None = None
        self._bits_key: tuple[int, ...] | None = None
        self._state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._pose = wp.zeros(0, dtype=wp.vec3, device=self._device)
        self._twist = wp.zeros(0, dtype=wp.vec3, device=self._device)
        self._prev = wp.zeros(0, dtype=wp.vec3, device=self._device)
        self._setpoint = wp.zeros(0, dtype=wp.vec3, device=self._device)
        self.time = 0.0

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def dynamics(self) -> Dynamics:
        return self._dynamics

    @property
    def device(self) -> str:
        return self._device

    @property
    def names(self) -> tuple[str, ...]:
        return (*self._shapes, *self._bodies)

    def __contains__(self, name: str) -> bool:
        return name in self._shapes or name in self._bodies

    def set_levels(self, floors_z: Iterable[float]) -> None:
        """Floor heights that split z into levels, lowest first."""
        levels: list[float] = []
        for z in sorted(floors_z):
            if not levels or z - levels[-1] > _LEVEL_EPS:
                levels.append(z)
        if levels != self._levels:
            self._levels = levels
            self._grid = None
            self._boxes = None
            self._discs = None

    def level(self, z: float) -> int:
        """Index of the level whose slab contains z."""
        return max(0, bisect.bisect_right(self._levels, z + _LEVEL_EPS) - 1)

    def _floor(self, z: float) -> float:
        return self._levels[self.level(z)] if self._levels else 0.0

    def _span(self, z: tuple[float, float]) -> int:
        """Bitmask of the levels an extent rises more than GROUND_SLAB into, none for a ground slab."""
        if not self._levels:
            return 1
        ceilings = [*self._levels[1:], math.inf]
        return sum(1 << level for level, (floor, ceiling) in enumerate(zip(self._levels, ceilings, strict=True)) if z[1] > floor + GROUND_SLAB and z[0] < ceiling - GROUND_SLAB)

    def add_outline(self, name: str, rings: Sequence[Sequence[Point]], z: tuple[float, float]) -> None:
        """Static obstacle whose closed rings become two-sided walls in the grid."""
        self.remove(name)
        segments = [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for ring in rings for a, b in zip(ring, [*ring[1:], *ring[:1]], strict=True) if len(ring) > 1]
        self._shapes[name] = _Shape(z, segments=np.array(segments, dtype=np.float64).reshape(-1, 2, 2))
        self._moved.add(name)

    def add_box(self, name: str, size: Point, pose: Pose2D, z: tuple[float, float]) -> None:
        """Kinematic box of full extents `size`, centered on `pose`."""
        self.remove(name)
        self._shapes[name] = _Shape(z, half=(size[0] / 2.0, size[1] / 2.0), pose=(float(pose[0]), float(pose[1]), float(pose[2])))
        self._boxes = None

    def add_disc(self, name: str, radius: float, position: Point, z: tuple[float, float]) -> None:
        """Kinematic disc, the shape of a pedestrian, touching robots without pushing them."""
        self.remove(name)
        self._shapes[name] = _Shape(z, radius=float(radius), pose=(float(position[0]), float(position[1]), 0.0))
        self._discs = None

    def move(self, name: str, pose: Pose2D, velocity: Point = (0.0, 0.0), z: tuple[float, float] | None = None) -> None:
        """Place an entity and set the velocity a box or disc keeps until the next move."""
        shape = self._shapes[name]
        placed = (float(pose[0]), float(pose[1]), float(pose[2]))
        rezoned = z is not None and z != shape.z
        changed = placed != shape.pose or rezoned
        shape.pose = placed
        shape.velocity = (float(velocity[0]), float(velocity[1]))
        if z is not None:
            shape.z = z
        if shape.segments is not None:
            if changed:
                self._moved.add(name)
            return
        if not rezoned:
            self._unplaced = True
        elif shape.half is not None:
            self._boxes = None
        else:
            self._discs = None

    def remove(self, name: str) -> bool:
        shape = self._shapes.pop(name, None)
        if shape is not None:
            if shape.segments is not None:
                self._parts.pop(name, None)
                self._moved.discard(name)
                self._freed = True
            elif shape.half is not None:
                self._boxes = None
            else:
                self._discs = None
            return True
        if name in self._bodies:
            self._restructure(drop=name)
            return True
        return False

    def add_robot(
        self,
        name: str,
        pose: Pose2D,
        z: float,
        drive: DriveModel,
        footprint: Sequence[Point] | None = None,
        radius: float = 0.3,
        height: float = ROBOT_HEIGHT,
    ) -> None:
        """Robot body from the convex hull of `footprint`, a disc of `radius` without one, `height` tall above z."""
        self.remove(name)
        hull, reach = body_hull(footprint, radius)
        self._restructure(add=(name, _Body(drive=drive, radius=reach, height=height, z=z, hull=hull)))
        self.set_robot_pose(name, pose, z)

    def _restructure(self, add: tuple[str, _Body] | None = None, drop: str | None = None) -> None:
        """Rebuild the per-robot arrays after robots come or go, keeping every other robot's state."""
        names = list(self._bodies)
        pose, twist, prev, setpoint = (array.numpy() for array in (self._pose, self._twist, self._prev, self._setpoint))
        keep = [i for i, name in enumerate(names) if name != drop]
        if drop is not None:
            del self._bodies[drop]
        rows = [pose[keep], twist[keep], prev[keep], setpoint[keep]]
        if add is not None:
            self._bodies[add[0]] = add[1]
            rows = [np.concatenate([row, np.zeros((1, 3), dtype=np.float32)]) for row in rows]
        n = len(self._bodies)
        dev = self._device
        self._pose, self._twist, self._prev, self._setpoint = (wp.array(row.reshape(n, 3), dtype=wp.vec3, device=dev) for row in rows)
        self._command = wp.zeros(n, dtype=wp.vec3, device=dev)
        self._age = wp.zeros(n, dtype=float, device=dev)
        self._contact = wp.zeros(0, dtype=int, device=dev)
        self._map_of = wp.zeros(n, dtype=int, device=dev)
        self._drives = wp.array([drive_struct(body.drive) for body in self._bodies.values()], dtype=Drive, device=dev) if n else wp.zeros(0, dtype=Drive, device=dev)
        self._radii = wp.array([body.radius for body in self._bodies.values()], dtype=float, device=dev)
        self._hulls, self._hull_n = hull_arrays([body.hull for body in self._bodies.values()], dev)
        self._drive = drive_kernel(any(body.hull is not None for body in self._bodies.values()), True, False)
        self._index = {name: i for i, name in enumerate(self._bodies)}
        self._discs = None
        self._plan = None
        self._state = None

    def set_robot_pose(self, name: str, pose: Pose2D, z: float) -> None:
        """Teleport a robot to rest."""
        i = self._index[name]
        body = self._bodies[name]
        zero = (0.0, 0.0, 0.0)
        _patch(self._pose, i, (float(pose[0]), float(pose[1]), float(pose[2])))
        for array in (self._twist, self._prev, self._setpoint):
            _patch(array, i, zero)
        body.command = zero
        body.command_time = _NEVER
        if body.z != z:
            body.z = z
            self._discs = None
        self._state = None

    def command(self, name: str, twist: Twist2D) -> None:
        """Body-frame velocity target, held for the drive timeout of world time."""
        if not all(math.isfinite(v) for v in twist):
            return
        body = self._bodies[name]
        body.command = (float(twist[0]), float(twist[1]), float(twist[2]))
        body.command_time = self.time

    def _robot_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._state is None:
            self._state = (self._pose.numpy().copy(), self._twist.numpy().copy(), self._prev.numpy().copy())
        return self._state

    def robot_state(self, name: str) -> RobotState:
        i = self._index[name]
        pose, twist, prev = self._robot_rows()
        vx, vy, wz = (float(v) for v in twist[i])
        ax = (vx - float(prev[i][0])) / self._dt - wz * vy
        ay = (vy - float(prev[i][1])) / self._dt + wz * vx
        return RobotState(float(pose[i][0]), float(pose[i][1]), self._bodies[name].z, float(pose[i][2]), vx, vy, wz, ax, ay)

    def _sync(self) -> None:
        """Upload whatever changed on the host: the outline grid, boxes, discs and robot disc slots."""
        dev = self._device
        if self._grid is not None and (self._moved or self._freed):
            low = np.asarray(self._grid.origin)
            height, width = self._grid.occupied.shape
            fresh = []
            for name in self._moved:
                shape = self._shapes[name]
                assert shape.segments is not None
                part = _cells(_placed(shape.segments, shape.pose), shape.z, self._span(shape.z), low, width, height, self._resolution)
                if part is None:
                    self._grid = None
                    break
                self._parts[name] = part
                fresh.append(part.cells)
            if self._grid is not None:
                grid = _compose(list(self._parts.values()), low, width, height, self._resolution, None)
                if self._freed:
                    self._grid = grid
                    self._maps, (clear,) = _pack_maps([grid], 0.0, dev)
                    self._clear = clear.reshape(height, width)
                else:
                    assert self._clear is not None
                    clear = _closer(self._clear, grid.occupied, np.concatenate(fresh), width)
                    self._grid = attrs.evolve(grid, clearance=clear)
                    self._maps, _ = _pack_maps([self._grid], 0.0, dev)
                    self._clear = clear
        self._moved.clear()
        self._freed = False
        if self._grid is None:
            placed = {name: _placed(shape.segments, shape.pose) for name, shape in self._shapes.items() if shape.segments is not None}
            low, width, height = _frame(np.concatenate(list(placed.values())) if placed else np.zeros((0, 2, 2)), self._resolution)
            self._parts = {}
            for name, segments in placed.items():
                shape = self._shapes[name]
                part = _cells(segments, shape.z, self._span(shape.z), low, width, height, self._resolution)
                assert part is not None
                self._parts[name] = part
            self._grid = _compose(list(self._parts.values()), low, width, height, self._resolution, None)
            self._maps, (clear,) = _pack_maps([self._grid], 0.0, dev)
            self._clear = clear.reshape(height, width)
        if self._boxes is None:
            boxes = [shape for shape in self._shapes.values() if shape.half is not None]
            self._box_rows = boxes
            self._boxes = box_struct(
                np.array([shape.pose[:2] for shape in boxes]).reshape(-1, 2),
                np.array([shape.pose[2] for shape in boxes]),
                np.array([shape.half for shape in boxes]).reshape(-1, 2),
                np.array([shape.z for shape in boxes]).reshape(-1, 2),
                dev,
                np.array([self._span(shape.z) for shape in boxes], dtype=np.int32),
                np.array([shape.velocity for shape in boxes]).reshape(-1, 2),
            )
        if self._discs is None:
            self._discs = self._pack_discs()
        if self._unplaced:
            self._place(self._boxes, self._discs)
            self._unplaced = False
        key = tuple(1 << self.level(body.z) for body in self._bodies.values())
        if key != self._bits_key:
            self._bits_key = key
            self._bits = wp.array(np.array(key or (1,), dtype=np.int32), dtype=int, device=dev)
        if len(self._bodies):
            wp.launch(_robot_discs, dim=(len(self._bodies), len(self._bodies)), inputs=[self._pose, self._first_robot, self._discs], device=dev)

    def _place(self, boxes: Boxes, discs: Discs) -> None:
        """Write the host poses and velocities of boxes and discs into their packed arrays."""
        if self._box_rows:
            pose = np.array([shape.pose for shape in self._box_rows])
            boxes.center.assign(pose[:, :2].astype(np.float32))
            boxes.axis.assign(np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], axis=1).astype(np.float32))
            boxes.velocity.assign(np.array([shape.velocity for shape in self._box_rows], dtype=np.float32))
        if self._disc_rows:
            discs.pos.assign(self._disc_column([shape.pose[:2] for shape in self._disc_rows], discs.per_env))
            discs.vel.assign(self._disc_column([shape.velocity for shape in self._disc_rows], discs.per_env))

    def _disc_column(self, values: list[tuple[float, ...]], per_env: int) -> np.ndarray:
        out = np.zeros((max(1, len(self._bodies)), per_env, 2), dtype=np.float32)
        out[:, : len(values)] = values
        return out.reshape(-1, 2)

    def _pack_discs(self) -> Discs:
        world = [shape for shape in self._shapes.values() if shape.half is None and shape.segments is None]
        self._disc_rows = world
        bodies = list(self._bodies.values())
        n = max(1, len(bodies))
        per_env = max(1, len(world) + len(bodies))
        self._first_robot = len(world)
        pos = np.zeros((n, per_env, 2), dtype=np.float32)
        vel = np.zeros((n, per_env, 2), dtype=np.float32)
        radius = np.zeros((n, per_env), dtype=np.float32)
        ped = np.zeros((n, per_env), dtype=np.int32)
        z = np.zeros((n, per_env, 2), dtype=np.float32)
        mask = np.zeros((n, per_env), dtype=np.int32)
        for k, shape in enumerate(world):
            pos[:, k] = shape.pose[:2]
            vel[:, k] = shape.velocity
            radius[:, k] = shape.radius
            ped[:, k] = 1
            z[:, k] = shape.z
            mask[:, k] = self._span(shape.z)
        for j, body in enumerate(bodies):
            radius[:, len(world) + j] = body.radius
            radius[j, len(world) + j] = 0.0
            z[:, len(world) + j] = (body.z, body.z + body.height)
            mask[:, len(world) + j] = 1 << self.level(body.z)
        dev = self._device
        discs = Discs()
        discs.per_env = per_env
        discs.pos = wp.array(pos.reshape(-1, 2), dtype=wp.vec2, device=dev)
        discs.vel = wp.array(vel.reshape(-1, 2), dtype=wp.vec2, device=dev)
        discs.goal = wp.zeros(n * per_env, dtype=wp.vec2, device=dev)
        discs.speed = wp.zeros(n * per_env, dtype=float, device=dev)
        discs.radius = wp.array(radius.ravel(), dtype=float, device=dev)
        discs.ped = wp.array(ped.ravel(), dtype=int, device=dev)
        discs.lo = wp.array(z[..., 0].ravel(), dtype=float, device=dev)
        discs.hi = wp.array(z[..., 1].ravel(), dtype=float, device=dev)
        discs.mask = wp.array(mask.ravel(), dtype=int, device=dev)
        return discs

    def advance(self, to: float) -> int:
        """Take every whole dt step that fits before world time `to`, returns the step count, a clock that ran backwards rebases."""
        start = self.time
        if to < start:
            self.time = to
            return 0
        steps = int((to - start) / self._dt + _STEP_EPS)
        if steps and self._bodies:
            self._sync()
            bodies = list(self._bodies.values())
            self._command.assign(np.array([body.command for body in bodies], dtype=np.float32))
            self._age.assign(np.array([start - body.command_time for body in bodies], dtype=np.float32))
            n = len(bodies)
            rigid = int(self._dynamics is Dynamics.RIGID)
            boxes = any(shape.velocity != (0.0, 0.0) for shape in self._box_rows)
            discs = any(shape.velocity != (0.0, 0.0) for shape in self._disc_rows)
            for _ in range(steps):
                wp.copy(self._prev, self._twist)
                wp.launch(
                    self._drive,
                    dim=n,
                    inputs=[self._drives, self._dt, rigid, self._radii, self._hulls, self._hull_n, self._maps, self._discs, self._boxes, self._bits, self._map_of, self._command, self._age, self._setpoint, self._twist, self._pose, self._contact],
                    device=self._device,
                )
                if n > 1:
                    wp.launch(_robot_discs, dim=(n, n), inputs=[self._pose, self._first_robot, self._discs], device=self._device)
                if boxes:
                    wp.launch(_drift_boxes, dim=len(self._box_rows), inputs=[self._boxes, self._dt], device=self._device)
                if discs:
                    wp.launch(_drift_discs, dim=(n, len(self._disc_rows)), inputs=[self._discs, self._dt], device=self._device)
            self._state = None
        self._drift(steps * self._dt)
        self.time = start + steps * self._dt
        if abs(to - self.time) < _STEP_EPS * self._dt:
            self.time = to
        return steps

    def _drift(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        for shape in self._shapes.values():
            if shape.segments is None and shape.velocity != (0.0, 0.0):
                x, y, yaw = shape.pose
                shape.pose = (x + shape.velocity[0] * seconds, y + shape.velocity[1] * seconds, yaw)
                self._unplaced = True

    def _ray_plan(self, requests: Sequence[tuple[str, ScanSpec, np.ndarray, np.ndarray]]) -> _Plan:
        keys = tuple((name, spec, id(beam), id(slope)) for name, spec, beam, slope in requests)
        arrays = tuple(array for _, _, beam, slope in requests for array in (beam, slope))
        if self._plan is not None and self._plan.keys == keys and all(a is b for a, b in zip(self._plan.arrays, arrays, strict=True)):
            return self._plan
        env, mount, height, slopes, reach, shapes = [], [], [], [], [], []
        for name, spec, beam, slope in requests:
            beams, rise = np.broadcast_arrays(np.asarray(beam), np.asarray(slope, dtype=np.float64))
            shapes.append(beams.shape)
            count = beams.size
            env.append(np.full(count, self._index[name], dtype=np.int32))
            angle = spec.mount[2] + spec.angle_min + spec.angle_increment * beams.ravel().astype(np.float64)
            mount.append(np.stack([np.full(count, spec.mount[0]), np.full(count, spec.mount[1]), angle], axis=1))
            height.append(np.full(count, spec.height))
            slopes.append(rise.ravel())
            reach.append(np.full(count, spec.range_max))
        dev = self._device
        total = int(sum(len(e) for e in env))

        def join(parts: list[np.ndarray], dtype: type, width: int = 0) -> np.ndarray:
            if not parts:
                return np.zeros((0, width) if width else 0, dtype=dtype)
            return np.concatenate(parts).astype(dtype)

        self._plan = _Plan(
            keys=keys,
            arrays=arrays,
            shapes=tuple(shapes),
            env=wp.array(join(env, np.int32), dtype=int, device=dev),
            mount=wp.array(join(mount, np.float32, 3), dtype=wp.vec3, device=dev),
            height=wp.array(join(height, np.float32), dtype=float, device=dev),
            slope=wp.array(join(slopes, np.float32), dtype=float, device=dev),
            reach=wp.array(join(reach, np.float32), dtype=float, device=dev),
            out=wp.zeros(total, dtype=float, device=dev),
        )
        return self._plan

    def first_many(self, requests: Sequence[tuple[str, ScanSpec, np.ndarray, np.ndarray]]) -> list[np.ndarray]:
        """Horizontal distance to the first hit of each ray of every (robot, fan, beam per ray, rise per meter per ray)."""
        if not requests:
            return []
        self._sync()
        plan = self._ray_plan(requests)
        bodies = list(self._bodies.values())
        dev = self._device
        base_z = wp.array(np.array([body.z for body in bodies], dtype=np.float32), dtype=float, device=dev)
        floor_z = wp.array(np.array([self._floor(body.z) for body in bodies], dtype=np.float32), dtype=float, device=dev)
        top = max([shape.z[1] for shape in self._shapes.values()] + [body.z + body.height for body in bodies])
        wp.launch(_rays, dim=plan.out.shape[0], inputs=[self._maps, self._discs, self._boxes, self._bits, self._pose, base_z, floor_z, plan.env, plan.mount, plan.height, plan.slope, plan.reach, float(top), plan.out], device=dev)
        flat = plan.out.numpy().astype(np.float64)
        out, start = [], 0
        for shape in plan.shapes:
            size = int(np.prod(shape))
            out.append(flat[start : start + size].reshape(shape))
            start += size
        return out

    def scan(self, name: str, spec: ScanSpec) -> np.ndarray:
        """Ranges of one fan from robot `name`, inf where nothing spans the sensor height within range_max."""
        beams = np.arange(spec.beams)
        return self.first_many([(name, spec, beams, np.zeros(1))])[0].astype(np.float32)

    def contacts(self, name: str) -> list[Touch]:
        """Entities and peers robot `name` touches, each with one contact point and the unit normal out of the robot."""
        self._sync()
        i = self._index[name]
        pose, _, _ = self._robot_rows()
        p = np.array(pose[i][:2], dtype=np.float64)
        body = self._bodies[name]
        r = body.radius
        margin = _CONTACT_MARGIN if self._dynamics is Dynamics.RIGID else 0.0
        reach = r + margin
        level = self.level(body.z)
        bit = 1 << level
        if body.hull is not None:
            c, s = math.cos(float(pose[i][2])), math.sin(float(pose[i][2]))
            me, mine = p + body.hull @ np.array([[c, s], [-s, c]]), 0.0
        else:
            me, mine = p[None, :], r
        nearest: dict[str, tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}

        def consider(owner: str, corners: np.ndarray, radius: float = 0.0) -> None:
            gap, a, b, normal = _closest(me, mine, corners, radius)
            if gap <= margin and (owner not in nearest or gap < nearest[owner][0]):
                nearest[owner] = (gap, a, b, normal)

        grid = self._grid
        if grid is not None:
            res = grid.resolution
            origin = np.asarray(grid.origin)
            width = grid.occupied.shape[1]
            lo = np.floor((p - reach - origin) / res).astype(int)
            hi = np.floor((p + reach - origin) / res).astype(int)
            for owner, part in self._parts.items():
                if not part.mask & bit:
                    continue
                rows, cols = part.cells // width, part.cells % width
                near = np.unique(part.cells[(cols >= lo[0]) & (cols <= hi[0]) & (rows >= lo[1]) & (rows <= hi[1])])
                for cell in near:
                    corner = origin + np.array([cell % width, cell // width]) * res
                    consider(owner, corner + np.array([[0.0, 0.0], [res, 0.0], [res, res], [0.0, res]]))
        for other, shape in self._shapes.items():
            if shape.segments is not None or not self._span(shape.z) & bit:
                continue
            center = np.array(shape.pose[:2])
            if shape.half is not None:
                c, s = math.cos(shape.pose[2]), math.sin(shape.pose[2])
                hx, hy = shape.half
                consider(other, center + np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ np.array([[c, s], [-s, c]]))
            else:
                consider(other, center[None, :], shape.radius)
        for other, j in self._index.items():
            if other != name and self.level(self._bodies[other].z) == level:
                consider(other, np.array(pose[j][:2], dtype=np.float64)[None, :], self._bodies[other].radius)
        touches: list[Touch] = []
        for owner, (_, a, b, normal) in sorted(nearest.items()):
            if not normal.any():
                normal = np.array([1.0, 0.0])
            point = (a + b) / 2.0
            touches.append((owner, (float(point[0]), float(point[1])), (float(normal[0]), float(normal[1]))))
        return touches
