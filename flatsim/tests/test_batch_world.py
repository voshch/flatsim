"""The batched core behind the World API against Box2D on the same scenes."""

from __future__ import annotations

import math
import typing

import attrs
import numpy as np
import pytest

from flatsim.batch_world import BatchWorld
from flatsim.drive import Axis, DriveModel
from flatsim.params import Dynamics, Physics
from flatsim.physics import make_world
from flatsim.world import ScanSpec

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from flatsim.physics import World

    Scene = Callable[[World], np.ndarray]

DT = 1.0 / 30.0
RES = 0.05
DRIVE = DriveModel(linear=Axis(-1.0, 1.0, 2.0), lateral=Axis(-0.5, 0.5, 2.0), angular=Axis(-2.0, 2.0, 4.0), lag=0.1, traction=3.0)
STIFF = DriveModel(linear=Axis(-1.0, 1.0), lateral=Axis(0.0, 0.0), angular=Axis(-2.0, 2.0))
SHORT = attrs.evolve(STIFF, timeout=0.5)
FAN = ScanSpec(mount=(0.1, 0.0, 0.0), angle_min=-math.pi, angle_increment=2 * math.pi / 360, beams=360, range_min=0.05, range_max=10.0, height=0.3)
SLOPES = (0.0, 0.2, -0.05, -0.3)
CART = [(0.3, 0.2), (-0.3, 0.2), (-0.3, -0.2), (0.3, -0.2)]


def _both(scene: Scene, dynamics: Dynamics = Dynamics.RIGID) -> tuple[np.ndarray, np.ndarray]:
    return scene(make_world(DT, dynamics, Physics.BOX2D)), scene(make_world(DT, dynamics, Physics.BATCH))


def _wall(world: World, name: str, start: tuple[float, float], end: tuple[float, float], z: tuple[float, float] = (0.0, 2.5)) -> None:
    (x0, y0), (x1, y1) = start, end
    length = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / length * 0.05, (x1 - x0) / length * 0.05
    world.add_outline(name, [[(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]], z)


def _drive(world: World, plan: list[tuple[float, dict[str, tuple[float, float, float]]]], every: bool = True) -> np.ndarray:
    """Hold each command set for its seconds (sent once with `every` false), recording every robot's pose and twist each step."""
    out = []
    for seconds, commands in plan:
        for k in range(round(seconds / DT)):
            for name, twist in commands.items():
                if every or k == 0:
                    world.command(name, twist)
            world.advance(world.time + DT)
            for name in commands:
                state = world.robot_state(name)
                out.append([state.x, state.y, state.yaw, state.vx, state.vy, state.wz, state.ax, state.ay])
    return np.array(out)


def _fans(world: World, names: list[str]) -> list[np.ndarray]:
    return [hit for name in names for hit in world.first_many([(name, FAN, np.arange(FAN.beams), np.array(slope)) for slope in SLOPES])]


def _clutter(world: World) -> None:
    world.add_box('crate', (0.5, 0.8), (2.5, -1.0, 0.4), (0.0, 0.6))
    world.add_box('sign', (0.3, 1.0), (-2.5, -1.5, 0.0), (1.0, 2.0))
    world.add_disc('ped', 0.3, (-1.0, -1.5), (0.0, 1.8))
    world.add_disc('slab', 0.4, (1.0, 1.5), (-0.04, 0.01))


def test_make_world_builds_the_batched_engine():
    assert isinstance(make_world(DT, Dynamics.RIGID, Physics.BATCH), BatchWorld)


@pytest.mark.parametrize('dynamics', [Dynamics.RIGID, Dynamics.KINEMATIC])
def test_free_drive_follows_the_drive_model_like_box2d(dynamics: Dynamics):
    def scene(world: World) -> np.ndarray:
        world.add_robot('robot', (1.0, -2.0, 0.3), 0.0, DRIVE, radius=0.25)
        return _drive(world, [(1.5, {'robot': (1.0, 0.3, 0.8)}), (1.0, {'robot': (-0.5, -0.4, -2.0)}), (1.0, {'robot': (0.0, 0.0, 0.0)})])

    box2d, batch = _both(scene, dynamics)
    assert np.abs(batch[:, :3] - box2d[:, :3]).max() < 1e-3
    assert np.abs(batch[:, 3:6] - box2d[:, 3:6]).max() < 1e-3
    assert np.abs(batch[:, 6:] - box2d[:, 6:]).max() < 0.05


def test_command_times_out_like_box2d():
    def scene(world: World) -> np.ndarray:
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, SHORT, radius=0.25)
        return _drive(world, [(1.5, {'robot': (0.8, 0.0, 1.0)})], every=False)

    box2d, batch = _both(scene)
    assert np.abs(box2d[-1, 3:6]).max() == 0.0
    assert np.abs(batch[:, :6] - box2d[:, :6]).max() < 1e-4


def test_head_on_wall_stops_the_robot_within_a_cell_of_box2d():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'wall', (2.5, -3.0), (2.5, 3.0))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert np.abs(batch[:, :2] - box2d[:, :2]).max() < RES + 0.01
    assert abs(batch[-1, 3]) < 1e-6
    assert abs(batch[-1, 2]) < 1e-6


def test_oblique_wall_slides_the_robot_like_box2d():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'wall', (2.0, -5.0), (2.0, 5.0))
        world.add_robot('robot', (0.5, 0.0, math.radians(30.0)), 0.0, STIFF, radius=0.2)
        return _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert box2d[-1, 1] > 1.0
    assert np.abs(batch[:, :2] - box2d[:, :2]).max() < 2 * RES
    assert np.abs(batch[:, 2] - box2d[:, 2]).max() < 1e-4


def test_tilted_wall_slides_the_robot_along_it_like_box2d():
    def scene(world: World) -> np.ndarray:
        c, s = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
        _wall(world, 'wall', (2.0 - 3.0 * c, -3.0 * s), (2.0 + 3.0 * c, 3.0 * s))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert box2d[-1, 1] > 0.8
    assert np.abs(batch[:, :2] - box2d[:, :2]).max() < 2 * RES


def test_rotated_box_slides_the_robot_along_its_face_like_box2d():
    def scene(world: World) -> np.ndarray:
        world.add_box('crate', (0.4, 3.0), (2.0, 0.0, math.radians(-30.0)), (0.0, 0.6))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert box2d[-1, 1] > 0.5
    assert np.abs(batch[:, :2] - box2d[:, :2]).max() < 0.02


def test_footprint_hull_meets_a_wall_like_box2d():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'wall', (2.0, -5.0), (2.0, 5.0))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, footprint=CART, radius=0.2)
        return _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert box2d[-1, 0] > 1.6
    assert abs(batch[-1, 0] - box2d[-1, 0]) < RES + 0.01


def test_footprint_hull_fits_a_corridor_narrower_than_its_circumcircle():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'south', (1.0, -0.325), (4.0, -0.325))
        _wall(world, 'north', (1.0, 0.325), (4.0, 0.325))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, footprint=CART, radius=0.2)
        return _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert box2d[-1, 0] > 3.5
    assert batch[-1, 0] > 3.5
    assert np.abs(batch[:, 1]).max() < 0.02


def test_footprint_hull_turning_beside_a_wall_never_enters_it():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    _wall(world, 'wall', (-3.0, 0.28), (3.0, 0.28))
    world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, footprint=CART, radius=0.2)
    poses = _drive(world, [(2.0, {'robot': (0.0, 0.0, 1.0)})])
    for x, y, yaw in poses[:, :3]:
        c, s = math.cos(yaw), math.sin(yaw)
        assert max(y + s * px + c * py for px, py in CART) < 0.23 + 1e-6


def test_footprint_hull_contacts_name_the_touching_shapes_like_box2d():
    poses = {'a': (-2.5 + 0.15 + 0.3 - 0.01, -1.5, 0.0), 'c': (0.0, 2.95 - 0.2 + 0.01, 0.0)}

    def scene(world: World) -> list[list[str]]:
        _clutter(world)
        _wall(world, 'north', (-4.0, 3.0), (4.0, 3.0))
        for name, pose in poses.items():
            world.add_robot(name, pose, 0.0, STIFF, footprint=CART, radius=0.2)
        return [[other for other, _, _ in world.contacts(name)] for name in poses]

    box2d, batch = scene(make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)), scene(make_world(DT, Dynamics.KINEMATIC, Physics.BATCH))
    assert box2d == [['sign'], ['north']]
    assert batch == box2d


def test_box_stops_the_robot_like_box2d():
    def scene(world: World) -> np.ndarray:
        world.add_box('crate', (0.4, 2.0), (2.0, 0.0, 0.0), (0.0, 0.6))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene)
    assert abs(batch[-1, 0] - box2d[-1, 0]) < 0.01
    assert batch[-1, 0] < 1.6


@pytest.mark.parametrize('footprint', [None, CART])
def test_moving_box_pushes_a_parked_robot_like_box2d(footprint: list[tuple[float, float]] | None):
    def scene(world: World) -> np.ndarray:
        world.add_box('crate', (0.4, 1.0), (-1.0, 0.0, 0.0), (0.0, 0.6))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, footprint=footprint, radius=0.25)
        out = []
        for k in range(90):
            world.move('crate', (-1.0 + 0.5 * k * DT, 0.0, 0.0), velocity=(0.5, 0.0))
            out.append(_drive(world, [(DT, {'robot': (0.0, 0.0, 0.0)})])[0])
        return np.array(out)

    box2d, batch = _both(scene)
    assert box2d[-1, 0] > 0.5
    assert np.abs(batch[:, 0] - box2d[:, 0]).max() < 0.03
    assert np.abs(batch[:, 1:3]).max() < 1e-6
    assert batch[-1, 3] == pytest.approx(0.5, abs=0.05)


def test_box_moving_through_one_long_advance_pushes_the_robot_like_box2d():
    def scene(world: World) -> np.ndarray:
        world.add_box('crate', (0.4, 1.0), (-1.0, 0.0, 0.0), (0.0, 0.6))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
        world.move('crate', (-1.0, 0.0, 0.0), velocity=(0.5, 0.0))
        world.advance(world.time + 3.0)
        state = world.robot_state('robot')
        return np.array([state.x, state.y])

    box2d, batch = _both(scene)
    assert box2d[0] > 0.5
    assert batch == pytest.approx(box2d, abs=0.03)


def test_box_moved_onto_the_robot_pushes_it_out_past_a_ped():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    world.add_box('crate', (0.4, 1.0), (3.0, 0.0, 0.0), (0.0, 0.6))
    world.add_disc('ped', 0.3, (3.0, 2.0), (0.0, 1.8))
    world.move('crate', (-0.3, 0.0, 0.0))
    world.move('ped', (0.2, 0.0, 0.0))
    _drive(world, [(DT, {'robot': (0.0, 0.0, 0.0)})])
    state = world.robot_state('robot')
    assert (state.x, state.y) == pytest.approx((0.15, 0.0), abs=0.005)


def test_box_moved_onto_the_robot_leaves_its_twist_at_rest():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    world.add_box('crate', (0.4, 1.0), (3.0, 0.0, 0.0), (0.0, 0.6))
    world.move('crate', (-0.3, 0.0, 0.0))
    _drive(world, [(DT, {'robot': (0.0, 0.0, 0.0)})])
    state = world.robot_state('robot')
    assert state.x > 0.1
    assert (state.vx, state.vy, state.wz) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


@pytest.mark.parametrize('dynamics', [Dynamics.RIGID, Dynamics.KINEMATIC])
def test_walking_disc_never_moves_the_robot(dynamics: Dynamics):
    def scene(world: World) -> np.ndarray:
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.3)
        world.add_disc('ped', 0.3, (-2.0, 0.0), (0.0, 1.8))
        world.move('ped', (-2.0, 0.0, 0.0), velocity=(1.0, 0.0))
        return _drive(world, [(4.0, {'robot': (0.0, 0.0, 0.0)})])

    _, batch = _both(scene, dynamics)
    assert np.abs(batch[:, :6]).max() == 0.0


def test_kinematic_robot_passes_walls_like_box2d():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'wall', (2.0, -3.0), (2.0, 3.0))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])

    box2d, batch = _both(scene, Dynamics.KINEMATIC)
    assert np.abs(batch[:, :3] - box2d[:, :3]).max() < 1e-3


def test_parked_peer_blocks_a_robot_without_overlap():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_robot('pusher', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    world.add_robot('parked', (1.0, 0.05, 0.0), 0.0, STIFF, radius=0.25)
    _drive(world, [(3.0, {'pusher': (0.8, 0.0, 0.0), 'parked': (0.0, 0.0, 0.0)})])
    pusher, parked = world.robot_state('pusher'), world.robot_state('parked')
    assert (parked.x, parked.y) == pytest.approx((1.0, 0.05))
    assert math.hypot(parked.x - pusher.x, parked.y - pusher.y) >= 0.5
    assert pusher.x > 0.45


def test_shapes_and_peers_cast_like_box2d():
    poses = {'a': (0.0, 0.0, 0.2), 'b': (1.4, 0.3, 1.0), 'c': (-1.5, 1.0, -2.0), 'd': (0.3, -0.42, 0.0)}

    def scene(world: World) -> np.ndarray:
        _clutter(world)
        world.move('ped', (-1.0, -1.5, 0.0), velocity=(0.3, 0.2))
        for name, pose in poses.items():
            world.add_robot(name, pose, 0.0, STIFF, radius=0.25, height=0.8)
        world.advance(0.5)
        return np.stack(_fans(world, list(poses)))

    box2d, batch = _both(scene, Dynamics.KINEMATIC)
    finite = ~np.isinf(box2d)
    assert finite.sum() > 1000
    assert np.array_equal(finite, ~np.isinf(batch))
    assert np.abs(box2d[finite] - batch[finite]).max() < 5e-4


def test_walls_cast_exactly_like_box2d_at_grazing_angles():
    def scene(world: World) -> np.ndarray:
        _wall(world, 'north', (-4.0, 3.0), (4.0, 3.0))
        _wall(world, 'south', (-4.0, -3.0), (4.0, -3.0), (0.0, 0.5))
        _wall(world, 'east', (4.0, -3.0), (4.0, 3.0))
        _wall(world, 'west', (-4.0, -3.0), (-4.0, 3.0))
        _wall(world, 'tilted', (-3.0, 1.0), (1.0, 2.6))
        _wall(world, 'steep', (2.0, -2.5), (2.7, 1.5), (0.2, 1.2))
        world.add_robot('a', (0.3, -0.2, 0.4), 0.0, STIFF, radius=0.25)
        world.add_robot('b', (-2.0, 0.9, 0.38), 0.0, STIFF, radius=0.25)
        return np.stack(_fans(world, ['a', 'b']))

    box2d, batch = _both(scene)
    assert np.array_equal(np.isinf(box2d), np.isinf(batch))
    finite = ~np.isinf(box2d)
    assert np.abs(box2d[finite] - batch[finite]).max() < 1e-3


def test_floor_follows_the_robot_level():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.set_levels([0.0, 3.0])
    world.add_robot('up', (0.0, 0.0, 0.0), 3.0, STIFF, radius=0.25)
    down = world.first_many([('up', FAN, np.array([0, 90]), np.array(-0.3))])[0]
    assert np.allclose(down, FAN.height / 0.3, atol=1e-5)


def test_contacts_name_the_touching_shapes_like_box2d():
    poses = {'a': (-2.5 + 0.15 + 0.25 - 0.01, -1.5, 0.0), 'b': (-1.0, -1.5 + 0.3 + 0.25 - 0.01, 0.5), 'c': (0.0, 2.95 - 0.25 + 0.01, 0.0), 'd': (0.0, 2.95 - 0.25 + 0.01 - 0.49, 0.0)}

    def scene(world: World) -> list[list[str]]:
        _clutter(world)
        _wall(world, 'north', (-4.0, 3.0), (4.0, 3.0))
        for name, pose in poses.items():
            world.add_robot(name, pose, 0.0, STIFF, radius=0.25)
        return [[other for other, _, _ in world.contacts(name)] for name in poses]

    box2d, batch = scene(make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)), scene(make_world(DT, Dynamics.KINEMATIC, Physics.BATCH))
    assert box2d == [['sign'], ['ped'], ['d', 'north'], ['c']]
    assert batch == box2d


def test_touch_normal_points_out_of_the_robot():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_box('crate', (0.4, 2.0), (1.0, 0.0, 0.0), (0.0, 0.6))
    world.add_robot('robot', (1.0 - 0.2 - 0.25, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    [(owner, point, normal)] = world.contacts('robot')
    assert owner == 'crate'
    assert np.allclose(normal, (1.0, 0.0))
    assert np.allclose(point, (0.8, 0.0), atol=1e-6)


def test_removing_a_robot_keeps_the_others_moving():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_robot('keep', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    world.add_robot('drop', (3.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    _drive(world, [(1.0, {'keep': (0.5, 0.0, 0.0), 'drop': (0.5, 0.0, 0.0)})])
    before = world.robot_state('keep')
    assert world.remove('drop')
    assert 'drop' not in world
    world.add_robot('late', (-3.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    after = world.robot_state('keep')
    assert (after.x, after.vx) == (before.x, before.vx)
    _drive(world, [(1.0, {'keep': (0.5, 0.0, 0.0)})])
    assert world.robot_state('keep').x == pytest.approx(before.x + 0.5, abs=1e-3)
    assert world.robot_state('late').x == -3.0


def test_moved_box_blocks_at_its_new_pose():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_box('crate', (0.4, 2.0), (5.0, 0.0, 0.0), (0.0, 0.6))
    world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.25)
    world.move('crate', (1.5, 0.0, 0.0))
    _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])
    assert world.robot_state('robot').x < 1.5 - 0.2 - 0.25 + 1e-6
    x = world.robot_state('robot').x
    assert world.first_many([('robot', attrs.evolve(FAN, mount=(0.0, 0.0, 0.0)), np.array([180]), np.array(0.0))])[0][0] == pytest.approx(1.3 - x, abs=1e-4)


def test_levels_and_floor_crossings_like_box2d():
    def scene(world: World) -> np.ndarray:
        world.set_levels([0.0, 3.0])
        _wall(world, 'ground', (1.5, -3.0), (1.5, 3.0), (0.0, 2.5))
        _wall(world, 'upper', (3.0, -3.0), (3.0, 3.0), (3.0, 5.5))
        world.add_robot('robot', (0.0, 0.0, 0.0), 3.0, STIFF, radius=0.2)
        first = _drive(world, [(4.0, {'robot': (1.0, 0.0, 0.0)})])
        world.set_robot_pose('robot', (0.0, 0.5, 0.0), 0.0)
        return np.vstack([first, _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])])

    box2d, batch = _both(scene)
    assert np.abs(batch[:, :2] - box2d[:, :2]).max() < RES + 0.01


def test_outline_moved_to_another_level_stops_robots_only_there():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.set_levels([0.0, 3.0])
    world.add_outline('wall', [[(1.0, -3.0), (1.0, 3.0)]], (0.0, 2.5))
    world.add_robot('ground', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
    world.add_robot('upper', (0.0, 0.0, 0.0), 3.0, STIFF, radius=0.2)
    world.advance(DT)
    world.move('wall', (0.0, 0.0, 0.0), z=(3.0, 5.5))
    _drive(world, [(2.0, {'ground': (1.0, 0.0, 0.0), 'upper': (1.0, 0.0, 0.0)})])
    assert world.robot_state('upper').x == pytest.approx(0.8, abs=RES + 0.01)
    assert world.robot_state('ground').x == pytest.approx(2.0, abs=0.05)


def test_moved_outline_stands_at_its_new_pose():
    world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
    world.add_outline('wall', [[(1.0, -3.0), (1.0, 3.0)]], (0.0, 2.5))
    world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
    world.move('wall', (2.0, 0.0, 0.0))
    ahead = attrs.evolve(FAN, mount=(0.0, 0.0, 0.0))
    assert world.first_many([('robot', ahead, np.array([180]), np.array(0.0))])[0][0] == pytest.approx(3.0, abs=RES)


def test_sliding_door_outline_casts_and_blocks_like_a_world_built_at_its_pose():
    door = [[(0.0, -0.6), (0.1, -0.6), (0.1, 0.6), (0.0, 0.6)]]
    ahead = attrs.evolve(FAN, mount=(0.0, 0.0, 0.0))

    def build(at: float) -> World:
        world = make_world(DT, Dynamics.RIGID, Physics.BATCH)
        _wall(world, 'north', (-3.0, 2.0), (6.0, 2.0))
        _wall(world, 'south', (-3.0, -2.0), (6.0, -2.0))
        world.add_outline('door', door, (0.0, 2.5))
        world.move('door', (at, 0.0, 0.0))
        world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return world

    world = build(5.0)
    for k in range(60):
        world.move('door', (5.0 - 0.05 * k, 0.0, 0.0))
        world.advance(world.time + DT)
    fresh = build(5.0 - 0.05 * 59)
    beams = np.arange(0, 360, 5)
    moved, rebuilt = (w.first_many([('robot', ahead, beams, np.array(0.0))])[0] for w in (world, fresh))
    assert moved == pytest.approx(rebuilt, abs=1e-5)
    blocked = _drive(world, [(3.0, {'robot': (1.0, 0.0, 0.0)})])
    assert blocked[-1, 0] == pytest.approx(_drive(fresh, [(3.0, {'robot': (1.0, 0.0, 0.0)})])[-1, 0], abs=1e-5)
    assert blocked[-1, 0] < 2.05 - 0.2


def test_contacts_name_every_outline_sharing_a_cell_like_box2d():
    def scene(world: World) -> list[str]:
        _wall(world, 'frame', (1.0, -1.0), (1.0, 1.0))
        _wall(world, 'pane', (1.0, -1.0), (1.0, 1.0))
        world.add_robot('robot', (1.0 - 0.05 - 0.2 + 0.01, 0.0, 0.0), 0.0, STIFF, radius=0.2)
        return [other for other, _, _ in world.contacts('robot')]

    box2d, batch = scene(make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)), scene(make_world(DT, Dynamics.KINEMATIC, Physics.BATCH))
    assert box2d == ['frame', 'pane']
    assert batch == box2d
