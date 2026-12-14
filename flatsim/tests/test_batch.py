"""BatchSim: drive, lidar, walls, discs, resets and pedestrians, against FlatWorld where both apply."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from flatsim.batch import BatchSim, Episodes, GridMap, Lidar, Robot, clearance
from flatsim.drive import Axis, DriveModel
from flatsim.params import Dynamics, Physics
from flatsim.physics import make_world
from flatsim.world import ScanSpec

DT = 1.0 / 30.0
RES = 0.05
DRIVE = DriveModel(linear=Axis(-1.0, 1.0, 2.0), lateral=Axis(-0.5, 0.5, 2.0), angular=Axis(-2.0, 2.0, 4.0), lag=0.1, traction=3.0)
DIFF = DriveModel(linear=Axis(-2.0, 2.0, 20.0), lateral=Axis(0.0, 0.0), angular=Axis(-4.0, 4.0, 25.0), traction=7.85, pivot=0.1, timeout=0.25)
FREE = DriveModel(linear=Axis(-1.0, 1.0), lateral=Axis(0.0, 0.0), angular=Axis(-2.0, 2.0))
LIDAR = Lidar(beams=360, angle_min=-math.pi, angle_increment=2 * math.pi / 360, range_max=10.0, offset=(0.1, 0.0, 0.0))
FAN = ScanSpec(mount=(0.1, 0.0, 0.0), angle_min=-math.pi, angle_increment=2 * math.pi / 360, beams=360, range_min=0.0, range_max=10.0)
DEVICES = ['cpu', *(['cuda:0'] if wp.is_cuda_available() else [])]


def _room(width: float = 6.0, height: float = 4.0, margin: float = 1.0) -> GridMap:
    """Closed room with walls 0.1 m thick on cell lines, its inner corner at the origin."""
    cols, rows = round((width + 2 * margin) / RES), round((height + 2 * margin) / RES)
    occ = np.zeros((rows, cols), bool)
    lo_c, hi_c = round((margin - 0.1) / RES), round((margin + width) / RES)
    lo_r, hi_r = round((margin - 0.1) / RES), round((margin + height) / RES)
    occ[lo_r : hi_r + 2, lo_c : lo_c + 2] = True
    occ[lo_r : hi_r + 2, hi_c : hi_c + 2] = True
    occ[lo_r : lo_r + 2, lo_c : hi_c + 2] = True
    occ[hi_r : hi_r + 2, lo_c : hi_c + 2] = True
    spawn = np.zeros_like(occ)
    spawn[lo_r + 2 : hi_r, lo_c + 2 : hi_c] = True
    return GridMap(occ, RES, (-margin, -margin), spawn)


def _room_outlines(world: object, width: float = 6.0, height: float = 4.0) -> None:
    rings = {
        'west': [(-0.1, -0.1), (0.0, -0.1), (0.0, height + 0.1), (-0.1, height + 0.1)],
        'east': [(width, -0.1), (width + 0.1, -0.1), (width + 0.1, height + 0.1), (width, height + 0.1)],
        'south': [(-0.1, -0.1), (width + 0.1, -0.1), (width + 0.1, 0.0), (-0.1, 0.0)],
        'north': [(-0.1, height), (width + 0.1, height), (width + 0.1, height + 0.1), (-0.1, height + 0.1)],
    }
    for name, ring in rings.items():
        world.add_outline(name, [ring], (0.0, 2.5))


def _sim(grid: GridMap, drive: DriveModel = FREE, n: int = 1, device: str = 'cpu', rigid: bool = True, radius: float = 0.2, discs: int = 0) -> BatchSim:
    return BatchSim([grid], Robot(radius=radius, drive=drive, lidar=LIDAR), n, dt=DT, episodes=Episodes(obstacles=(0, discs)), rigid=rigid, device=device)


def _place(sim: BatchSim, poses: list[tuple[float, float, float]]) -> None:
    sim.pose.assign(np.asarray(poses, np.float32))
    sim.cast()


def _command(sim: BatchSim, twist: tuple[float, float, float]) -> None:
    sim.set_command(wp.array(np.tile(np.asarray(twist, np.float32), (sim.n_envs, 1)), dtype=wp.vec3, device=sim.device))


def test_clearance_counts_chebyshev_rings_to_the_nearest_occupied_cell():
    occ = np.zeros((7, 7), bool)
    occ[3, 3] = True
    cl = clearance(occ)
    assert cl[3, 3] == 0
    assert cl[2, 2] == 1 and cl[3, 4] == 1
    assert cl[0, 0] == 3 and cl[0, 6] == 3 and cl[6, 3] == 3


@pytest.mark.parametrize('device', DEVICES)
def test_free_drive_follows_flatworld_step_for_step(device: str):
    plan = [(1.0, (1.0, 0.4, 1.0)), (0.7, (-0.5, -0.5, -2.0)), (0.5, (0.0, 0.0, 0.0))]
    world = make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)
    world.add_robot('robot', (2.0, 2.0, 0.3), 0.0, DRIVE, radius=0.2)
    sim = _sim(_room(), DRIVE, device=device, rigid=False)
    _place(sim, [(2.0, 2.0, 0.3)])
    worst = 0.0
    for seconds, twist in plan:
        for _ in range(round(seconds / DT)):
            world.command('robot', twist)
            world.advance(world.time + DT)
            _command(sim, twist)
            sim.step()
            state = world.robot_state('robot')
            pose = sim.pose.numpy()[0]
            worst = max(worst, math.hypot(pose[0] - state.x, pose[1] - state.y), abs(math.remainder(pose[2] - state.yaw, math.tau)))
            assert sim.twist.numpy()[0] == pytest.approx([state.vx, state.vy, state.wz], abs=1e-4)
    assert worst < 1e-3


@pytest.mark.parametrize('device', DEVICES)
def test_pivot_and_traction_shape_a_diff_drive_turn_like_flatworld(device: str):
    world = make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)
    world.add_robot('robot', (2.0, 2.0, 0.0), 0.0, DIFF, radius=0.2)
    sim = _sim(_room(), DIFF, device=device, rigid=False)
    _place(sim, [(2.0, 2.0, 0.0)])
    for _ in range(30):
        world.command('robot', (1.5, 0.0, 3.0))
        world.advance(world.time + DT)
        _command(sim, (1.5, 0.0, 3.0))
        sim.step()
    state = world.robot_state('robot')
    assert sim.pose.numpy()[0] == pytest.approx([state.x, state.y, math.remainder(state.yaw, math.tau)], abs=1e-3)


@pytest.mark.parametrize('device', DEVICES)
def test_scan_of_a_cell_aligned_room_matches_flatworld(device: str):
    world = make_world(DT, Dynamics.RIGID, Physics.BOX2D)
    _room_outlines(world)
    world.add_disc('disc', 0.3, (4.5, 1.0), (0.0, 1.8))
    poses = [(1.0, 1.0, 0.0), (3.0, 2.0, 0.7), (5.2, 3.3, -2.0)]
    sim = _sim(_room(), n=len(poses), device=device, discs=1)
    sim.discs.pos.assign(np.tile(np.asarray([[4.5, 1.0]], np.float32), (len(poses), 1)))
    sim.discs.radius.assign(np.full(len(poses), 0.3, np.float32))
    _place(sim, poses)
    ranges = sim.ranges.numpy().reshape(len(poses), -1)
    for k, pose in enumerate(poses):
        world.add_robot('robot', pose, 0.0, FREE, radius=0.2)
        expected = world.scan('robot', FAN)
        assert np.isfinite(ranges[k]).all()
        assert np.abs(ranges[k] - expected).max() < 2e-4


@pytest.mark.parametrize('device', DEVICES)
def test_beams_beyond_range_max_read_inf(device: str):
    sim = _sim(GridMap(np.zeros((400, 400), bool), RES, (-10.0, -10.0)), device=device)
    _place(sim, [(0.0, 0.0, 0.0)])
    assert np.isinf(sim.ranges.numpy()).all()


@pytest.mark.parametrize('device', DEVICES)
def test_rays_leaving_and_entering_the_map_hit_walls_inside_it(device: str):
    occ = np.zeros((40, 40), bool)
    occ[:, 20] = True
    sim = _sim(GridMap(occ, RES, (0.0, 0.0)), device=device)
    _place(sim, [(-0.1, 0.5, 0.0)])
    ahead = sim.ranges.numpy()[180]
    assert ahead == pytest.approx(20 * RES + 0.1 - 0.1, abs=1e-4)


@pytest.mark.parametrize(('rigid', 'stops'), [(True, True), (False, False)])
def test_wall_stops_a_rigid_robot_and_lets_a_kinematic_one_through(rigid: bool, stops: bool):
    sim = _sim(_room(), rigid=rigid)
    _place(sim, [(1.0, 2.0, 0.0)])
    for _ in range(round(7.0 / DT)):
        _command(sim, (1.0, 0.0, 0.0))
        sim.step()
    x = float(sim.pose.numpy()[0][0])
    if stops:
        assert x == pytest.approx(6.0 - 0.2, abs=0.04)
        assert sim.contact.numpy()[0] == 1
        assert sim.twist.numpy()[0][0] == pytest.approx(0.0, abs=1e-6)
    else:
        assert x > 6.5


@pytest.mark.parametrize('device', DEVICES)
def test_footprint_robot_stops_at_its_hull_not_its_circumcircle(device: str):
    cart = ((0.3, 0.2), (-0.3, 0.2), (-0.3, -0.2), (0.3, -0.2))
    sim = BatchSim([_room()], Robot(radius=0.1, drive=FREE, lidar=LIDAR, footprint=cart), 2, dt=DT, device=device)
    _place(sim, [(4.0, 2.0, 0.0), (3.0, 2.5, math.pi / 2)])
    for _ in range(round(3.0 / DT)):
        _command(sim, (1.0, 0.0, 0.0))
        sim.step()
    pose = sim.pose.numpy()
    assert pose[0][0] == pytest.approx(6.0 - 0.3, abs=0.02)
    assert pose[1][1] == pytest.approx(4.0 - 0.3, abs=0.02)
    assert sim.contact.numpy().tolist() == [1, 1]


def test_oblique_push_slides_along_the_wall():
    sim = _sim(_room())
    _place(sim, [(5.0, 1.0, 0.5)])
    for _ in range(60):
        _command(sim, (1.0, 0.0, 0.0))
        sim.step()
    x, y, _ = sim.pose.numpy()[0]
    assert x == pytest.approx(5.8, abs=0.04)
    assert y == pytest.approx(1.0 + 60 * DT * math.sin(0.5), abs=0.03)


def test_obstacle_disc_stops_the_robot_and_a_pedestrian_disc_does_not():
    for ped, stops in ((0, True), (1, False)):
        sim = _sim(_room(), discs=1)
        sim.discs.pos.assign(np.asarray([[3.0, 2.0]], np.float32))
        sim.discs.radius.assign(np.asarray([0.3], np.float32))
        sim.discs.ped.assign(np.asarray([ped], np.int32))
        _place(sim, [(1.0, 2.0, 0.0)])
        for _ in range(round(3.0 / DT)):
            _command(sim, (1.0, 0.0, 0.0))
            sim.step()
        x = float(sim.pose.numpy()[0][0])
        assert (x == pytest.approx(2.5, abs=0.04)) if stops else (x > 3.5)


def test_command_expires_after_the_timeout_and_non_finite_ones_are_dropped():
    sim = _sim(_room(), DIFF, rigid=False)
    _place(sim, [(1.0, 2.0, 0.0)])
    _command(sim, (0.6, 0.0, 0.0))
    for _ in range(5):
        sim.step()
    _command(sim, (math.nan, 0.0, 0.0))
    sim.step()
    assert sim.twist.numpy()[0][0] == pytest.approx(0.6)
    for _ in range(round(DIFF.timeout / DT) + 2):
        sim.step()
    assert sim.twist.numpy()[0][0] == pytest.approx(0.0)


def test_a_command_times_out_on_the_same_step_as_flatworld():
    drive = DriveModel(linear=Axis(-1.0, 1.0), lateral=Axis(0.0, 0.0), angular=Axis(-2.0, 2.0), timeout=0.25)
    world = make_world(DT, Dynamics.KINEMATIC, Physics.BOX2D)
    world.add_robot('robot', (2.0, 2.0, 0.0), 0.0, drive, radius=0.2)
    sim = _sim(_room(), drive, rigid=False)
    _place(sim, [(2.0, 2.0, 0.0)])
    world.command('robot', (0.5, 0.0, 0.0))
    _command(sim, (0.5, 0.0, 0.0))
    for _ in range(12):
        world.advance(world.time + DT)
        sim.step()
        assert sim.twist.numpy()[0][0] == pytest.approx(world.robot_state('robot').vx, abs=1e-4)


def test_contacts_are_flagged_only_when_asked():
    flags = []
    for contacts in (True, False):
        sim = BatchSim([_room()], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 1, dt=DT, contacts=contacts)
        _place(sim, [(5.5, 2.0, 0.0)])
        for _ in range(30):
            _command(sim, (1.0, 0.0, 0.0))
            sim.step()
        flags.append(int(sim.contact.numpy()[0]))
    assert flags == [1, 0]


def test_seed_redraws_the_maps_at_the_next_reset():
    sim = BatchSim([_room(), _room(4.0, 3.0)], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 64, dt=DT, episodes=Episodes(start_clearance=0.3))
    before = sim.map_of.numpy().copy()
    sim.seed(1)
    assert (sim.map_of.numpy() == before).all()
    sim.reset()
    assert (sim.map_of.numpy() == np.random.default_rng(1).integers(0, 2, 64)).all()


def test_the_same_seed_gives_the_same_episodes_again():
    sim = BatchSim([_room()], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 16, dt=DT, episodes=Episodes(start_clearance=0.3, peds=(1, 2)))
    runs = []
    for _ in range(2):
        sim.seed(4)
        sim.reset()
        for _ in range(20):
            sim.step()
        sim.reset()
        runs.append(np.concatenate([sim.pose.numpy()[:, :2], sim.goal.numpy(), sim.discs.goal.numpy().reshape(16, -1)], axis=1))
    assert np.array_equal(runs[0], runs[1])


def test_placement_without_a_fit_takes_the_best_point_it_tried():
    episodes = Episodes(start_clearance=3.0, goal_distance=(20.0, 30.0))
    sim = BatchSim([_room()], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 256, dt=DT, episodes=episodes, seed=3)
    sim.reset()
    pose, goal = sim.pose.numpy(), sim.goal.numpy()
    wall = np.minimum.reduce([pose[:, 0], 6.0 - pose[:, 0], pose[:, 1], 4.0 - pose[:, 1]])
    assert (wall > 1.2).all()
    assert (np.hypot(*(goal - pose[:, :2]).T) > 1.0).all()


@pytest.mark.parametrize('device', DEVICES)
def test_reset_puts_robot_goal_and_obstacles_apart_on_free_cells(device: str):
    episodes = Episodes(start_clearance=0.5, goal_distance=(2.0, 4.0), obstacles=(2, 3), obstacle_radius=(0.2, 0.4), obstacle_clearance=0.5)
    sim = BatchSim([_room()], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 256, dt=DT, episodes=episodes, device=device, seed=3)
    sim.reset()
    pose, goal = sim.pose.numpy(), sim.goal.numpy()
    assert ((pose[:, 0] > 0.7) & (pose[:, 0] < 5.3) & (pose[:, 1] > 0.7) & (pose[:, 1] < 3.3)).all()
    distance = np.hypot(*(goal - pose[:, :2]).T)
    assert ((distance >= 2.0) & (distance <= 4.0)).mean() > 0.95
    radius = sim.discs.radius.numpy().reshape(256, -1)
    centers = sim.discs.pos.numpy().reshape(256, -1, 2)
    placed = radius > 0
    assert (placed.sum(1) >= 2).all()
    gap = np.hypot(*(centers - pose[:, None, :2]).transpose(2, 0, 1)) - radius - 0.2
    assert (gap[placed] >= 0.5 - 1e-4).all()
    assert (sim.episode.numpy() == 1).all()
    mask = wp.array((np.arange(256) % 2).astype(np.int32), dtype=int, device=device)
    sim.reset(mask)
    assert (sim.episode.numpy() == 1 + np.arange(256) % 2).all()
    assert (sim.pose.numpy()[::2] == pose[::2]).all()


@pytest.mark.parametrize('device', DEVICES)
def test_pedestrians_walk_toward_their_goals_and_keep_off_the_walls(device: str):
    episodes = Episodes(start_clearance=0.3, peds=(3, 3), ped_speed=(1.0, 1.0), ped_clearance=0.5)
    sim = BatchSim([_room()], Robot(radius=0.2, drive=FREE, lidar=LIDAR), 64, dt=DT, episodes=episodes, device=device, seed=5)
    sim.reset()
    start = sim.discs.pos.numpy().copy()
    goal = sim.discs.goal.numpy().copy()
    for _ in range(15):
        sim.step()
    pos = sim.discs.pos.numpy()
    before = np.hypot(*(goal - start).T)
    after = np.hypot(*(goal - pos).T)
    moving = before > 1.0
    assert (after[moving] < before[moving]).mean() > 0.9
    for _ in range(300):
        sim.step()
    pos = sim.discs.pos.numpy()
    assert ((pos[:, 0] > 0.0) & (pos[:, 0] < 6.0) & (pos[:, 1] > 0.0) & (pos[:, 1] < 4.0)).all()


def test_cpu_and_cuda_give_the_same_episode():
    if not wp.is_cuda_available():
        pytest.skip('no CUDA device')
    runs = []
    for device in ('cpu', 'cuda:0'):
        episodes = Episodes(start_clearance=0.3, obstacles=(1, 2), peds=(1, 2))
        sim = BatchSim([_room()], Robot(radius=0.2, drive=DIFF, lidar=LIDAR), 32, dt=DT, episodes=episodes, device=device, seed=9)
        sim.reset()
        for _ in range(20):
            _command(sim, (0.8, 0.0, 0.5))
            sim.step(3)
        runs.append((sim.pose.numpy(), sim.ranges.numpy()))
    assert runs[0][0] == pytest.approx(runs[1][0], abs=1e-3)
    finite = np.isfinite(runs[0][1]) & np.isfinite(runs[1][1])
    assert np.abs(runs[0][1][finite] - runs[1][1][finite]).max() < 1e-2
