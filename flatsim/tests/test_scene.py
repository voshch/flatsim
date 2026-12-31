"""Scene stepping and the topics its robots publish at the exchange steps."""

from __future__ import annotations

import time

import pytest

from conftest import robot_request, until

DT = 0.05


@pytest.mark.parametrize('physics', ['box2d', 'warp', 'batch'])
@pytest.mark.parametrize('stride', [1, 4])
def test_bumper_reports_a_touch_that_starts_and_ends_between_exchanges(physics: str, stride: int) -> None:
    rclpy = pytest.importorskip('rclpy')
    pytest.importorskip('flatsim_msgs')
    import rclpy.node
    import ros_gz_interfaces.msg
    from builtin_interfaces.msg import Time
    from flatsim_msgs.msg import Box
    from rclpy.duration import Duration

    from flatsim.params import Dynamics, Physics
    from flatsim.scene import Scene

    rclpy.init()
    try:
        node = rclpy.node.Node('flatsim_scene')
        bumps: list[ros_gz_interfaces.msg.Contacts] = []
        node.create_subscription(ros_gz_interfaces.msg.Contacts, '/testbot/bumper', bumps.append, 100)
        scene = Scene(DT, Dynamics.KINEMATIC, Physics(physics))
        scene.spawn_boxes([Box(name='wall', size_x=0.1, size_y=6.0, x=1.2, y=0.0, yaw=0.0, z_min=0.0, z_max=2.0)])
        request = robot_request('testbot')
        request.sensors = [sensor for sensor in request.sensors if sensor.name == 'bumper']
        request.drive.linear.high = 4.0
        request.drive.linear.accel = float('inf')
        scene.spawn_robot(node, request, lambda _: None)
        publisher = scene.robots['testbot'].bumpers[0].output.publisher
        until(lambda: publisher.get_subscription_count() == 1, 5.0, 'bumper subscription')
        scene.command('testbot', (4.0, 0.0, 0.0))
        for step in range(1, 13):
            scene.advance(step * DT, Time(nanosec=round(step * DT * 1e9)), step % stride == 0)
        assert scene.world.robot_state('testbot').x > 2.0
        assert publisher.wait_for_all_acked(Duration(seconds=30.0))
        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.0)
        assert bumps and bumps[0].contacts[0].collision2.name == 'wall'
        assert not bumps[-1].contacts
        scene.close(node)
        node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize('physics', ['box2d', 'warp', 'batch'])
def test_bumper_drops_a_latched_touch_when_the_robot_is_moved(physics: str) -> None:
    rclpy = pytest.importorskip('rclpy')
    pytest.importorskip('flatsim_msgs')
    import rclpy.node
    import ros_gz_interfaces.msg
    from builtin_interfaces.msg import Time
    from flatsim_msgs.msg import Box

    from flatsim.params import Dynamics, Physics
    from flatsim.scene import Scene

    rclpy.init()
    try:
        node = rclpy.node.Node('flatsim_scene_moved')
        bumps: list[ros_gz_interfaces.msg.Contacts] = []
        node.create_subscription(ros_gz_interfaces.msg.Contacts, '/testbot/bumper', bumps.append, 100)
        scene = Scene(DT, Dynamics.KINEMATIC, Physics(physics))
        scene.spawn_boxes([Box(name='wall', size_x=0.1, size_y=6.0, x=0.0, y=0.0, yaw=0.0, z_min=0.0, z_max=2.0)])
        request = robot_request('testbot')
        request.sensors = [sensor for sensor in request.sensors if sensor.name == 'bumper']
        scene.spawn_robot(node, request, lambda _: None)
        publisher = scene.robots['testbot'].bumpers[0].output.publisher
        until(lambda: publisher.get_subscription_count() == 1, 5.0, 'bumper subscription')
        scene.advance(DT, Time(nanosec=round(DT * 1e9)), False)
        assert scene.robots['testbot'].touched
        scene.set_robot_pose('testbot', (-5.0, 0.0, 0.0), 0.0, Time(nanosec=round(DT * 1e9)))
        scene.advance(2 * DT, Time(nanosec=round(2 * DT * 1e9)), True)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        assert not bumps
        scene.close(node)
        node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize('physics', ['box2d', 'warp', 'batch'])
def test_a_disc_takes_the_radius_of_its_latest_frame(physics: str) -> None:
    pytest.importorskip('flatsim_msgs')
    from flatsim_msgs.msg import DiscFrame

    from flatsim.drive import Axis, DriveModel
    from flatsim.params import Dynamics, Physics
    from flatsim.scene import Scene
    from flatsim.world import ScanSpec

    scene = Scene(DT, Dynamics.KINEMATIC, Physics(physics))
    scene.world.add_robot('robot', (0.0, 0.0, 0.0), 0.0, DriveModel(linear=Axis(-1.0, 1.0), lateral=Axis(0.0, 0.0), angular=Axis(-2.0, 2.0)))
    ahead = ScanSpec(mount=(0.0, 0.0, 0.0), angle_min=0.0, angle_increment=0.1, beams=1, range_min=0.0, range_max=12.0, height=0.5)

    def gap(radius: float) -> float:
        scene.update_discs(DiscFrame(name=['ped'], radius=[radius], x=[2.0], y=[0.0], vx=[0.0], vy=[0.0], z_min=[0.0], z_max=[1.8]))
        scene.world.advance(DT)
        return float(scene.world.scan('robot', ahead)[0])

    assert gap(0.3) == pytest.approx(1.7, abs=1e-4)
    assert gap(0.25) == pytest.approx(1.75, abs=1e-4)
    assert gap(0.25) == pytest.approx(1.75, abs=1e-4)
