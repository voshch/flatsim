"""flatsim_server: owns sim time and the world, behind the services and topics of flatsim_msgs."""

from __future__ import annotations

import contextlib
import math
import signal
import threading
import time
import traceback
from collections.abc import Iterator

import builtin_interfaces.msg
import geometry_msgs.msg
import rclpy
import rclpy.executors
import rclpy.node
import rclpy.parameter
import rclpy.qos
import rclpy.signals
import rosgraph_msgs.msg
import tf2_msgs.msg
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.step_socket import OnExecutor, enabled, serve, socket_path

from flatsim.params import DYNAMICS, PAUSED, PHYSICS, PHYSICS_DT, REAL_TIME_FACTOR, ROS_DT
from flatsim.robot_io import Rate
from flatsim.scene import Scene
from flatsim.world import Twist2D
from flatsim_msgs.msg import DiscFrame, EntityPoses
from flatsim_msgs.srv import AddFloors, AddOutlines, ControlWorld, DeleteEntities, DeletePrefix, DeleteRobot, Republish, SetRobotPose, SpawnBoxes, SpawnRobot

NODE_NAME = 'flatsim'
IDLE_CLOCK_PERIOD = 0.1

_TOPIC_QUEUE = 100
_SERVICE_QOS = rclpy.qos.QoSProfile(depth=100)
_NANO = 1_000_000_000
_OBJECT_POSES_TOPIC = '/flatsim/object_poses'
_OBJECT_MOVE_EPS = 1e-4
_OBJECT_MIN_PERIOD = 0.03
_OBJECT_MAX_PERIOD = 1.0
_TIME_EPS = 1e-9


def stamp_of(seconds: float) -> builtin_interfaces.msg.Time:
    nanoseconds = round(seconds * _NANO)
    return builtin_interfaces.msg.Time(sec=nanoseconds // _NANO, nanosec=nanoseconds % _NANO)


class _Turns:
    """World lock the stepping loop yields to whenever a callback waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._callers = 0
        self._quiet = threading.Condition()

    @contextlib.contextmanager
    def callback(self) -> Iterator[None]:
        with self._quiet:
            self._callers += 1
        try:
            with self._lock:
                yield
        finally:
            with self._quiet:
                self._callers -= 1
                self._quiet.notify_all()

    @contextlib.contextmanager
    def loop(self) -> Iterator[None]:
        with self._quiet:
            self._quiet.wait_for(lambda: not self._callers)
        with self._lock:
            yield


class _Pace:
    """Wall-clock deadline of the next free-running step."""

    def __init__(self) -> None:
        self._deadline = time.monotonic()

    def reset(self) -> None:
        self._deadline = time.monotonic()

    def wait(self, dt: float, real_time_factor: float) -> float:
        """Seconds to sleep before the next step, a late loop catches up by one step at most."""
        now = time.monotonic()
        if real_time_factor <= 0.0:
            self._deadline = now
            return 0.0
        step = dt / real_time_factor
        self._deadline = max(self._deadline + step, now - step)
        return max(0.0, self._deadline - now)


class FlatsimServer(rclpy.node.Node):
    """Steps the world on its clock: free-running at `real_time_factor` when unpaused, on request when paused."""

    def __init__(self, *, parameter_overrides: list[rclpy.parameter.Parameter] | None = None, step_socket: str | None = None) -> None:
        super().__init__(NODE_NAME, parameter_overrides=parameter_overrides)
        self._dt = declare(self, PHYSICS_DT).value
        dynamics = declare(self, DYNAMICS).value
        physics = declare(self, PHYSICS).value
        self._scene = Scene(self._dt, dynamics, physics)
        self._paused = declare(self, PAUSED).value
        self._real_time_factor = declare(self, REAL_TIME_FACTOR)

        self._ros_dt = declare(self, ROS_DT)
        self._placed_until = -math.inf
        self._ticks = 0
        self._turns = _Turns()
        self._stop = threading.Event()
        self._clock_publisher = self.create_publisher(rosgraph_msgs.msg.Clock, '/clock', rclpy.qos.QoSProfile(depth=10))
        self._exchange = Rate(self._dt)
        self._object_poses = self.create_publisher(tf2_msgs.msg.TFMessage, _OBJECT_POSES_TOPIC, rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE))
        self._objects_sent: dict[str, tuple[float, float, float, float]] = {}
        self._clock_wall = -math.inf

        self.create_service(ControlWorld, '~/control_world', self._control_world, qos_profile=_SERVICE_QOS)
        self.create_service(AddFloors, '~/add_floors', self._add_floors, qos_profile=_SERVICE_QOS)
        self.create_service(AddOutlines, '~/add_outlines', self._add_outlines, qos_profile=_SERVICE_QOS)
        self.create_service(SpawnBoxes, '~/spawn_boxes', self._spawn_boxes, qos_profile=_SERVICE_QOS)
        self.create_service(DeleteEntities, '~/delete_entities', self._delete_entities, qos_profile=_SERVICE_QOS)
        self.create_service(DeletePrefix, '~/delete_prefix', self._delete_prefix, qos_profile=_SERVICE_QOS)
        self.create_service(SpawnRobot, '~/spawn_robot', self._spawn_robot, qos_profile=_SERVICE_QOS)
        self.create_service(SetRobotPose, '~/set_robot_pose', self._set_robot_pose, qos_profile=_SERVICE_QOS)
        self.create_service(DeleteRobot, '~/delete_robot', self._delete_robot, qos_profile=_SERVICE_QOS)
        self.create_service(Republish, '~/republish', self._republish, qos_profile=_SERVICE_QOS)
        self.create_subscription(DiscFrame, '~/discs', self._on_discs, rclpy.qos.QoSProfile(depth=_TOPIC_QUEUE))
        self.create_subscription(EntityPoses, '~/poses', self._on_poses, rclpy.qos.QoSProfile(depth=_TOPIC_QUEUE))

        self._thread = threading.Thread(target=self._run, name='flatsim_steps', daemon=True)
        self._thread.start()
        self._step_socket = serve(step_socket, OnExecutor(self, self._socket_step), self.get_logger().error) if step_socket is not None else None
        self.get_logger().info(f'flatsim up: {type(self._scene.world).__name__}, dt {self._dt}, {dynamics.value}, real_time_factor {self._real_time_factor.value:g}, {"paused" if self._paused else "running"}')

    @property
    def now(self) -> float:
        return self._ticks * self._dt

    def _advance(self, steps: int, requested: bool) -> None:
        """Take `steps` physics steps, the caller holds the world lock: /clock and the robots publish every ros_dt, the robots also on every step of the first ros_dt after one was placed, /clock also after the last step of a request."""
        self._exchange.period = max(self._ros_dt.value, self._dt)
        for left in range(steps - 1, -1, -1):
            self._ticks += 1
            now = self.now
            due = self._exchange.due(now)
            self._scene.advance(now, stamp_of(now), due or now <= self._placed_until + _TIME_EPS)
            self._publish_objects(now)
            if due or (requested and not left):
                self._publish_clock()

    def _publish_objects(self, now: float) -> None:
        poses = self._scene.entity_poses()
        self._objects_sent = {name: sent for name, sent in self._objects_sent.items() if name in poses}
        stamp = stamp_of(now)
        transforms = []
        for name, (x, y, yaw) in poses.items():
            sent = self._objects_sent.get(name)
            if sent is not None:
                elapsed = now - sent[3]
                moved = math.hypot(x - sent[0], y - sent[1]) > _OBJECT_MOVE_EPS or abs(math.remainder(yaw - sent[2], math.tau)) > _OBJECT_MOVE_EPS
                if elapsed < _OBJECT_MAX_PERIOD - _TIME_EPS and not (moved and elapsed >= _OBJECT_MIN_PERIOD - _TIME_EPS):
                    continue
            self._objects_sent[name] = (x, y, yaw, now)
            transform = geometry_msgs.msg.TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = 'world'
            transform.child_frame_id = name
            transform.transform.translation.x = x
            transform.transform.translation.y = y
            transform.transform.rotation.z = math.sin(yaw / 2.0)
            transform.transform.rotation.w = math.cos(yaw / 2.0)
            transforms.append(transform)
        if transforms:
            self._object_poses.publish(tf2_msgs.msg.TFMessage(transforms=transforms))

    def _publish_clock(self) -> None:
        self._exchange.last_stamp = self.now
        self._clock_wall = time.monotonic()
        self._clock_publisher.publish(rosgraph_msgs.msg.Clock(clock=stamp_of(self.now)))

    def _run(self) -> None:
        pace = _Pace()
        while not self._stop.is_set():
            try:
                with self._turns.loop():
                    running = not self._paused
                    if running:
                        self._advance(1, False)
                    elif time.monotonic() - self._clock_wall >= IDLE_CLOCK_PERIOD:
                        self._publish_clock()
            except Exception:
                if self._stop.is_set() or not self.context.ok():
                    return
                self.get_logger().error(f'step failed, pausing\n{traceback.format_exc()}')
                self._paused = True
                continue
            if running:
                delay = pace.wait(self._dt, self._real_time_factor.value)
                if delay > 0.0:
                    self._stop.wait(delay)
            else:
                pace.reset()
                self._stop.wait(max(self._clock_wall + IDLE_CLOCK_PERIOD - time.monotonic(), 0.0))

    def _control_world(self, request: ControlWorld.Request, response: ControlWorld.Response) -> ControlWorld.Response:
        with self._turns.callback():
            response.success = request.pause or not request.multi_step
            if response.success:
                self._paused = request.pause
                self._advance(request.multi_step, True)
                if not request.multi_step:
                    self._publish_clock()
            response.time = stamp_of(self.now)
        return response

    def _socket_step(self, n: int) -> float:
        """Pause and take n steps, n = 0 only reads the time."""
        with self._turns.callback():
            if n:
                self._paused = True
                self._advance(n, True)
            return self.now

    def _add_floors(self, request: AddFloors.Request, response: AddFloors.Response) -> AddFloors.Response:
        with self._turns.callback():
            try:
                self._scene.add_floors(request.floors)
                response.success = True
            except ValueError as e:
                response.message = str(e)
        return response

    def _add_outlines(self, request: AddOutlines.Request, response: AddOutlines.Response) -> AddOutlines.Response:
        with self._turns.callback():
            try:
                self._scene.add_outlines(request.outlines)
                response.success = True
            except ValueError as e:
                response.message = str(e)
        return response

    def _spawn_boxes(self, request: SpawnBoxes.Request, response: SpawnBoxes.Response) -> SpawnBoxes.Response:
        with self._turns.callback():
            try:
                self._scene.spawn_boxes(request.boxes)
                response.success = True
            except ValueError as e:
                response.message = str(e)
        return response

    def _delete_entities(self, request: DeleteEntities.Request, response: DeleteEntities.Response) -> DeleteEntities.Response:
        with self._turns.callback():
            response.removed = self._scene.delete(request.names)
        return response

    def _delete_prefix(self, request: DeletePrefix.Request, response: DeletePrefix.Response) -> DeletePrefix.Response:
        with self._turns.callback():
            response.removed = self._scene.delete_prefix(self, request.prefix)
        return response

    def _on_command(self, robot: str, twist: Twist2D) -> None:
        with self._turns.callback():
            self._scene.command(robot, twist)

    def _spawn_robot(self, request: SpawnRobot.Request, response: SpawnRobot.Response) -> SpawnRobot.Response:
        robot = request.name
        with self._turns.callback():
            try:
                self._scene.spawn_robot(self, request, lambda twist: self._on_command(robot, twist))
                self._placed_until = self.now + self._ros_dt.value
                response.success = True
            except Exception as e:
                response.message = repr(e)
                self.get_logger().error(f'spawn of robot {robot!r} failed\n{traceback.format_exc()}')
        return response

    def _set_robot_pose(self, request: SetRobotPose.Request, response: SetRobotPose.Response) -> SetRobotPose.Response:
        with self._turns.callback():
            response.success = self._scene.set_robot_pose(request.name, (request.x, request.y, request.yaw), request.z, stamp_of(self.now))
            if response.success:
                self._placed_until = self.now + self._ros_dt.value
        return response

    def _delete_robot(self, request: DeleteRobot.Request, response: DeleteRobot.Response) -> DeleteRobot.Response:
        with self._turns.callback():
            response.success = self._scene.delete_robot(self, request.name)
        return response

    def _republish(self, request: Republish.Request, response: Republish.Response) -> Republish.Response:
        with self._turns.callback():
            self._scene.publish(stamp_of(self.now), every=True, prefix=request.prefix)
            response.success = True
        return response

    def _on_discs(self, msg: DiscFrame) -> None:
        with self._turns.callback():
            self._scene.update_discs(msg)

    def _on_poses(self, msg: EntityPoses) -> None:
        with self._turns.callback():
            self._scene.move(msg.poses)

    def destroy_node(self) -> None:
        if self._step_socket is not None:
            self._step_socket.close()
        self._stop.set()
        self._thread.join()
        super().destroy_node()


def _interrupt_once(signum: int, frame: object) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGINT, _interrupt_once)
    rclpy.init()
    executor = rclpy.executors.SingleThreadedExecutor()
    node = None
    try:
        node = FlatsimServer(step_socket=socket_path() if enabled() else None)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        rclpy.signals.uninstall_signal_handlers()
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
