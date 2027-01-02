# flatsim

A 2D physics simulator for mobile robots on ROS 2: planar robots, walls,
obstacles and pedestrians on Box2D 3 (`pyb2d3`), on Warp or on the batched Warp core, with ray-cast sensors
and no renderer. One server process owns sim time and steps one world. It is
driven through ROS services and topics, and steps also over a UNIX socket.

![Hospital ward in flatsim, shown in RViz](https://arena-rosnav.org/static/media/docs/sims/flatsim.webp)

In [Arena](https://github.com/voshch/Arena) it runs as `sim:=flatsim`:

```sh
arena feature flatsim install
arena launch sim:=flatsim
```

## Layout

```
flatsim/                     this repository
|-- flatsim/                 ament_python package
|   |-- flatsim/
|   |   |-- world.py         FlatWorld: bodies, outlines, boxes, discs, levels, stepping, batched ray casts, contacts
|   |   |-- warp_world.py    WarpWorld: the same API with bodies, contacts and ray casts on a Warp device
|   |   |-- batch.py         BatchSim: the batched training core, many envs stepped and cast by Warp kernels
|   |   |-- batch_world.py   BatchWorld: the same API on the batched core, one env per robot
|   |   |-- physics.py       the engine choice, make_world
|   |   |-- drive.py         DriveModel: per-axis velocity and acceleration limits, gain, lag, traction, pivot, turning radius
|   |   |-- sensors.py       beam fans, lidar and depth camera point clouds, IMU acceleration
|   |   |-- urdf.py          link offsets, movable joints and gazebo sensor blocks read from a URDF string
|   |   |-- robot_io.py      topics of one robot: odom, tf, joint states, sensors and their schedule
|   |   |-- scene.py         the world of the server with its robots and floors
|   |   `-- server.py        flatsim_server: clock, pause and step, services
|   |-- launch/flatsim.launch.py
|   `-- tests/
`-- flatsim_msgs/            messages and services
```

## Quick start

```
mkdir -p ws/src && cd ws/src && git clone https://github.com/voshch/flatsim.git && cd ..
rosdep install --from-paths src --ignore-src -y
python3 -m pip install --break-system-packages attrs pyb2d3 warp-lang
colcon build && source install/setup.bash
ros2 launch flatsim flatsim.launch.py
```

`pyb2d3` and `warp-lang` have no rosdep key, so pip installs them next to the system packages
(or into the virtual environment your ROS Python uses).

In a second shell, put a wall and a robot into the world and drive it:

```
ros2 service call /flatsim/spawn_boxes flatsim_msgs/srv/SpawnBoxes \
  "{boxes: [{name: wall, size_x: 0.1, size_y: 6.0, x: 3.0, z_max: 2.0}]}"
ros2 service call /flatsim/spawn_robot flatsim_msgs/srv/SpawnRobot "{
  name: bot, robot_namespace: /bot, odom_frame: odom, base_frame: base_link, radius: 0.2,
  drive: {linear: {low: -1.0, high: 1.0, accel: 2.0}, angular: {low: -2.0, high: 2.0, accel: 6.0},
          gain: [1.0, 1.0, 1.0], traction: .inf, timeout: 0.5},
  urdf: '<robot name=\"bot\"><link name=\"base_link\"/></robot>',
  sensors: [{name: scan, type: laserscan, topic: /bot/scan, frame: base_link,
             fan: [{angle_min: -3.14159, angle_increment: 0.0174533, beams: 361, range_max: 10.0}]}]}"
ros2 topic pub -r 10 /bot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}}"
ros2 topic echo --once /bot/odom
```

## Time

The server publishes `/clock` and nothing else moves time.

- Unpaused, it steps the world by `physics_dt` and paces itself to
  `real_time_factor` sim seconds per wall second, `0` being as fast as it can.
- Paused, it advances only on `control_world` with `multi_step`, takes exactly
  that many steps before it answers, and returns the sim time it reached. The
  frozen time goes out on `/clock` again once 100 ms pass without a clock message.
- The step link takes the same steps without ROS, on the UNIX seqpacket socket
  `/tmp/arena-step-<ROS_DOMAIN_ID>.sock`. A request is one little-endian
  `uint32` n, the reply a `bool` success and a little-endian `float64` sim time
  (`struct` `<?d`, 9 bytes). n > 0 pauses the world and takes n steps, n = 0
  only reads the time, a failed step replies `false`. `flatsim_server` binds the
  socket at start through `StepSocket` of `arena_rclpy_mixins.step_socket`,
  shared with arena_mujoco, unless `ARENA_STEP_LINK=ros`: it replaces a stale
  file, waits up to 5 s for a server that still answers on the path to close it
  and then takes the path over, and removes the path on shutdown only while it
  still names its own socket. `FlatsimServer(step_socket=path)` binds it at `path`,
  the default `None` binds none.
- `/clock` and the robots' messages go out every `ros_dt` of sim time. The robots'
  messages also go out on every step of the first `ros_dt` after a robot was spawned or
  moved, `/clock` also after the last step of every request and at every pause.

Parameters of the `flatsim` node (launch arguments of the same names):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `physics_dt` | `0.0333` | Physics step in sim seconds. Fixed at start. |
| `ros_dt` | `0.02` | Sim seconds between messages, `0` or anything below `physics_dt` = every physics step. Can be set while running. |
| `real_time_factor` | `1.0` | Pace while unpaused, `0` = unbounded. Can be set while running. |
| `paused` | `false` | Start paused. Fixed at start, changed through `control_world`. |
| `dynamics` | `rigid` | `rigid`: walls and obstacles stop or push a robot, pedestrian discs touch it without pushing. `kinematic`: it passes through, contacts are still published. Fixed at start. |
| `physics` | `auto` | `box2d`, `warp`, `batch`, or `auto`: `warp` when a CUDA device is visible, else `box2d`, never `batch`. `batch` runs on the CUDA device when one is visible, else on the CPU. Fixed at start. |

## Physics

`box2d` steps the world on the CPU. `warp` runs physics and every ray cast on a
CUDA device, or on the CPU without one. It shares the API of `box2d` and
the test suite runs against both, with tests/test_parity.py holding Warp to
fixed tolerances against Box2D on the same scenes: within 2 cm on wall contact
and 3 cm on sliding and shoving, and 0.1 mm on scans from one pose. Runs are not
bit-equal between the two, a run repeats exactly on one device with one engine.
Warp keeps the nearest 16 hits per beam in `cast` and 64 contact manifolds per robot. The
first start on a machine compiles the kernels, about a minute, and later starts
load them from `~/.cache/warp`.

`batch` runs the world on the kernels of `flatsim.batch`, the batched core that
training steps thousands of envs on, on a CUDA device when one is visible: one
env per robot, outlines rasterized into a 5 cm grid for contacts and cast
exactly along their segments, boxes and discs exact, each robot the convex hull
of its footprint (a disc without one). A blocked robot stops at contact and
slides along the contact surface, a box moving into a robot pushes it out, peers
block without shoving and show in scans as discs of their circumradius,
footprint or not, and `cast` is not offered.
tests/test_batch_world.py holds it against Box2D.

Dynamic outlines (see World) need `box2d`. `warp` and `batch` place them static
and log one warning per process.

## World

The server keeps one world. Names are unique across
its entities, floors and robots, and a caller that runs several setups side by
side keeps them apart in the plane and gives their names a common prefix, so
that `delete_prefix` removes one setup whole.

Entities, each with a z extent `[z_min, z_max]`:

- outlines: static closed rings, each edge a two-sided wall segment. An
  outline with `dynamic` set is one rigid body instead: its origin is
  `(x, y, yaw)` in map coordinates, its shape the convex hull of all ring
  vertices (at most 8 corners, the least area cutting ones dropped), its
  density set so the body weighs `mass` kg, and a `mass` of 0 or less is
  refused. It collides with robots, walls, static outlines and other dynamic
  outlines, not with discs, has no friction and a linear and angular damping of
  5 per second so a pushed object stops within about a second, and shows in
  scans where it is. Its pose goes out on `/flatsim/object_poses`. Only
  `box2d` steps it.
- boxes: rectangles placed by messages on `/flatsim/poses`
- discs: circles with a velocity, the shape of a pedestrian

Floors are named heights. Together they split z into levels, and a robot
collides with and sees only the entities whose extent reaches into the level it
stands on.

Each level steps in a Box2D world of its own, and the world takes any number of
levels and robots.

## Services

All under `/flatsim`, types in [flatsim_msgs/srv](flatsim_msgs/srv). Each
service queues 100 requests, so give a client that sends many at once the same
depth.

| Service | Type | Purpose |
| --- | --- | --- |
| `control_world` | `ControlWorld` | Pause, unpause, or take `multi_step` physics steps while paused |
| `add_floors` | `AddFloors` | Add or replace floors |
| `add_outlines` | `AddOutlines` | Add or replace static outlines |
| `spawn_boxes` | `SpawnBoxes` | Add or replace boxes |
| `delete_entities` | `DeleteEntities` | Remove outlines, boxes, discs and floors by name |
| `delete_prefix` | `DeletePrefix` | Remove every entity, floor and robot whose name starts with a prefix, returns how many |
| `spawn_robot` | `SpawnRobot` | Add or replace a robot and open its topics |
| `set_robot_pose` | `SetRobotPose` | Teleport a robot to rest and publish its transform |
| `delete_robot` | `DeleteRobot` | Remove a robot and close its topics |
| `republish` | `Republish` | Publish the state and every sensor of the robots whose name starts with a prefix, at the current time |

## Topics

| Topic | Type | Direction |
| --- | --- | --- |
| `/clock` | `rosgraph_msgs/Clock` | out, every `ros_dt` of sim time, after each step request, and while paused once 100 ms pass without one |
| `/flatsim/discs` | `flatsim_msgs/DiscFrame` | in, parallel arrays of discs to create or move and the names to remove, applied in order of arrival |
| `/flatsim/poses` | `flatsim_msgs/EntityPoses` | in, new poses of boxes and discs, unknown names ignored |
| `/flatsim/object_poses` | `tf2_msgs/TFMessage` | out, reliable, depth 10: `world` to each dynamic outline by its name, sent after a step when the body moved more than 1e-4 m or rad and 0.03 s of sim time passed since its last send, at the latest every 1 s, at once for a new body, nothing without dynamic outlines |
| `<robot_namespace>/cmd_vel` | `geometry_msgs/Twist` | in, the body twist command |
| `<robot_namespace>/odom` | `nav_msgs/Odometry` | out, every step, the true pose with the wheel reading of the twist, or the body's twist with `true_odom` in the spawn request |
| `<robot_namespace>/joint_states` | `sensor_msgs/JointState` | out, every step, the movable joints of the URDF at zero except those of a mock ros2_control block |
| `tf_topic` of the spawn request | `tf2_msgs/TFMessage` | out, every step: `world_frame` to odom (identity) and odom to base |
| `topic` of each sensor | see below | out, at the sensor's update rate |

## Robots

`spawn_robot` takes everything a robot needs, so no robot description lives in
this repository:

- the body: a convex `footprint` in the base frame, or a disc of `radius`
- the [`DriveModel`](flatsim_msgs/msg/DriveModel.msg): per axis the velocity
  bounds and acceleration limit of the command, then the body response (gain,
  first-order lag, traction limit, turn pivot) and the command timeout. An
  axis with `low = high = 0` does not move, a zero gain does not either. A
  `min_turning_radius` above 0 makes the body car-like: its turn rate never
  exceeds its forward speed over that radius, so it cannot turn in place.
- the URDF, read for its movable joints (every one is published at zero, but those listed in a `<ros2_control>` block whose hardware plugin is `mock_components/GenericSystem`, which the `joint_state_broadcaster` of that hardware publishes on the same topic), the pose of every sensor frame in the
  base frame, and the `<gazebo reference="..."><sensor>` blocks
- the sensors, each a [`SensorSpec`](flatsim_msgs/msg/SensorSpec.msg):

| `type` | Message | Source |
| --- | --- | --- |
| `laserscan` | `sensor_msgs/LaserScan` | the `<sensor>` named by `sensor` (lidar or ray block), or the spec's `fan` when the URDF has none |
| `pointcloud` | `sensor_msgs/PointCloud2` | the same lidar block with its vertical rings, or a depth camera block |
| `imu` | `sensor_msgs/Imu` | body rate, yaw and specific force in the sensor frame |
| `contact` | `ros_gz_interfaces/Contacts` | entities and robots the body touches |

A laserscan and a pointcloud that name the same `<sensor>` share one ray cast.
Rays leave along the full orientation of the sensor frame in the URDF, so a
pitched or rolled lidar or camera sees the floor and walls where it would in
3D, and a laserscan is the slice in the sensor's own xy plane.
Sensors publish on whole multiples of their update period, every step without
one. Odometry reads the wheel twist, the body twist divided by the gain and
taken at the pivot, while the IMU reports the body rate. Camera images are not
simulated.

## Library

The world is usable without ROS: `flatsim.world`, `flatsim.warp_world`,
`flatsim.batch`, `flatsim.batch_world`, `flatsim.physics`, `flatsim.drive`,
`flatsim.sensors` and `flatsim.urdf` import only `attrs`, `numpy`, `pyb2d3` and
`warp`.

- `make_world(dt, dynamics, physics)` returns a `FlatWorld`, a `WarpWorld` or a
  `BatchWorld`, which share what follows. They step in whole `dt` steps. `advance(to)` takes
  every step that fits before `to` and returns how many it took.
- `add_outline`, `add_box`, `add_disc`, `move`, `remove`, `set_levels`,
  `add_robot`, `command`, `set_robot_pose` mirror the services above.
- `cast(name, spec)`, on `FlatWorld` and `WarpWorld` only, returns every
  hit of a `ScanSpec` fan with its z extent, so one cast yields a planar scan
  and every ring of a 3D lidar. The fan is intersected with the world's
  segments and circles in one batch, each beam tested only against the shapes
  its direction can reach.
  `first_many` takes every (robot, fan, beam, slope) at once and returns the
  `first` distances, one launch on Warp, which stops each ray at its first hit.
  `RayHits.first(slope)` is the nearest hit per beam at that elevation, with
  downward beams returning the level floor. `scan` is the planar shorthand.
  `sensors.ray_plan` lays the rays of a tilted sensor onto one such fan and
  `RayHits.take` picks each ray's beam.
- `robot_state` gives pose, body twist and body acceleration, `contacts` the
  entities a robot's shape touches. `DriveModel.encoded` turns a body twist
  into the setpoint it answers to, the twist wheel odometry reads.
- `flatsim.batch.BatchSim(maps, robot, n_envs)` steps `n_envs` independent
  worlds, each a `Robot` on one of the `GridMap`s with its goal, obstacle discs
  and pedestrians, placed by `Episodes`. `reset(mask)`, `set_command`,
  `step(steps)` and `cast` work on all envs at once, and `pose`, `twist`, `goal`,
  `contact` (flagged only with `contacts=True`, the default), `episode` and
  `ranges` are Warp arrays on its device. `seed(seed)` restarts the episode
  stream and redraws the maps at the next reset.

The same inputs give byte-identical states and scans.

## Test

```
colcon build && source install/setup.bash
cd src/flatsim/flatsim && python3 -m pytest tests
```

The tests of the library run without ROS. The server tests start a
`flatsim_server` and a probe node in the test process and skip when
`flatsim_msgs` is not built. They use `/clock` and `/flatsim`, so give them a
`ROS_DOMAIN_ID` of their own on a shared network. `tests/test_step_socket.py`
covers the steps a server takes for socket requests and binds the socket under
the test's `tmp_path`, never the per-domain path.

## License

MIT, see [LICENSE.md](LICENSE.md).
