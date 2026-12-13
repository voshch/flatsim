"""The step socket of flatsim_server: the steps a server takes for its requests."""

from __future__ import annotations

import socket
import struct
import threading

import pytest

from conftest import DT, until

REQUEST = struct.Struct('<I')
REPLY = struct.Struct('<?d')


def ask(path: str, *steps: int) -> list[tuple[bool, float]]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
        client.settimeout(10.0)
        client.connect(path)
        answers = []
        for n in steps:
            client.send(REQUEST.pack(n))
            answers.append(REPLY.unpack(client.recv(REPLY.size)))
        return answers


@pytest.mark.parametrize('paused', [True, False])
def test_server_socket_steps_run_on_the_executor_pause_the_world_and_answer_its_time(tmp_path, paused: bool) -> None:
    rclpy = pytest.importorskip('rclpy')
    pytest.importorskip('flatsim_msgs')
    import rclpy.executors
    import rclpy.parameter

    from flatsim.server import FlatsimServer

    class RecordingServer(FlatsimServer):
        def _socket_step(self, n: int) -> float:
            threads.append(threading.current_thread())
            return super()._socket_step(n)

    threads: list[threading.Thread] = []
    rclpy.init()
    path = str(tmp_path / 'step.sock')
    server = RecordingServer(parameter_overrides=[rclpy.parameter.Parameter('physics_dt', value=DT), rclpy.parameter.Parameter('paused', value=paused)], step_socket=path)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(server)
    spinner = threading.Thread(target=executor.spin, name='spinner', daemon=True)
    spinner.start()
    try:
        if not paused:
            until(lambda: server.now > 3 * DT, 20.0, 'free-running steps')
        answers = ask(path, 3, 0, 3, 0)
        assert all(ok for ok, _ in answers)
        first, before, after, again = (time for _, time in answers)
        assert before == first
        assert after == pytest.approx(before + 3 * DT, abs=1e-9)
        assert again == after == server.now
        assert server._paused
        assert threads == [spinner] * 4
    finally:
        executor.shutdown()
        spinner.join(10.0)
        server.destroy_node()
        rclpy.shutdown()
    assert not (tmp_path / 'step.sock').exists()
