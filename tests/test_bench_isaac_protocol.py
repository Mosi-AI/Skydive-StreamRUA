"""CPU-only tests of the local Isaac wire protocol and reward label binding."""

import io
import math
import os
import socket
import struct
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, redirect_stdout
from copy import deepcopy
from unittest.mock import Mock, patch

from streamrua.bench.robodojo import isaac_protocol as ipc

# The CLI prepends the checkout to sys.path at import. Keep that change local.
with patch.object(sys, "path", sys.path.copy()):
    from tools.bench_isaac_server import bind_grasp


_TIMEOUT = 3
_RGB = bytes(range(256)) * (640 * 480 * 3 // 256)


def _action():
    return {
        "left_arm_joint_state": [-math.tau, 0, 0.5, -1, 1, math.tau],
        "right_arm_joint_state": [0] * 6,
        "left_ee_joint_state": [1.0],
        "right_ee_joint_state": [0],
    }


def _packet(payload):
    return struct.pack("!I", len(payload)) + payload


class ActionTests(unittest.TestCase):
    def test_inclusive_limits_and_exact_keys(self):
        action = _action()
        ipc.check_action(action)
        for key in action:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                ipc.check_action({k: v for k, v in action.items() if k != key})
        for invalid in (None, [], {**action, "other": [0]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ipc.check_action(invalid)

    def test_joint_shapes_types_and_ranges(self):
        arm = "right_arm_joint_state"
        grip = "left_ee_joint_state"
        cases = [
            (arm, (0,) * 6),
            (arm, [0] * 5),
            (arm, [0] * 7),
            (grip, 1),
            (grip, []),
            (grip, [0, 1]),
            (grip, [-1e-12]),
            (grip, [1 + 1e-12]),
        ]
        for value in (True, "0", None, math.nan, math.inf, -math.inf):
            cases.extend(((arm, [0] * 5 + [value]), (grip, [value])))
        for sign in (-1, 1):
            cases.append((arm, [0] * 5 + [sign * math.nextafter(math.tau, math.inf)]))
        for key, values in cases:
            with self.subTest(key=key, values=values), self.assertRaises(ValueError):
                ipc.check_action({**_action(), key: values})


class FramingTests(unittest.TestCase):
    def setUp(self):
        self.tx, self.rx = socket.socketpair()
        for sock in (self.tx, self.rx):
            self.addCleanup(sock.close)
            sock.settimeout(_TIMEOUT)

    def test_network_byte_order_and_exact_header_limit(self):
        ipc.send(self.tx, {"a": 1})
        self.assertEqual(ipc.read_exact(self.rx, 11), _packet(b'{"a":1}'))
        header = {"x": "a" * (65536 - len(b'{"x":""}'))}
        with ThreadPoolExecutor(1) as worker:
            write = worker.submit(ipc.send, self.tx, header)
            self.assertEqual(ipc.receive(self.rx), header)
            write.result(timeout=_TIMEOUT)

    def test_rejected_send_writes_nothing(self):
        for value in ("a" * (65537 - len(b'{"x":""}')), math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ipc.send(self.tx, {"x": value})
        self.tx.shutdown(socket.SHUT_WR)
        self.assertEqual(self.rx.recv(1), b"")

    def test_split_reads_and_coalesced_messages(self):
        # Force short reads even if the kernel queues both messages together.
        reader = Mock()
        reader.recv_into.side_effect = lambda buf: self.rx.recv_into(
            buf, min(len(buf), 2)
        )
        self.tx.sendall(
            _packet('{"target":"车"}'.encode()) + _packet(b'{"step":1}') + b"rgb"
        )
        self.assertEqual(ipc.read_exact(reader, 0), b"")
        self.assertEqual(ipc.receive(reader), {"target": "车"})
        self.assertEqual(ipc.receive(reader), {"step": 1})
        self.assertEqual(ipc.read_exact(reader, 3), b"rgb")

    def test_invalid_lengths_and_non_object_payloads(self):
        for size in (0, 65537, 0xFFFFFFFF):
            self.tx.sendall(struct.pack("!I", size))
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "header size"),
            ):
                ipc.receive(self.rx)
        for payload in (b"null", b"[]", b"42", b'"x"', b"{bad}", b"\xff"):
            self.tx.sendall(_packet(payload))
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                ipc.receive(self.rx)

    def test_truncated_prefix_or_json(self):
        packet = _packet(b'{"step":0}')
        for stop in (0, 1, 3, 4, len(packet) - 1):
            with self.subTest(stop=stop):
                tx, rx = socket.socketpair()
                with tx, rx:
                    rx.settimeout(_TIMEOUT)
                    tx.sendall(packet[:stop])
                    tx.shutdown(socket.SHUT_WR)
                    with self.assertRaises(EOFError):
                        ipc.receive(rx)


@contextmanager
def _connection():
    # Linux autobinds an unused abstract AF_UNIX name. No filesystem entry
    # or connection to a configured Isaac service is possible.
    with socket.socket(socket.AF_UNIX) as listener:
        listener.settimeout(_TIMEOUT)
        listener.bind("")
        listener.listen(1)
        name = listener.getsockname().decode("ascii")
        with (
            closing(ipc.Connection(name, timeout=_TIMEOUT)) as client,
            listener.accept()[0] as peer,
        ):
            peer.settimeout(_TIMEOUT)
            yield client, peer


class ConnectionTests(unittest.TestCase):
    def test_missing_socket_and_failed_connect(self):
        with (
            patch.dict(os.environ, {"STREAMRUA_ISAAC_SOCKET": ""}),
            self.assertRaisesRegex(RuntimeError, "STREAMRUA_ISAAC_SOCKET"),
        ):
            ipc.Connection()
        with patch.object(ipc.socket, "socket") as factory:
            sock = factory.return_value
            sock.connect.side_effect = ConnectionRefusedError
            with (
                patch.dict(os.environ, {"STREAMRUA_ISAAC_SOCKET": "/fixture.sock"}),
                self.assertRaises(ConnectionRefusedError),
            ):
                ipc.Connection(timeout=7)
            sock.connect.assert_called_once_with("/fixture.sock")
            sock.settimeout.assert_called_once_with(7)
            sock.close.assert_called_once_with()

    def test_reset_step_and_grasp_with_lossless_rgb(self):
        self.assertEqual(ipc.RGB_BYTES, len(_RGB))
        with ThreadPoolExecutor(1) as worker, _connection() as (client, peer):
            self.assertEqual(client.step, -1)
            for step, (op, action, grasp, rgb) in enumerate(
                (
                    ("reset", None, None, _RGB),
                    ("step", _action(), "shampoo", _RGB[::-1]),
                    ("step", _action(), None, _RGB),
                )
            ):
                job = worker.submit(client.request, op, action, grasp=grasp)
                self.assertEqual(
                    ipc.receive(peer),
                    {
                        "v": ipc.VERSION,
                        "op": op,
                        "step": step,
                        "action": action,
                        "grasp": grasp,
                    },
                )
                reply = {"v": ipc.VERSION, "step": step, "terminal": step == 2}
                ipc.send(peer, reply)
                peer.sendall(rgb[:17])
                peer.sendall(rgb[17:])
                self.assertEqual(job.result(timeout=_TIMEOUT), (reply, rgb))
                self.assertEqual(client.step, step)
        self.assertEqual(client.sock.fileno(), -1)

    def test_shutdown_has_no_image(self):
        with _connection() as (client, peer):
            reply = {"v": ipc.VERSION, "step": 0}
            ipc.send(peer, reply)
            peer.shutdown(socket.SHUT_WR)
            self.assertEqual(client.request("shutdown"), (reply, b""))
            self.assertEqual(ipc.receive(peer)["op"], "shutdown")
            self.assertEqual(client.step, 0)

    def test_invalid_action_is_rejected_before_writing(self):
        with _connection() as (client, peer):
            with self.assertRaises(ValueError):
                client.request("step", {"left_ee_joint_state": [1]})
            self.assertEqual(client.step, -1)
            client.close()
            self.assertEqual(peer.recv(1), b"")

    def test_error_or_incompatible_header_never_requests_rgb(self):
        for header, reason in (
            ({"error": "reset rejected"}, "reset rejected"),
            ({"v": ipc.VERSION - 1, "step": 0}, "Stale or incompatible"),
            ({"v": ipc.VERSION, "step": 1}, "Stale or incompatible"),
            ({"v": ipc.VERSION}, "Stale or incompatible"),
            ({"step": 0}, "Stale or incompatible"),
        ):
            with self.subTest(header=header), _connection() as (client, peer):
                ipc.send(peer, header)
                peer.shutdown(socket.SHUT_WR)
                with self.assertRaisesRegex(RuntimeError, reason):
                    client.request("reset")
                self.assertEqual(client.step, -1)

    def test_reset_header_without_rgb_does_not_commit_step_zero(self):
        with _connection() as (client, peer):
            ipc.send(peer, {"v": ipc.VERSION, "step": 0})
            peer.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                client.request("reset")
            self.assertEqual(client.step, -1)

    def test_stale_step_and_truncated_rgb_keep_last_complete_step(self):
        for stale in (True, False):
            with (
                self.subTest(stale=stale),
                ThreadPoolExecutor(1) as worker,
                _connection() as pair,
            ):
                client, peer = pair
                reset = worker.submit(client.request, "reset")
                self.assertEqual(ipc.receive(peer)["step"], 0)
                ipc.send(peer, {"v": ipc.VERSION, "step": 0})
                peer.sendall(_RGB)
                self.assertEqual(reset.result(timeout=_TIMEOUT)[1], _RGB)
                self.assertEqual(client.step, 0)

                step = worker.submit(client.request, "step", _action())
                self.assertEqual(ipc.receive(peer)["step"], 1)
                ipc.send(peer, {"v": ipc.VERSION, "step": 0 if stale else 1})
                if not stale:
                    peer.sendall(_RGB[:-1])
                peer.shutdown(socket.SHUT_WR)
                with self.assertRaises(RuntimeError if stale else EOFError):
                    step.result(timeout=_TIMEOUT)
                self.assertEqual(client.step, 0)


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.car = {"inst_name": "car_11_1", "label": "target", "pose": [1, 2, 3]}
        self.shampoo = {"inst_name": "shampoo_0_6", "pose": [4, 5, 6]}
        self.records = [
            {"inst_name": "toy_car_2", "label": "other"},
            self.shampoo,
            self.car,
        ]
        self.layout = Mock(spec=["get_layout_records", "get_instance_name"])
        self.layout.get_layout_records.return_value = self.records
        self.layout.get_instance_name.side_effect = lambda idx, label: next(
            r["inst_name"] for r in self.records if r.get("label") == label
        )

    def test_car_stays_bound_and_shampoo_changes_only_labels(self):
        expected = deepcopy(self.records)
        with redirect_stdout(io.StringIO()):
            bind_grasp(self.layout, "car")
            self.assertEqual(self.records, expected)
            self.layout.get_layout_records.assert_called_once_with(0, "Rigid")
            self.layout.get_instance_name.assert_called_once_with(0, "target")
            bind_grasp(self.layout, "shampoo")
        expected[1]["label"] = "target"
        expected[2]["label"] = None
        self.assertEqual(self.records, expected)
        with self.assertRaisesRegex(RuntimeError, "initial target binding"):
            bind_grasp(self.layout, "car")
        self.assertEqual(self.records, expected)

    def test_invalid_name_missing_or_duplicate_instance(self):
        for name in (None, "A", "CAR", "car_11_1", "can"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bind_grasp(self.layout, name)
        self.layout.get_layout_records.assert_not_called()
        for item in (self.car, self.shampoo):
            for records in (
                [r for r in self.records if r is not item],
                self.records + [dict(item)],
            ):
                with self.subTest(records=records):
                    original = deepcopy(records)
                    self.layout.get_layout_records.return_value = records
                    with self.assertRaises(ValueError):
                        bind_grasp(self.layout, "shampoo")
                    self.assertEqual(records, original)

    def test_conflicting_initial_labels_are_rejected(self):
        for car, shampoo in (
            (None, None),
            ("other", None),
            ("target", "target"),
            ("target", "other"),
        ):
            with self.subTest(car=car, shampoo=shampoo):
                self.car["label"], self.shampoo["label"] = car, shampoo
                original = deepcopy(self.records)
                with self.assertRaisesRegex(RuntimeError, "initial target binding"):
                    bind_grasp(self.layout, "shampoo")
                self.assertEqual(self.records, original)

    def test_lookup_mismatch_or_exception_restores_exact_labels(self):
        for explicit_null in (False, True):
            for raises in (False, True):
                with self.subTest(explicit_null=explicit_null, raises=raises):
                    records = deepcopy(self.records)
                    _, shampoo, car = records
                    if explicit_null:
                        shampoo["label"] = None
                    self.layout.get_layout_records.return_value = records
                    original = deepcopy(records)

                    def lookup(idx, label, car=car, shampoo=shampoo, raises=raises):
                        self.assertEqual((idx, label), (0, "target"))
                        self.assertIsNone(car["label"])
                        self.assertEqual(shampoo["label"], "target")
                        if raises:
                            raise LookupError("lookup unavailable")
                        return car["inst_name"]

                    self.layout.get_instance_name.side_effect = lookup
                    with self.assertRaises(LookupError if raises else RuntimeError):
                        bind_grasp(self.layout, "shampoo")
                    self.assertEqual(records, original)
