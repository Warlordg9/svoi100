"""Fast local invariants. Integration tests including real TLS are in integration.py."""

import copy
import io
import contextlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from cohort import Layout, portion, reduce_group
from compare import verify_single, checked, comparison
from corpus import Batches
from exchange import wire_size, pack, unpack, params_hash, flatten, Averager, sha, receive
from finish import finish
from invites import validate, server_context, create_tickets, authenticate, address, load
from model import DOMAINS, Decoder, digit_indices
from plans import NAMES, recipe, describe, layout_for, offline_data, verify_data
from recovery import fork
from release import read
from run import execute

torch.set_num_threads(1)


class Plans(unittest.TestCase):
    def test_exact_model_size(self):
        for name in NAMES[1:]:
            p = describe(name)
            self.assertEqual(
                p["parameters"], dict(shared=21356800, expert=39321600, active=60678400, total=100000000)
            )
            self.assertEqual(p["per_update"], 11345800)
        with torch.device("meta"):
            for roles, key in [(DOMAINS, "total"), (("math",), "active")]:
                net = Decoder(recipe("train").model, roles)
                self.assertEqual(sum(v.numel() for v in net.parameters()), p["parameters"][key])

    def test_schedule_and_traffic(self):
        for name in NAMES:
            for n in (2, 3, 4):
                p = describe(name, n)
                self.assertEqual(
                    sum(x["tx"] for x in p["assignments"]), sum(x["rx"] for x in p["assignments"])
                )
                self.assertEqual(
                    sum(x["batch"] for x in p["assignments"]) * p["steps"] * p["sequence"], p["tokens"]
                )
        self.assertEqual(describe("train")["rounds"], 142)
        self.assertEqual(describe("bench")["tokens"], 2097152)
        self.assertEqual(describe("probe")["export_bytes"], 0)

    def test_bad_layout(self):
        for roster in [(0, 2), (4, 1), (1, 0), (False, 2)]:
            with self.assertRaises(ValueError):
                Layout(*roster)
        with self.assertRaises(ValueError):
            Layout(3, 1).verify(recipe("bench"))
        with self.assertRaises(ValueError):
            recipe("../../not-a-profile")

    def test_initial_states(self):
        r = recipe("smoke")
        net = Decoder(r.model).initialize(r.seed)
        for d in DOMAINS:
            sub = Decoder(r.model, [d]).initialize(r.seed)
            self.assertEqual(params_hash(net.shared()), params_hash(sub.shared()))
            self.assertEqual(
                params_hash(net.experts[d].state_dict()), params_hash(sub.experts[d].state_dict())
            )
            self.assertEqual(set(sub.experts), {d})
        self.assertFalse(torch.count_nonzero(net.digits.weight[0]))

    def test_causality(self):
        r = recipe("smoke")
        net = Decoder(r.model).initialize(r.seed).eval()
        prompt = torch.tensor([[1, 19, 20, 21, 22, 23, 125, 24, 2]])
        self.assertEqual(digit_indices(prompt)[0].tolist(), [0, 1, 2, 3, 4, 4, 0, 1, 0])
        alternate = prompt.clone()
        alternate[:, 5:] = 30
        for d in DOMAINS:
            torch.testing.assert_close(net(prompt, d)[:, :5], net(alternate, d)[:, :5])

    def test_disjoint_partition(self):
        for profile in NAMES:
            r = recipe(profile)
            for n in range(2, 5):
                group = layout_for(r, n)
                for role in DOMAINS:
                    bs = r.batches[role]
                    src = Batches(np.arange(100000), bs, r.model.length, r.seed)
                    parts = [portion(src, role, group, i, bs) for i in group.members(role)]
                    for step in (0, 1, src.per_epoch + 1):
                        rows = torch.cat([p.get(step, "cpu") for p in parts])
                        self.assertTrue(torch.equal(src.get(step, "cpu"), rows))
                        self.assertEqual(len(torch.unique(rows[:, 0])), bs)

    def test_compression(self):
        x = torch.linspace(-1, 1, 1503)
        for c in ("int4", "int8", "fp32"):
            encoded = pack(x, c)
            self.assertEqual(len(encoded), wire_size(len(x), c))
            y = unpack(encoded, len(x), c)
            self.assertLess(float((x - y).abs().max()), dict(int4=0.073, int8=0.004, fp32=1e-8)[c])
            with self.assertRaises(ValueError):
                unpack(encoded[:-1], len(x), c)
        with self.assertRaises(ValueError):
            pack(torch.tensor([float("nan")]), "int4")
        with self.assertRaises(ValueError):
            unpack(b"\0" * 68, 3, "int4")
        with self.assertRaises(ValueError):
            unpack(pack(torch.ones(100), "int4")[:-1] + b"\xff", 100, "int4")

    def test_error_feedback(self):
        state = {"x": torch.zeros(129)}
        peer = Averager(state, "int4")
        state["x"] += torch.linspace(-1, 1, 129)
        _, delta = peer.proposal()
        torch.testing.assert_close(delta + peer.error, state["x"])

    def test_weighted_merge(self):
        state = {"b": torch.zeros(3), "a": torch.ones(2)}
        peer = Averager(state, "fp32")
        blobs = [pack(torch.full((5,), v), "fp32") for v in (1.0, -2.0)]
        orig = flatten(state)
        result = reduce_group(peer, blobs, [3, 1])
        torch.testing.assert_close(flatten(state), orig + 0.25)
        self.assertEqual(result, sha(memoryview(flatten(state).numpy()).cast("B")))


class Invitations(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.base = Path(self.work.name)
        _, cert = server_context()
        self.tickets = create_tickets(self.base, "127.0.0.1", 31234, 3, "smoke", 0, 0, cert)
        self.msg = load(self.tickets[1][0])
        self.claim = dict(token=self.msg["token"], rank=1, channel="up", room=self.msg["room"])

    def tearDown(self):
        self.work.cleanup()

    def test_hosts(self):
        for bad in ["0.0.0.0", "example.com", "::", "169.254.169.254", "8.8.8.8", "100.128.0.1"]:
            with self.assertRaises(ValueError):
                address(bad)
        self.assertEqual(address("100.64.0.1"), "100.64.0.1")

    def test_wrong_version_time_and_settings(self):
        for bad in [
            dict(rank=0),
            dict(rank=True),
            dict(size=9),
            dict(port=1),
            dict(resume=2),
            dict(version="f" * 64),
            dict(profile="train"),
            dict(extra=True),
            dict(ip="0.0.0.0"),
        ]:
            with self.assertRaises(ValueError):
                validate({**self.msg, **bad})
        with self.assertRaises(ValueError):
            validate(self.msg, now=self.msg["until"] + 1)
        self.assertNotIn("PRIVATE KEY", self.tickets[1][0].read_text())
        self.assertNotEqual(self.msg["token"], self.tickets[2][1]["token"])

    def test_rank_bound_and_single_use(self):
        key = authenticate(self.claim, self.tickets, {})
        self.assertEqual(key, (1, "up"))
        with self.assertRaises(ValueError):
            authenticate(self.claim, self.tickets, {key: True})
        for delta in [dict(rank=2), dict(channel="other"), dict(token="0" * 64), dict(room="wrong")]:
            with self.assertRaises(ValueError):
                authenticate({**self.claim, **delta}, self.tickets, {})

    def test_large_invite(self):
        path = self.base / "bad.svoi"
        path.write_text("x" * 8193)
        with self.assertRaises(ValueError):
            load(path)

    def test_frame_limits(self):
        class Fake:
            def recv_into(self, buffer):
                buffer[:] = b"\xff" * len(buffer)
                return len(buffer)

        with self.assertRaises(ValueError):
            receive(Fake(), 0)


class Solo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.base = Path(cls.work.name)
        cls.data = offline_data(cls.base)
        cls.out = cls.base / "baseline"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.final = execute("smoke", cls.data, cls.out, "cpu", threads=1)
            cls.report = finish(cls.out, cls.data, cls.final)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_timing_and_identity(self):
        self.assertEqual(verify_single(self.out / "joint"), self.final["tip"])
        self.assertEqual(checked(self.report)["tokens"], 8192)
        with self.assertRaises(ValueError):
            verify_single(self.out / "joint", "0" * 64)
        with self.assertRaises(ValueError):
            comparison(self.report, [self.report])
        for key in ["seconds", "tokens", "app_bytes", "base", "tokens_s", "tip"]:
            forged = copy.deepcopy(self.report)
            forged[key] = 0 if forged[key] else 55
            with self.assertRaises(ValueError):
                checked(forged)

    def test_cannot_overwrite(self):
        with self.assertRaises(FileExistsError):
            execute("smoke", self.data, self.out, "cpu", threads=1)

    def test_pause_fork_and_restart(self):
        half = self.base / "half"
        copy_path = self.base / "copy"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(execute("smoke", self.data, half, "cpu", 1, stop_at=8))
            tip = fork(half, 8, copy_path)
            resumed = execute("smoke", self.data, copy_path, "cpu", 1, resume=8)
        self.assertEqual(tip, read(half / "joint/resume-8.json")["tip"])
        self.assertEqual(resumed["tip"], self.final["tip"])
        self.assertEqual(
            (copy_path / "joint/model.safetensors").read_bytes(),
            (self.out / "joint/model.safetensors").read_bytes(),
        )
        with (half / "joint/resume-8.safetensors").open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            fork(half, 8, self.base / "bad")
        with self.assertRaises(ValueError):
            execute("smoke", self.data, half, "cpu", 1, resume=8)

    def test_bad_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = offline_data(Path(tmp))
            (d / "math.train.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify_data(d, DOMAINS, offline=True)


if __name__ == "__main__":
    unittest.main()
