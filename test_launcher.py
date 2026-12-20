"""Menu tests use a stub in place of every network or training command."""

import contextlib
import io
import unittest
from unittest.mock import patch
from pathlib import Path

import start


class Launch(unittest.TestCase):
    def run_menu(self, *answers):
        with (
            patch("builtins.input", side_effect=list(answers)),
            patch.object(start, "launch") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            start.menu()
        return [call.args[0] for call in run.call_args_list]

    def test_guest_path_with_spaces(self):
        path = Path("friends room") / "mine.svoi"
        self.assertEqual(
            self.run_menu("2", '"' + str(path) + '"'), [["join", str((start.ROOT / path).resolve())]]
        )

    def test_short_profiles(self):
        for choice, name in [("3", "smoke"), ("7", "bench"), ("9", "probe")]:
            self.assertEqual(
                self.run_menu(choice, "", ""),
                [["host", "--network", "tailscale", "--nodes", "2", "--profile", name]],
            )
        self.assertEqual(self.run_menu("5"), [["solo", "--profile", "probe"]])
        self.assertEqual(self.run_menu("6", ""), [["data", "math"]])

    def test_plan_and_cancel_without_opening_a_listener(self):
        self.assertEqual(self.run_menu("10", "2", ""), [["plan", "train", "--nodes", "2"]])

    def test_checkpoint_stop(self):
        plan, host = self.run_menu("10", "3", "1", "100.65.0.2")
        self.assertEqual(plan, ["plan", "train", "--nodes", "3"])
        self.assertEqual(
            host,
            [
                "host",
                "--network",
                "tailscale",
                "--profile",
                "train",
                "--nodes",
                "3",
                "--ip",
                "100.65.0.2",
                "--stop-at",
                "1024",
            ],
        )

    def test_resume_to_next_checkpoint_or_end(self):
        path = str((start.ROOT / "runs/test").resolve())
        inspect, plan, host = self.run_menu("11", "runs/test", "1024", "", "1", "")
        self.assertEqual(inspect, ["checkpoints", path])
        self.assertEqual(host[-6:], ["--resume", "1024", "--out", path, "--stop-at", "2048"])
        inspect, plan, host = self.run_menu("11", "runs/test", "23552", "2", "да", "")
        self.assertEqual(host[-4:], ["--resume", "23552", "--out", path])

    def test_bad_checkpoint_is_not_a_fresh_run(self):
        with self.assertRaises(ValueError):
            self.run_menu("11", "runs/test", "0")
