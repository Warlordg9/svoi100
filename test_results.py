"""Treat the included pilot as a reproducible fixture, including the negative result."""

import json
from pathlib import Path
import unittest

from compare import checked, comparison
from exchange import canonical, sha
from release import read, validate_chain

HERE = Path(__file__).parent / "results" / "bench"


class Evidence(unittest.TestCase):
    def setUp(self):
        self.team = read(HERE / "team-local.json")
        self.single = read(HERE / "solo.json")

    def test_compare_as_published(self):
        result = comparison(self.team, [self.single])
        self.assertEqual(read(HERE / "comparison.json"), result)
        self.assertEqual(result["tokens"], 2097152)
        self.assertEqual(result["transport"], "loopback")
        self.assertLess(result["speedup"], 1.0)
        self.assertEqual(result["slower_compute_rank"], 1)
        self.assertGreater(result["dev_delta"]["story"], 0)
        self.assertLess(result["dev_delta"]["math"], 0)
        self.assertEqual(result["first_hit"]["team"]["step"], 384)
        self.assertEqual(result["first_hit"]["solo"]["step"], 320)

    def test_original_logs(self):
        for report, files in [
            (self.team, ["team-story", "team-math"]),
            (read(HERE / "team-gpu.json"), ["gpu-story", "gpu-math"]),
            (self.single, ["solo-progress"]),
        ]:
            for worker, name in zip(report["workers"], files, strict=True):
                events = [json.loads(v) for v in (HERE / (name + ".jsonl")).read_bytes().splitlines()]
                self.assertEqual(len(events), 8)
                for k, v in events[-1].items():
                    self.assertEqual(worker[k], v)
                self.assertEqual(worker["warm"], events[0])
                self.assertEqual(
                    worker["curve"],
                    [dict(step=e["step"], seconds=e["wall_s"], dev=e["dev"]) for e in events],
                )

    def test_second_device_assignment(self):
        alt = read(HERE / "team-gpu.json")
        blocks = [json.loads(line) for line in (HERE / "ledger-gpu.jsonl").read_bytes().splitlines()]
        self.assertEqual(validate_chain(alt["contract"], blocks), alt["tip"])
        result = comparison(alt, [self.single])
        self.assertEqual(result, read(HERE / "comparison-gpu.json"))
        self.assertGreater(result["speedup"], 1)
        self.assertLess(result["time_to_quality_speedup"], 1)

    def test_held_out_results(self):
        for variant, filename, n in [
            ("team", "team-local", 16),
            ("gpu", "team-gpu", 22),
            ("solo", "solo", 13),
        ]:
            metrics = read(HERE / (variant + "-test.json"))
            self.assertEqual(metrics["tip"], read(HERE / (filename + ".json"))["tip"])
            self.assertEqual(metrics["split"], "test")
            self.assertEqual(metrics["math"]["standard"]["correct"], n)
            for value in metrics["math"].values():
                self.assertEqual(value["n"], 500)
                self.assertEqual(value["correct"] / 500, value["accuracy"])

    def test_browser_examples_are_original_reports(self):
        from html.parser import HTMLParser

        class FixtureReader(HTMLParser):
            payload = ""
            active = False

            def handle_starttag(self, tag, attrs):
                self.active = tag == "script" and dict(attrs).get("id") == "examples"

            def handle_data(self, data):
                if self.active:
                    self.payload += data

            def handle_endtag(self, tag):
                self.active = False

        page = FixtureReader()
        page.feed((HERE.parents[1] / "report.html").read_text(encoding="utf-8"))
        sample = json.loads(page.payload)
        for name, path in {
            "solo": "bench/solo",
            "cpu": "bench/team-local",
            "metal": "bench/team-gpu",
            "quick": "probe/solo",
            "near": "probe/team-local",
            "shaped": "probe/team-shaped",
        }.items():
            self.assertEqual(sample[name], checked(read(HERE.parent / (path + ".json"))))
        result = comparison(sample["shaped"], [sample["quick"]])
        self.assertEqual(result["transport"], "loopback-shaped")
        self.assertIsNone(result["time_to_quality_speedup"])

    def test_ledger(self):
        blocks = [json.loads(line) for line in (HERE / "ledger.jsonl").read_bytes().splitlines()]
        self.assertEqual(validate_chain(self.team["contract"], blocks), self.team["tip"])
        self.assertEqual(
            [sha(canonical(b)) for b in blocks],
            [json.loads(line)["tip"] for line in (HERE / "team-math.jsonl").read_bytes().splitlines()],
        )
        blocks[0]["core"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_chain(self.team["contract"], blocks)

    def test_tampered_measurements(self):
        for key, value in dict(
            sent=0, run_tokens=0, train_s=0, rounds=9, role="math", wall_s=1, parameters=100000000
        ).items():
            report = read(HERE / "team-local.json")
            report["workers"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                checked(report)
        self.team["workers"][0]["curve"][3]["step"] = 33
        with self.assertRaises(ValueError):
            checked(self.team)

    def test_fastest_supplied_control(self):
        slower = read(HERE / "solo.json")
        slow = slower["workers"][0]
        for k in ("wall_s", "full_wall_s"):
            slow[k] += 12
        slow["curve"][-1]["seconds"] = slow["wall_s"]
        from finish import assemble_report

        slower.update(assemble_report([slow], slower["contract"], "local"))
        result = comparison(self.team, [slower, self.single])
        self.assertEqual(result["solo_reference"], 1)
        self.assertEqual(result["solo_count"], 2)

    def test_wrong_seed_or_corpus(self):
        self.single["initial"]["expert"] = "0" * 64
        self.single["workers"][0]["initial"]["expert"] = "0" * 64
        with self.assertRaises(ValueError):
            comparison(self.team, [self.single])
        self.team["contract"]["corpus"]["parts"]["story.train"]["tokens"] += 1
        with self.assertRaises(ValueError):
            checked(self.team)
