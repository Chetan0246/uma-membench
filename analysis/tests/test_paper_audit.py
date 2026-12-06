"""Tests for the automated paper-dataset audit (M7).

Each check that can fail is made to fail on purpose, so the audit's "pass" verdict is
worth something: a dataset with a forbidden device, an unverified KV run or a duration
that cannot be a measurement must be rejected, not averaged in.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_paper_dataset as audit  # noqa: E402
from test_paper_figures import build_fixture  # noqa: E402


class AuditTests(unittest.TestCase):
    def test_clean_dataset_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            payload, summary = audit.audit(root, Path(tmp) / "paper", include_synthetic=True)
            written = Path(tmp) / "paper"
            self.assertTrue((written / "paper_audit.json").is_file())
            self.assertTrue((written / "paper_summary.json").is_file())
        self.assertEqual(payload["verdict"], "pass", payload["findings"][:3])
        self.assertEqual(payload["checks"]["verification_failures"], 0)
        self.assertEqual(payload["checks"]["forbidden_devices"], 0)
        self.assertTrue(payload["checks"]["deterministic_regeneration"]["ok"])
        self.assertIn("modeled_nmc", summary)
        self.assertEqual(summary["modeled_nmc"]["label"], "Modeled NMC")

    def _mutate(self, root: Path, pattern: str, mutate) -> None:
        for path in sorted(root.rglob(pattern)):
            payload = json.loads(path.read_text(encoding="utf-8"))
            mutate(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")

    def test_unverified_kv_run_fails_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            first = sorted(root.rglob("metadata.json"))[0]

            def corrupt(payload):
                payload["kv"]["validation"]["result"] = "scan fold differs"

            self._mutate(first.parent, "metadata.json", corrupt)
            payload, _ = audit.audit(root, include_synthetic=True)
        self.assertEqual(payload["verdict"], "fail")
        self.assertGreaterEqual(payload["checks"]["verification_failures"], 1)

    def test_a_software_vulkan_device_fails_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            gpu_run = next(p for p in sorted(root.rglob("metadata.json"))
                           if "vulkan" in p.parent.name)

            def software_device(payload):
                payload["gpu"]["device_name"] = "llvmpipe (LLVM 19.1.0, 256 bits)"
                payload["gpu"]["driver_name"] = "llvmpipe"

            self._mutate(gpu_run.parent, "metadata.json", software_device)
            payload, _ = audit.audit(root, include_synthetic=True)
        self.assertEqual(payload["verdict"], "fail")
        self.assertGreaterEqual(payload["checks"]["forbidden_devices"], 1)

    def test_a_non_positive_duration_fails_the_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            raw = sorted(root.rglob("raw.csv"))[0]
            lines = raw.read_text(encoding="utf-8").splitlines()
            mutated = [lines[0]]
            for line in lines[1:]:
                cells = line.split(",")
                if len(cells) > 11 and cells[11] == "elapsed_ms":
                    cells[12] = "0"
                mutated.append(",".join(cells))
            raw.write_text("\n".join(mutated) + "\n", encoding="utf-8")
            payload, _ = audit.audit(root, include_synthetic=True)
        self.assertEqual(payload["verdict"], "fail")
        self.assertGreaterEqual(payload["checks"]["invalid_durations"], 1)

    def test_clock_drift_is_flagged_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            targets = sorted(root.rglob("metadata.json"))[:2]
            for path, mode, mhz in zip(targets, ("primary_only", "concurrent"),
                                       (3200.0, 2400.0)):
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["contention"] = {
                    "mode": mode, "scenario": "fixture", "set_index": 0,
                    "clocks_during_measured_window": {"samples": 100,
                                                      "cpu_freq_mean_mhz": mhz},
                }
                path.write_text(json.dumps(payload), encoding="utf-8")
            payload, _ = audit.audit(root, include_synthetic=True)
        findings = [f for f in payload["findings"] if f["check"] == "clock"]
        self.assertTrue(findings, "a 25 % clock drop must be flagged")
        self.assertIn("clock dropped", findings[0]["detail"])

    def test_summary_reports_fp16_decode_speedup_when_both_modes_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root)
            # Add a scalar-decode twin of one f16c run.
            source = next(p for p in sorted(root.rglob("metadata.json"))
                          if "cpu" in p.parent.name)
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload["kv"]["fp16_conv"] = "scalar"
            twin = source.parent.parent / (source.parent.name + "-scalar")
            twin.mkdir()
            payload["experiment"]["id"] = twin.name
            (twin / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")
            (twin / "raw.csv").write_text((source.parent / "raw.csv").read_text(encoding="utf-8"),
                                          encoding="utf-8")
            _, summary = audit.audit(root, include_synthetic=True)
        self.assertTrue(summary["fp16_decode"], "expected an f16c/scalar pair")
        first = next(iter(summary["fp16_decode"].values()))
        self.assertGreater(first["speedup"], 0.0)


if __name__ == "__main__":
    unittest.main()
