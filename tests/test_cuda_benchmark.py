#!/usr/bin/env python3
"""Test benchmark integrity with fake executables; does not claim GPU speed."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = ROOT / "bench/benchmark_cuda.py"
FAKE = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
serial = Path(sys.argv[0]).name == 'serial'
mode = os.environ.get('FAKE_MODE', '') if not serial else ''
n = int(sys.argv[1])
block = int(sys.argv[2]) if not serial else 0
tag = 'serial' if serial else 'cuda'
print(f'{tag} checksum {n + (mode == "wrong"):.6f}')
if mode == 'duplicate':
    print(f'{tag} checksum {n:.6f}')
if serial:
    print(f'serial n={n} time=0.040000 s', file=sys.stderr)
else:
    kind = Path(sys.argv[0]).name
    if mode == 'wrong_kernel':
        kind = 'global'
    print(f'cuda n={n} block={block} (32x{block//32}) kernel={kind} time=0.010000 s', file=sys.stderr)
    if mode != 'no_profile':
        print('cuda_profile kernel_seconds=0.004000000', file=sys.stderr)
    assert os.environ.get('HEAT_CUDA_PROFILE') == '1'
sys.exit(3 if mode == 'failure' else 0)
'''


class CUDABenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="se3082-cuda-collector-")
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        for name in ["serial", "global", "tiled"]:
            path = self.work / name
            path.write_text(FAKE, encoding="utf-8")
            path.chmod(0o755)
        self.output = self.work / "measurements.csv"

    def run_collector(self, mode="", extra=None):
        command = ["python3", str(COLLECTOR), "--n", "1024", "--blocks", "32", "128",
                   "--reps", "3", "--warmups", "1", "--serial", str(self.work/"serial"),
                   "--global-binary", str(self.work/"global"), "--tiled-binary", str(self.work/"tiled"),
                   "--output", str(self.output)] + (extra or [])
        env = os.environ.copy()
        env["FAKE_MODE"] = mode
        return subprocess.run(command, text=True, capture_output=True, env=env,
                              cwd=self.work, timeout=90)

    def test_warmups_repetitions_metadata_and_trial_csv_are_separate(self):
        course = self.work / "results/timings.csv"
        course.parent.mkdir()
        course.write_text("keep existing course samples\n", encoding="utf-8")
        run = self.run_collector(extra=["--require-profile"])
        self.assertEqual(run.returncode, 0, run.stderr)
        with self.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 15)
        for variant in ["serial", "global", "tiled"]:
            for block in ([0] if variant == "serial" else [32, 128]):
                selected = [r for r in rows if r["variant"] == variant and r["block"] == str(block)]
                self.assertEqual({r["repeat"] for r in selected}, {"1", "2", "3"})
                self.assertEqual(len(selected), 3)
        metadata = json.loads(self.output.with_suffix(".metadata.json").read_text())
        self.assertEqual(sum(r["phase"] == "warmup" for r in metadata["runs"]), 5)
        self.assertEqual(sum(r["phase"] == "measured" for r in metadata["runs"]), 15)
        self.assertEqual(set(metadata["binary_sha256"]), {"serial", "global", "tiled"})
        self.assertEqual(course.read_text(), "keep existing course samples\n")
        tiled = next(r for r in rows if r["variant"] == "tiled" and r["block"] == "128")
        self.assertEqual([tiled[k] for k in ["block_x", "block_y", "grid_x", "grid_y", "shared_bytes"]],
                         ["32", "4", "1", "8", "1632"])
        self.assertIn("speedup=4.000x", run.stdout)

    def test_nonzero_exit_never_becomes_a_timing_sample(self):
        run = self.run_collector("failure")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("exited 3", run.stderr)
        self.assertFalse(self.output.exists())

    def test_checksum_mismatch_and_duplicate_output_are_rejected(self):
        for mode in ["wrong", "duplicate"]:
            with self.subTest(mode=mode):
                run = self.run_collector(mode)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(self.output.exists())

    def test_required_device_timing_cannot_be_silently_missing(self):
        run = self.run_collector("no_profile", ["--require-profile"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("required device-event timing", run.stderr)
        self.assertFalse(self.output.exists())

    def test_baseline_can_be_measured_without_device_profile(self):
        run = self.run_collector("no_profile")
        self.assertEqual(run.returncode, 0, run.stderr)
        with self.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(r["kernel_seconds"] == "" for r in rows))

    def test_existing_results_are_preserved(self):
        self.output.write_text("existing results\n", encoding="utf-8")
        run = self.run_collector()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("output exists", run.stderr)
        self.assertEqual(self.output.read_text(), "existing results\n")

    def test_wrong_kernel_cannot_be_mislabeled_as_tiled(self):
        run = self.run_collector("wrong_kernel")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("requested kernel", run.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
