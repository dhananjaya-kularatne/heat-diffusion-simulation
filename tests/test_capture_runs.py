#!/usr/bin/env python3
"""Check evidence integrity using fake solvers, without claiming GPU execution."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_cpu_benchmark import PROGRAM, LAUNCHER
from test_cuda_benchmark import FAKE

ROOT=Path(__file__).resolve().parents[1]


class ExecutionCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work=Path(self.temp.name)
        for name,source in [('serial',PROGRAM),('openmp',PROGRAM),('mpi',PROGRAM),('cuda',FAKE.replace("kind = Path(sys.argv[0]).name", "kind = 'global'")),('launcher',LAUNCHER)]:
            path=self.work/name
            path.write_text(source)
            path.chmod(0o755)

    def run_capture(self, mode='', impl='cpu'):
        env=os.environ.copy()
        env.pop('MPIEXEC_FLAGS',None)
        env.update(MPIEXEC=str(self.work/'launcher'),FAKE_MODE=mode)
        return subprocess.run(['python3',str(ROOT/'bench/capture_runs.py'),'--impl',impl,'--n','1024',
                               '--binary-dir',str(self.work),'--output',str(self.work/'capture')],
                              env=env,text=True,capture_output=True,timeout=60)

    def test_cpu_records_every_configuration_and_preserves_dataset(self):
        before=(ROOT/'results/timings.csv').read_bytes()
        run=self.run_capture()
        self.assertEqual(run.returncode,0,run.stderr)
        data=json.loads((self.work/'capture/execution.json').read_text())
        self.assertTrue(data['complete'])
        self.assertTrue(data['course_csv_unchanged'])
        self.assertEqual(len(data['runs']),11)
        self.assertEqual([r['sample']['config'] for r in data['runs'][1:6]],[1,2,4,8,16])
        self.assertEqual((ROOT/'results/timings.csv').read_bytes(),before)

    def test_existing_evidence_cannot_be_overwritten(self):
        path=self.work/'capture'
        path.mkdir()
        (path/'keep').write_text('original')
        run=self.run_capture()
        self.assertNotEqual(run.returncode,0)
        self.assertEqual((path/'keep').read_text(),'original')

    def test_wrong_team_and_nonzero_exit_leave_incomplete_evidence(self):
        for mode in ['wrong_omp_count','failure']:
            with self.subTest(mode=mode):
                if (self.work/'capture').exists():
                    # Only remove files generated inside this test's temporary directory.
                    for p in (self.work/'capture').iterdir(): p.unlink()
                    (self.work/'capture').rmdir()
                run=self.run_capture(mode)
                self.assertNotEqual(run.returncode,0)
                data=json.loads((self.work/'capture/execution.json').read_text())
                self.assertFalse(data['complete'])
                self.assertTrue(data['course_csv_unchanged'])

    def test_cuda_keeps_six_configs_and_profile_separate(self):
        # The CUDA fake uses a different checksum convention; serial matches it.
        (self.work/'serial').write_text(FAKE)
        run=self.run_capture(impl='cuda')
        self.assertEqual(run.returncode,0,run.stderr)
        data=json.loads((self.work/'capture/execution.json').read_text())
        self.assertTrue(data['complete'])
        self.assertEqual([r['sample']['block'] for r in data['runs'][1:]],[32,64,128,256,512,1024])
        self.assertEqual(len(data['runs']),7)


if __name__=='__main__': unittest.main(verbosity=2)
