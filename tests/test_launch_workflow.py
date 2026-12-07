"""Forward-test the public CLI and real CPU child supervision in isolated scratch."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from launch import kubernetes_run, supervise
from resolve_config import resolve


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace=Path(self.temp.name)
        self.cwd=ROOT

    def fixture(self, example):
        """Populate planning-only references. No registry artifacts are asserted."""
        cfg=yaml.safe_load((ROOT/"examples"/example/"cluster.yaml").read_text())
        base=(self.workspace/"synthetic-base")
        image=(self.workspace/"synthetic-image")
        for path in (base,image):
            path.write_bytes(path.name.encode())
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        cfg.update(base_image_digest="sha256:"+sha(base),training_image_digest="sha256:"+sha(image),
                   base_image="registry.invalid/base:fixture",project_root=str(ROOT),
                   git_commit="1"*40,framework_version="fixture",python_version="3.10",
                   gpu_type=cfg["gpu_type"] or "fixture",gpu_architecture=cfg["gpu_architecture"] or "fixture",
                   container_cuda_version="fixture",driver_version="fixture",uv_version="fixture")
        if cfg.get("runtime_image_path"):
            cfg.update(runtime_image_path=str(image),runtime_image_sha256=sha(image),
                       runtime_image_source_digest=cfg["training_image_digest"])
        path=self.workspace/(example+".yaml")
        path.write_text(yaml.safe_dump(cfg))
        result=resolve(path)
        self.assertFalse(result["required_inputs"],result["required_inputs"])
        self.assertFalse(result["conflicts"])
        return path

    def test_four_scheduler_public_plans(self):
        for profile in ("native-single-node","megatron-slurm","deepspeed-k8s","fsdp-ssh"):
            with self.subTest(profile=profile):
                config=self.fixture(profile)
                report=self.workspace/profile
                sp.run([sys.executable,"scripts/skillctl.py","generate","--config",config,
                        "--report-dir",report],cwd=self.cwd,stdout=sp.PIPE,check=True)
                cli=[sys.executable,"scripts/launch.py","--config",report/"resolved_config.json","--report-dir",report]
                plan=json.loads(sp.check_output(cli,cwd=self.cwd))
                self.assertGreaterEqual(plan["resource_scope"]["world_size"],1)
                self.assertFalse(Path(plan["output"]).exists())
                for lock in ("/shared/env/uv.lock","/shared/env/heavy-deps.lock"):
                    self.assertIn([lock,True],plan["mounts"])
                denied=sp.run(cli+["--authorize-training"],cwd=self.cwd,stdout=sp.PIPE,stderr=sp.PIPE)
                self.assertEqual(denied.returncode,2,denied.stderr)
                self.assertFalse(list(report.glob("llm-*")))
                if profile=="deepspeed-k8s":
                    self.assertEqual(plan["manifest"]["kind"],"PyTorchJob")

    def test_cancelled_run_writes_metadata(self):
        config=self.fixture("native-single-node")
        resolved=self.workspace/"resolved.json"
        resolved.write_text(json.dumps(resolve(config)))
        report=self.workspace/"reports"
        # Replace dispatch with one inert CPU child. Ctrl-C, cleanup and metadata
        # use the real coordinator; no cluster, Docker socket or GPU is contacted.
        program = """
import sys,signal
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import launch
launch.commands=lambda state:([], [[sys.executable,'-c','import time;time.sleep(40)']])
def interrupt(signum,frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGINT,interrupt)
try:
    launch.launch(launch.parser().parse_args(sys.argv[1:]))
except KeyboardInterrupt:
    sys.exit(130)
"""
        proc=sp.Popen([sys.executable,"-c",program,"--config",resolved,"--report-dir",report,
                       "--authorize-validation","--probe","cuda"],cwd=self.cwd,stderr=sp.PIPE)
        try:
            for _ in range(300):
                if proc.poll() is not None or list(report.glob("*/launcher-0.log")):
                    break
                time.sleep(.02)
            self.assertTrue(list(report.glob("*/launcher-0.log")))
            proc.send_signal(signal.SIGINT)
            _,err=proc.communicate(timeout=12)
            self.assertEqual(proc.returncode,130,err)
            metadata=json.loads(next(report.glob("*/run_meta.json")).read_text())
            self.assertEqual(metadata["run_status"],"CANCELLED")
            self.assertEqual(metadata["exit_code"],130)
            self.assertIsNotNone(metadata["end_time"])
            self.assertTrue(list(report.glob("*/cancelled.json")))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

    def test_kubernetes_deadline_and_cancellation(self):
        state={"run_id":"llm-unit-fixture","timeout":0,"execution_dir":str(self.workspace)}
        with patch("launch.query",return_value="job-created"),patch("launch.sp.run") as stop:
            with self.assertRaises(TimeoutError):
                kubernetes_run(state,["kubectl","create","-f","manifest"])
            command=stop.call_args.args[0]
            self.assertEqual(command,["kubectl","delete","pytorchjob","llm-unit-fixture","--wait=false"])

    def test_ssh_disconnect_cancels_even_without_live_clients(self):
        s={"hosts":["cpu.invalid"],"scheduler":"ssh","execution_dir":str(self.workspace),
           "timeout":3,"run_id":"llm-fixture","state_path":str(self.workspace/"manifest")}
        with patch("launch.sp.run",return_value=sp.CompletedProcess([],255)) as cancel:
            result=supervise(s,[[sys.executable,"-c","raise SystemExit(255)"]])
        self.assertEqual(result,255)
        self.assertIn("--cancel",cancel.call_args.args[0][-1])
        evidence=json.loads((self.workspace/"remote-cancellation.json").read_text())
        self.assertFalse(evidence[0]["confirmed"])


if __name__=="__main__":
    unittest.main()
