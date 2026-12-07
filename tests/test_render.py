"""CPU-only fixtures exercising rendered launch plans and scheduler failure paths."""
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

S = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/"scripts"))
from core import digest
from launch import capabilities, commands, parser, state, supervise, launch
from launch_env import settings
from launch_node import rendezvous
from render_config import k8s_manifest, render


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)/"outputs with space"
        self.c=yaml.safe_load((S/"assets/cluster.yaml").read_text())
        # Synthetic digest of fixture bytes; this reference never reaches a registry.
        self.c.update(training_image="example.invalid/lab:test",training_image_digest="sha256:"+digest("fixture"),
                      scheduler="local",container_runtime="docker",project_root=str(S),gpus_per_node=2,
                      num_nodes=1,node_list=["gpu-a"],master_addr="127.0.0.1",master_port=29437,
                      training_python="/opt/llm/bin/python",rendezvous_id="fixture",walltime="00:20:00",
                      training_entrypoint="train.py",training_args=["--name","$(touch SHOULD_NOT_EXIST)","a b"],
                      max_test_nodes=2,max_test_gpus=4)
        self.e={"config":self.c,"sources":{},"required_inputs":[],"conflicts":[]}
        self.cfg=Path(self.tmp.name)/'resolved config.json'
        self.args=parser().parse_args(["--config",str(self.cfg),"--report-dir",str(self.out)])

    def test_render_wrapper_dry_plan_argv_and_help(self):
        self.cfg.write_text(json.dumps(self.e))
        render(self.e,self.cfg,self.out)
        data=subprocess.check_output([str(self.out/"launchers/local.sh"),"--dry-run"])
        plan=json.loads(data)
        self.assertEqual(plan["entry_argv"][1:],self.c["training_args"])
        self.assertEqual(plan["resource_scope"]["world_size"],2)
        self.assertFalse((self.out/plan["run_id"]).exists())
        for path in self.out.rglob("*.sh"):
            subprocess.run(["bash","-n",path],check=True)
        subprocess.run([self.out/"launchers/local.sh","--help"],check=True,stdout=subprocess.DEVNULL)

    def test_manifest_follows_target_and_rejects_drift(self):
        from image_support import load_toml
        self.c.update(python_deps=["demo==1.0"],python_version="3.10")
        render(self.e,self.cfg,self.out)
        project=load_toml(self.out/"pyproject.toml")["project"]
        self.assertEqual(project["dependencies"],["demo==1.0"])
        self.assertEqual(project["requires-python"],"==3.10.*")
        self.c["uv_lock_path"]=str(self.out/"uv.lock")
        self.c["python_deps"]=[]
        with self.assertRaisesRegex(ValueError,"dependencies disagree"):
            render(self.e,self.cfg,self.out)
    def test_secret_does_not_enter_templates_or_plan(self):
        self.c["training_args"]=["--api-key","fake-value"]
        with self.assertRaises(ValueError):
            render(self.e,self.cfg,self.out)
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            state(self.e,self.args,"test")

    def test_hca_filters_ports_and_tcp(self):
        self.c.update(network_backend="roce",rdma_devices=["mlx5_1","mlx5_10"],rdma_ports=[1,2],
                      socket_interfaces=["ib0","ib1"])
        e=settings(self.c)
        self.assertEqual(e["NCCL_IB_HCA"],"=mlx5_1:1,mlx5_10:2")
        self.assertEqual(e["NCCL_SOCKET_IFNAME"],"=ib0,ib1")
        self.assertNotIn("CUDA_VISIBLE_DEVICES",e)
        self.c.update(network_backend="tcp",rdma_devices=[],rdma_ports=[])
        self.assertEqual(settings(self.c)["NCCL_IB_DISABLE"],"1")

    def test_scope_permission_and_production_gate(self):
        self.args.probe="cuda"
        self.args.nodes=2
        with self.assertRaisesRegex(ValueError,"scope"):
            state(self.e,self.args,"test")
        self.args.nodes=None
        self.args.probe=None
        self.args.authorize_training=True
        self.cfg.write_text(json.dumps(self.e))
        with self.assertRaises((FileNotFoundError,ValueError)):
            launch(self.args)
        self.assertFalse(self.out.exists())

    def test_slurm_single_owner_and_plugin(self):
        self.c.update(scheduler="slurm",num_nodes=2,node_list=["gpu-a","gpu-b"],container_integration="pyxis",
                      allow_network_access=True)
        for layout,tasks in [("per_gpu",4),("per_node",2)]:
            self.c["slurm_layout"]=layout
            s=state(self.e,self.args,"test")
            _,jobs=commands(s)
            self.assertIn(f"--ntasks={tasks}",jobs[0])
            self.assertEqual(jobs[0].count("srun"),1)
        with patch.dict(os.environ,SLURM_JOB_ID="1",SLURM_JOB_NODELIST="gpu-[a,b]"), patch("launch.query",side_effect=["gpu-a\ngpu-b\n","plain Slurm"]):
            with self.assertRaisesRegex(ValueError,"Pyxis"):
                capabilities(s)

    def test_kubernetes_manifest_and_crd(self):
        self.c.update(scheduler="k8s",num_nodes=2,node_list=["gpu-a","gpu-b"],namespace="training",pvc_name="project",
                      pvc_mount_path="/shared",network_backend="roce",rdma_resource_name="rdma.example/hca")
        s=state(self.e,self.args,"test")
        doc=k8s_manifest(self.c,hosts=s["hosts"],gpus=2,name="fixture",state="/shared/state",timeout=30)
        for replica in doc["spec"]["pytorchReplicaSpecs"].values():
            pod=replica["template"]["spec"]
            c=pod["containers"][0]
            self.assertNotIn("hostNetwork",pod)
            self.assertEqual(c["resources"]["requests"],c["resources"]["limits"])
            self.assertEqual(c["resources"]["limits"],{"nvidia.com/gpu":2,"rdma.example/hca":1})
            self.assertEqual(c["command"],[self.c["training_python"],str(S/"scripts/launch_node.py"),"/shared/state"])
        self.assertEqual(doc["spec"]["pytorchReplicaSpecs"]["Worker"]["replicas"],1)
        with patch("launch.query",return_value=""):
            with self.assertRaisesRegex(ValueError,"CRD"):
                capabilities(s)

    def test_port_conflict_and_shared_retry(self):
        self.out.mkdir()
        s=state(self.e,self.args,"test")
        Path(s["execution_dir"]).mkdir()
        try:
            sock = socket.socket()
        except PermissionError:
            self.skipTest("sandbox disallows IP sockets; see simulated conflict test")
        with sock as occupied:
            occupied.bind(("127.0.0.1",0))
            port=occupied.getsockname()[1]
            s["config"]["master_port"]=port
            with self.assertRaisesRegex(ValueError,"bind"):
                rendezvous(s,True)
            s["config"]["port_attempts"]=8
            s["config"]["local_scratch"]=self.tmp.name
            result=rendezvous(s,True)
            self.assertGreater(result[1],port)
            self.assertEqual(result,rendezvous(s,False))

    def test_simulated_port_conflict(self):
        self.out.mkdir()
        s=state(self.e,self.args,"test")
        Path(s["execution_dir"]).mkdir()
        with patch("launch_node.socket.socket") as sock:
            sock.return_value.__enter__.return_value.bind.side_effect=OSError("busy")
            with self.assertRaisesRegex(ValueError,"bind"):
                rendezvous(s,True)
            self.assertFalse((Path(s["execution_dir"])/"endpoint.json").exists())

    def test_task_layout_starts_one_process_owner(self):
        import launch_node
        self.c.update(scheduler="slurm",container_integration="pyxis")
        env={"SLURMD_NODENAME":"gpu-a","SLURM_NODEID":"0","SLURM_LOCALID":"1","SLURM_PROCID":"1"}
        for layout in ("per_gpu","per_node"):
            self.c["slurm_layout"]=layout
            s=state(self.e,self.args,"test")
            path=Path(self.tmp.name)/"state.json"
            path.write_text(json.dumps(s))
            with patch.dict(os.environ,env), patch.object(sys,"argv",["launch_node",str(path)]), \
                 patch("launch_node.rendezvous",return_value=("127.0.0.1",12345)), \
                 patch("launch_node.os.chdir"), patch("launch_node.os.execv",side_effect=SystemExit) as execute:
                with self.assertRaises(SystemExit):
                    launch_node.main()
                cmd=execute.call_args.args[1]
                self.assertEqual(cmd.count("torch.distributed.run"),int(layout=="per_node"))
                if layout=="per_gpu":
                    self.assertEqual(os.environ["LOCAL_RANK"],"1")
                    self.assertEqual(os.environ["WORLD_SIZE"],"2")

    def test_launcher_child_failure_preserves_codes(self):
        s=state(self.e,self.args,"test")
        Path(s["execution_dir"]).mkdir(parents=True)
        rc=supervise(s,[[sys.executable,"-c","raise SystemExit(17)"],[sys.executable,"-c","import time;time.sleep(10)"]])
        self.assertEqual(rc,17)
        codes=json.loads((Path(s["execution_dir"])/"launcher_results.json").read_text())
        self.assertEqual(codes[0]["exit_code"],17)
        self.assertNotEqual(codes[1]["exit_code"],0)


if __name__ == "__main__":
    unittest.main()
