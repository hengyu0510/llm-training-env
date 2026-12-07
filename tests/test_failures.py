"""Controlled CPU failure injection. Never exports a production readiness report."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from core import exit_checks,read,write
from check_cluster import aggregate
from diagnose import diagnose
from preflight import verify_ready

class FailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        n=read(ROOT/"tests/fixtures/node.json")
        self.nodes=[n,copy.deepcopy(n)]
        self.nodes[1].update(hostname="node-b")
        self.nodes[1]["gpus"][0]["uuid"]="fixture-gpu-b"
        self.cfg=yaml.safe_load((ROOT/"assets/cluster.yaml").read_text())
        self.cfg.update({k:n[k] for k in ["driver_version","gpus_per_node","gpu_type","gpu_architecture"]})
        self.cfg.update(num_nodes=2,node_list=["node-a","node-b"],container_cuda_version="test-runtime",
                     compatibility_review=str(self.out/"review.json"),base_image_digest="fixture-only",
                     dataset_path="/fixture/data",checkpoint_path="/fixture/ckpt",log_path="/fixture/log",
                     network_backend="tcp")
        review={k:self.cfg[k] for k in ["driver_version","gpu_architecture","container_cuda_version","base_image_digest"]}
        write(self.cfg["compatibility_review"],dict(review,supported=True,sources=["test://matrix"],reviewed_at="fixture"))
    def rows(self):return aggregate(self.cfg,self.nodes)
    def test_uuid_tcp_without_rdma(self):
        for n in self.nodes:n.update(rdma=[],modules=[],rdma_device_nodes="")
        self.assertEqual(exit_checks(self.rows()),0)
    def test_dmabuf_does_not_need_peermem(self):
        self.cfg.update(network_backend="roce",gpudirect_rdma=True,rdma_implementation="dmabuf")
        self.assertEqual(exit_checks(self.rows()),0)
    def test_driver_count_storage_membership(self):
        for k,v,id in (("driver_version","fixture-other","driver_version"),("gpus_per_node",4,"gpus_per_node"),("storage",{},"checkpoint_path")):
            with self.subTest(k=k):
                old=self.nodes[1][k];self.nodes[1][k]=v
                self.assertTrue(any(r["check_id"]==id and r["status"] in ("FAIL","NOT_RUN") for r in self.rows()))
                self.assertNotEqual(exit_checks(self.rows()),0);self.nodes[1][k]=old
        self.nodes[0]["storage"]["log_path"]["writable"]=False
        self.assertTrue(any(r["check_id"]=="log_path" and r["status"]=="FAIL" for r in self.rows()))
        self.nodes.pop()
        self.assertTrue(any(r["check_id"]=="node_membership" and r["status"]=="FAIL" for r in self.rows()))
    def test_minimum_resource_budgets_and_cgroup(self):
        self.cfg.update(cpu_cores_per_node=16,memory_per_node="128 GiB",gpu_memory="80 GB")
        for node in self.nodes:
            node.update(memory_kib=256*1024**2,cpu_cores_per_node=32)
            node["gpus"][0]["memory_mib"]=81920
        self.assertEqual(exit_checks(self.rows()),0)
        self.nodes[0].update(cgroup_memory_limit_bytes=64*1024**3,cpu_cores_per_node=8)
        self.nodes[0]["gpus"][0]["memory_mib"]=40960
        failed={r["check_id"] for r in self.rows() if r["status"]=="FAIL"}
        self.assertTrue({"allocated_cpu_count","available_node_memory_bytes","smallest_gpu_memory_bytes"}<=failed)
        self.nodes[1]["gpus"][0]["memory_mib"]="N/A"
        self.assertTrue(any(r["check_id"]=="smallest_gpu_memory_bytes" and r["status"]=="NOT_RUN" for r in self.rows()))

    def test_selected_active_rails_and_per_link_rates(self):
        self.cfg.update(network_backend="roce",nic_link_speed="200 Gbps",num_network_rails=2,
                        rdma_devices=["mlx5_1","mlx5_10"],rdma_ports=[1,1])
        for node in self.nodes:
            original=node["rdma"][0]
            original["rate"]="200 Gb/sec (4X HDR)"
            node["rdma"].append(dict(original,device="mlx5_10"))
            node["rail_map"]={"mlx5_1:1":"fabric-a","mlx5_10:1":"fabric-b"}
            node["verbs_devices"]=[dict(device=p["device"],accessible=True) for p in node["rdma"]]
        self.assertEqual(exit_checks(self.rows()),0)
        self.nodes[0]["rail_map"]["mlx5_10:1"]="fabric-a"
        self.nodes[0]["rdma"][1]["rate"]="100 Gb/sec (4X EDR)"
        self.nodes[0]["verbs_devices"][0]["accessible"]=False
        self.nodes[1]["rdma"][1]["state"]="INACTIVE"
        failures={r["check_id"] for r in self.rows() if r["status"]=="FAIL"}
        self.assertTrue({"network_rails","nic_link_speed","verbs_access","rdma_port"}<=failures)
        self.nodes[0]["rail_map"].clear()
        self.assertTrue(any(r["check_id"]=="network_rails" and r["status"]=="NOT_RUN" for r in self.rows()))

    def test_unavailable_ecc_and_nonzero_hardware_error(self):
        self.nodes[0]["gpu_health"]="SRAM Uncorrectable : N/A"
        self.nodes[1]["gpu_health"]="DRAM Uncorrectable : 1"
        rows=[r for r in self.rows() if r["check_id"]=="gpu_health"]
        self.assertEqual([r["status"] for r in rows],["NOT_RUN","FAIL"])
        self.assertFalse(rows[0]["required"])

    def test_attached_image_runtime_difference_and_missing_report(self):
        evidence={k:"fixture" for k in ("software_hash","training_image_digest","uv_lock_hash","heavy_deps_hash",
                     "protected_deps_hash","python_executable","pytorch_version","cuda_runtime_version","nccl_version")}
        evidence["base_image_digest"]=self.cfg["base_image_digest"]
        self.nodes[0]["runtime_fingerprint"]=evidence
        self.assertNotEqual(exit_checks(self.rows()),0)
        self.nodes[1]["runtime_fingerprint"]=dict(evidence)
        self.assertEqual(exit_checks(self.rows()),0)
        self.nodes[1]["runtime_fingerprint"]["pytorch_version"]="different"
        self.assertTrue(any(r["check_id"]=="runtime.pytorch_version" and r["status"]=="FAIL" for r in self.rows()))

    def test_tcp_speed_units_and_clock_diagnostics(self):
        self.cfg.update(nic_link_speed="10 Gb/s",socket_interfaces=["eth0"])
        for n in self.nodes:
            n["nics"][0]["speed_mbps"]="10000"
            n["ntp_synchronized"]="no"
        self.assertEqual(exit_checks(self.rows()),0)
        self.assertTrue(any(r["check_id"]=="time_sync" and r["status"]=="WARN" for r in self.rows()))
        self.nodes[1]["nics"][0]["speed_mbps"]="-1"
        self.assertTrue(any(r["check_id"]=="nic_link_speed" and r["status"]=="NOT_RUN" for r in self.rows()))

    def test_wrong_link_and_missing_device(self):
        self.cfg.update(network_backend="ib",rdma_devices=["mlx5_1"])
        self.assertEqual(exit_checks(self.rows()),1)
        self.cfg.update(network_backend="roce",rdma_devices=["absent"])
        self.assertEqual(exit_checks(self.rows()),1)
    def test_unsupported_review(self):
        rev=read(self.cfg["compatibility_review"]);rev["supported"]=False;write(self.cfg["compatibility_review"],rev)
        self.assertTrue(any(r["check_id"]=="cuda_matrix" and r["status"]=="FAIL" for r in self.rows()))
    def test_unvalidated_never_launches(self):
        with self.assertRaises((OSError,ValueError,KeyError)):
            verify_ready({"config":self.cfg,"required_inputs":[],"conflicts":[]},self.out)
    def test_node_import_rejects_secret_before_output(self):
        import subprocess
        out=self.out/"report"
        node=self.nodes[0]|{"external":{"api_key":"fixture-private-value"}}
        write(self.out/"import.json",node)
        write(self.out/"resolved.json",{"config":self.cfg})
        result=subprocess.run([sys.executable,str(ROOT/"scripts/check_cluster.py"),"--config",str(self.out/"resolved.json"),"--reports",str(self.out/"import.json"),"--report-dir",str(out)],capture_output=True)
        self.assertEqual(result.returncode,2)
        self.assertNotIn(b"fixture-private-value",result.stdout+result.stderr)
        self.assertFalse(out.exists())
    def test_diagnosis_avoids_leaking_log_contents(self):
        p=self.out/"node-a.log";p.write_text("NCCL collective timeout password=fixture-confidential\n")
        data=diagnose([p]);self.assertEqual(data["status"],"MATCHES")
        self.assertEqual(data["findings"][0]["evidence"][0]["line"],1)
        self.assertNotIn("fixture-confidential",json.dumps(data))

