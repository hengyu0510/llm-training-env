"""CPU-only failure injection. Temporary reports exercise policy, never cluster acceptance."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest import mock

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import preflight as pf
from core import check, digest, file_hash, now, read, write

CFG=dict(num_nodes=1,gpus_per_node=1,node_list=["node-a"],parallelism_config={},max_test_nodes=1,
         max_test_gpus=1,validation_max_age_seconds=3600,required_checks=[],optional_checks=[])


class PreflightTests(unittest.TestCase):
    def test_scope_is_total(self):
        c=dict(CFG,num_nodes=8,gpus_per_node=8,max_test_gpus=4,max_test_nodes=2)
        stages=pf.steps(c,4)
        self.assertTrue(all(n*g<=4 for _,_,n,g in stages))
        self.assertIn(("L3.collective","collective",2,2),stages)
        self.assertNotIn("L5.target",[s[0] for s in stages])

    def test_cross_node_transport_is_data_path(self):
        self.assertEqual(pf.selected_transport("Bootstrap : Using eth0\nvia NET/IB/1/GDRDMA","roce",True),
                         ["IB/1/GDRDMA"])
        with self.assertRaises(ValueError):
            pf.selected_transport("NET/IB : Using mlx5_0\nvia NET/Socket/0","ib",False)
        with self.assertRaises(ValueError):
            pf.selected_transport("NET/IB : Using mlx5_0","roce",False)
        self.assertTrue(pf.selected_transport("via NET/Socket/0","tcp",False))

    def test_two_node_collective_uses_all_rank_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            c=dict(CFG,num_nodes=2,node_list=["a","b"],network_backend="tcp")
            for rank in range(4):
                host="ab"[rank//2]
                pid=200+rank
                metrics=[dict(op=op,bytes=size,bus_GBps=10,alg_GBps=10,latency_us=10)
                         for op in ("all_reduce","all_gather","reduce_scatter")
                         for size in (1024,1048576,4194304)]
                worker=dict(rank=rank,local_rank=rank%2,hostname=host,world_size=4,
                            runtime={},probe="collective",gpu_uuid=str(rank),metrics=metrics,
                            shared_storage="test-only",pid=pid)
                write(d/f"rank-{rank}.json",worker)
                (d/f"nccl.{host}.{pid}.log").write_text("via NET/Socket/0" if rank%2 else "via P2P")
            m=pf.validate_ranks(c,d,"collective",2,2)
            self.assertEqual(m["rank_count"],4)
            self.assertEqual(len(m["worst_rank_by_message"]),9)
            (d/"nccl.b.203.log").write_text("Bootstrap : Using Socket")
            with self.assertRaisesRegex(ValueError,"transport"):
                pf.validate_ranks(c,d,"collective",2,2)

    def test_worker_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            worker=dict(rank=0,local_rank=0,hostname="node-a",world_size=2,runtime={},probe="smoke",gpu_uuid="GPU-a")
            for k,v in [("world_size",4),("resumed",False)]:
                broken={**worker,k:v}
                write(d/"rank-0.json",broken)
                with self.assertRaises(ValueError):
                    pf.validate_ranks(CFG,d,"smoke",1,1)
            write(d/"rank-0.json",{**worker,"world_size":1,"resumed":False})
            with self.assertRaisesRegex(ValueError,"resume"):
                pf.validate_ranks(CFG,d,"smoke",1,1)
            write(d/"rank-0.json",{**worker,"world_size":1,"probe":"collective","metrics":[]})
            with self.assertRaisesRegex(ValueError,"message sizes"):
                pf.validate_ranks(CFG,d,"collective",1,1)

    def test_gate_requires_live_scoped_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            env=dict(config=CFG,required_inputs=[],conflicts=[])
            sim="a"*32
            binding=dict(environment_hash="test-only",fingerprint={"framework_version":"simulated"})
            report=dict(run_id=sim,config_hash=digest(CFG),readiness="TRAINING_READY",level="L5",
                        dry_run=False,timestamp=now(),checks=[],binding=binding,
                        fingerprint=binding["fingerprint"],evidence_hashes={})
            for key in ("L0.skill","L0.inputs","L0.render","L0.schema","L0.source","L0.artifacts","cluster"):
                report["checks"].append(check(key,"PASS","test fixture"))
            for key,kind,n,g in pf.steps(CFG,5):
                rel=Path("probes")/sim/key/"rank-0.json"
                record=dict(rank=0,local_rank=0,hostname="node-a",world_size=1,gpu_uuid="GPU-a",
                            probe=kind,resumed=True,target_probe="simulated",runtime={})
                write(d/rel,record)
                report["checks"].append(check(key,"PASS","test fixture"))
                report["evidence_hashes"][str(rel)]=file_hash(d/rel)
            write(d/"preflight.json",report)
            with mock.patch.object(pf,"static_checks",return_value=[]), \
                 mock.patch.object(pf,"verify_runtime"), mock.patch.object(pf,"verify_launch_receipt"), \
                 mock.patch.object(pf,"retained_files",side_effect=lambda folder:list(folder.glob("rank-*.json"))), \
                 mock.patch.object(pf,"attest",return_value=binding):
                pf.verify_ready(env,d)
                (d/rel).write_text(json.dumps({**record,"gpu_uuid":"GPU-changed"}))
                with self.assertRaisesRegex(ValueError,"changed"):
                    pf.verify_ready(env,d)
                (d/rel).unlink()
                with self.assertRaisesRegex(ValueError,"rank inventory"):
                    pf.verify_ready(env,d)
                report["checks"][0]["status"]="FAIL"
                write(d/"preflight.json",report)
                with self.assertRaises(ValueError):
                    pf.verify_ready(env,d)

    def test_real_file_binding_survives_json_and_detects_git_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"project"
            root.mkdir()
            subprocess.run(["git","init","-q",str(root)],check=True)
            project_file=root/"train.py"
            project_file.write_text("x = 1")
            subprocess.run(["git","-C",str(root),"add","train.py"],check=True)
            subprocess.run(["git","-C",str(root),"-c","user.name=Test","-c","user.email=test@localhost",
                            "commit","-qm","test fixture"],check=True)
            commit=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
            out=Path(tmp)/"reports"
            out.mkdir()
            review=out/"compat.json"
            cfg=dict(CFG,git_commit=commit,project_root=str(root),training_entrypoint="train.py",
                     parallel_framework="native",gpu_type="SIMULATED",gpu_architecture="X",
                     driver_version="test",container_cuda_version="sim",base_image_digest="sim",
                     compatibility_review=str(review))
            write(review,{k:cfg[k] for k in ("gpu_architecture","driver_version","container_cuda_version","base_image_digest")} |
                         dict(supported=True,sources=["fixture"],reviewed_at=now()))
            node=dict(hostname="node-a",timestamp=now(),driver_version="test",gpu_type="SIMULATED",
                      gpu_architecture="X",gpus_per_node=1,gpu_health="simulated",
                      gpus=[dict(name="SIMULATED",compute_cap="X",driver_version="test")])
            from check_cluster import aggregate
            write(out/"cluster_checks.json",dict(config_hash=digest(cfg),timestamp=now(),
                                                  reports=[node],checks=aggregate(cfg,[node])))
            binding=pf.attest(cfg,out,{})
            write(out/"binding.json",binding)
            self.assertEqual(pf.attest(cfg,out,{}),read(out/"binding.json"))
            project_file.write_text("x = 2")
            self.assertNotEqual(pf.attest(cfg,out,{}),binding)

    def test_edited_resolved_or_source_is_rejected(self):
        from resolve_config import resolve
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"cluster.yaml"
            src.write_text("project_name: original")
            envelope=resolve(src)
            pf.verify_source(envelope)
            envelope["config"]["project_name"]="modified"
            with self.assertRaisesRegex(ValueError,"differs"):
                pf.verify_source(envelope)
            src.write_text("project_name: changed")
            with self.assertRaisesRegex(ValueError,"changed"):
                pf.verify_source(envelope)

    def test_rank_json_without_launcher_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            write(d/"rank-0.json",{"resumed":True})
            with self.assertRaisesRegex(ValueError,"receipt"):
                pf.retained_files(d)
            meta=d/"llm-test"/"run_meta.json"
            write(meta,dict(run_status="CANCELLED",exit_code=130))
            write(meta.parent/"launch_state.json",{})
            write(meta.parent/"resolved_config.json",{"config":{}})
            with self.assertRaisesRegex(ValueError,"receipt"):
                pf.verify_launch_receipt({},d,"smoke",1,1)

    def test_runtime_requires_matching_driver_and_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            worker=dict(architecture=[9,0],driver_version="D",framework_version="F",cuda_runtime_version="C",
                        pytorch_version="T",nccl_version="N",pytorch_cuda_version="C",python_version="P",python_executable="/p")
            cfg=dict(project_root=tmp,driver_version="D",gpu_architecture="9.0",framework_version="F",container_cuda_version="C")
            write(d/"rank-0.json",{"runtime":worker})
            pf.verify_runtime(cfg,d,"collective",False)
            for key,val in (("architecture",[8,0]),("driver_version","old"),("nccl_version",None)):
                write(d/"rank-0.json",{"runtime":{**worker,key:val}})
                with self.assertRaises(ValueError):
                    pf.verify_runtime(cfg,d,"collective",False)

    def test_storage_ring_one_file_and_read_per_node(self):
        from smoke_train import leader_nonce
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            nodes=32
            for node in range(nodes):
                leader_nonce(path,"test",node,nodes,True)
            self.assertEqual(len(list(path.iterdir())),nodes)
            for node in range(nodes):
                leader_nonce(path,"test",node,nodes,False)
            # Node 1 cannot see the previous node's mount.
            isolated=path/"private"
            isolated.mkdir()
            leader_nonce(isolated,"test",1,nodes,True)
            with self.assertRaises(FileNotFoundError):
                leader_nonce(isolated,"test",1,nodes,False)

    def test_missing_proof_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            c=dict(CFG,num_nodes=2,node_list=["a","b"],max_test_nodes=1)
            e=dict(config=c,required_inputs=["training_image_digest"],conflicts=[])
            with mock.patch.object(pf,"static_checks",return_value=[check("L0.inputs","NOT_RUN","draft")]), \
                 mock.patch.object(pf,"attest",side_effect=FileNotFoundError("cluster_checks.json")), \
                 mock.patch.object(pf.subprocess,"run") as launch:
                report,code=pf.run(e,Path(tmp)/"resolved.json",out,"L5",True,False)
            # Level accepts L5 string in actual CLI.
            launch.assert_not_called()
            self.assertEqual(code,3)
            self.assertEqual(report["readiness"],"UNCONFIGURED")


if __name__=="__main__":
    unittest.main()
