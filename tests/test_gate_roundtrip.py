"""Round-trip the *gate code* using isolated synthetic input; no training was executed."""
import hashlib
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from core import check, digest, file_hash, now, read, write
from check_cluster import aggregate
from preflight import attest, retained_files, steps, verify_ready
from resolve_config import resolve


class GateRoundTrip(unittest.TestCase):
    def test_serialized_success_then_required_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp)
            project=work/"project"
            out=work/"evidence"
            project.mkdir()
            out.mkdir()
            code=project/"train.py"
            code.write_text("# Test-only file hashed as a stand-in for the reviewed project hook.\n")
            def git(*argv):
                return subprocess.check_output(["git","-C",str(project),*argv],text=True).strip()
            git("init","-q")
            git("add","train.py")
            git("-c","user.name=Tester","-c","user.email=t@localhost","commit","-qm","fixture")
            review=out/"review.json"
            c=yaml.safe_load((ROOT/"examples/native-single-node/cluster.yaml").read_text())
            # L0 checks the shape of immutable identifiers; these hash only local fixture bytes.
            c.update(project_root=str(project),training_entrypoint="train.py",target_probe="train.py",
                     git_commit=git("rev-parse","HEAD"),framework_version="SIM",python_version="3.10",
                     gpu_type="SIM",gpu_architecture="9.0",driver_version="TEST",container_cuda_version="TEST",
                     base_image="example.invalid/test:base",base_image_digest="sha256:"+digest("fixture-base"),
                     training_image="example.invalid/test:train",training_image_digest="sha256:"+digest("fixture-train"),
                     uv_version="0.1.0",uv_wheel_sha256=digest("fixture-uv"),
                     uv_lock_path=str(ROOT/"assets/uv.lock"),wheelhouse_path=str(work),
                     heavy_deps_lock_path=str(ROOT/"assets/heavy-deps.lock.template"),compatibility_review=str(review))
            for key in ("dataset_path","checkpoint_path","log_path","local_scratch","output_dir"):
                c[key]=str(out/key)
            write(work/"cluster.yaml",c)
            e=resolve(work/"cluster.yaml")
            self.assertEqual(e["required_inputs"],[])
            c=e["config"]
            write(out/"resolved_config.json",e)
            write(review,{k:c[k] for k in ("gpu_architecture","driver_version","container_cuda_version","base_image_digest")} |
                         dict(supported=True,sources=["test-only"],reviewed_at=now()))
            h=c["node_list"][0]
            st={k:dict(path=c[k],exists=True,readable=True,writable=True) for k in
                ("dataset_path","checkpoint_path","log_path","local_scratch")}
            node=dict(hostname=h,timestamp=now(),driver_version="TEST",gpu_type="SIM",gpu_architecture="9.0",
                      gpus_per_node=1,gpu_health="fixture",storage=st,
                      gpus=[dict(name="SIM",compute_cap="9.0",driver_version="TEST")])
            checks=aggregate(c,[node])
            self.assertTrue(all(not row["required"] or row["status"]=="PASS" for row in checks))
            write(out/"cluster_checks.json",dict(config_hash=digest(c),timestamp=now(),nodes=[h],reports=[node],checks=checks))
            campaign="a"*32
            runtime=dict(architecture=[9,0],driver_version="TEST",framework_version="SIM",
                         cuda_runtime_version="TEST",python_version="3.10",python_executable="/sample-python",
                         pytorch_version="SIM",pytorch_cuda_version="TEST",nccl_version="TEST")
            binding=attest(c,out,runtime)
            checks=[check(key,"PASS","test fixture") for key in
                    ("L0.artifacts","L0.inputs","L0.render","L0.schema","L0.source","L0.skill","cluster")]
            envelope=dict(schema_version=1,run_id=campaign,readiness="TRAINING_READY",checks=checks,
                          config_hash=digest(c),timestamp=now(),level="L5",dry_run=False,
                          binding=binding,fingerprint=binding["fingerprint"],evidence_hashes={})
            for key,kind,n,g in steps(c,5):
                p=out/"probes"/campaign/key
                r=dict(rank=0,local_rank=0,world_size=1,gpu_uuid="fixture-device",hostname=h,probe=kind,runtime=runtime)
                if kind=="cuda" or key=="L5.target":
                    r["kernel_probes"]=dict(hooks={},builtins=[],precision="fp32",protected_snapshot_sha256=digest("fixture"),
                                            heavy_lock_sha256=file_hash(c["heavy_deps_lock_path"]),uv_lock_sha256=file_hash(c["uv_lock_path"]))
                if kind=="smoke":
                    r.update(resumed=True,precision="fp32",target_probe=file_hash(code),
                             optimizer_config_hash=hashlib.sha256(json.dumps(c["optimizer_config"],sort_keys=True).encode()).hexdigest())
                write(p/"rank-0.json",r)
                run=p/"llm-simulated"
                write(run/"run_meta.json",dict(run_status="SUCCEEDED",exit_code=0,kind=kind,run_id=run.name,world_size=1,end_time=now()))
                write(run/"launch_state.json",dict(world_size=1,hosts=[h],gpus=1,image=c["training_image"]+"@"+c["training_image_digest"]))
                write(run/"resolved_config.json",e)
                write(run/"jit-rank-0.json",dict(state="finished",allowed=False))
                checks.append(check(key,"PASS","test fixture"))
                for artifact in retained_files(p):
                    envelope["evidence_hashes"][str(artifact.relative_to(out))]=file_hash(artifact)
            write(out/"preflight.json",envelope)
            verify_ready(e,out)
            row=read(p/"rank-0.json")
            row["precision"]="fp16"
            write(p/"rank-0.json",row)
            with self.assertRaisesRegex(ValueError,"precision"):
                verify_ready(e,out)
            write(p/"rank-0.json",r)
            verify_ready(e,out)
            write(out/"preflight.json",{**envelope,"checks":[]})
            with self.assertRaisesRegex(ValueError,"mandatory"):
                verify_ready(e,out)
            write(out/"preflight.json",envelope)
            code.write_text("# changed")
            with self.assertRaisesRegex(ValueError,"hook|configuration"):
                verify_ready(e,out)


if __name__=="__main__":
    unittest.main()
