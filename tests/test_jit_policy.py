"""CPU-only behavioral tests for the launch-time compilation policy."""
import os
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from jit_policy import CACHES, block_compiler_events, changes, configure, inventory, check_warm_scope


class JITPolicy(unittest.TestCase):
    def test_forbidden_compiler_and_unwritable_paths(self):
        env={}
        configure({},Path("."),env,0,warmup=lambda *a:self.fail())
        for path in env.values():
            with self.assertRaises(OSError):
                Path(path).mkdir(parents=True,exist_ok=True)
        with self.assertRaises(PermissionError):
            block_compiler_events("subprocess.Popen",("/usr/bin/ninja",))
        block_compiler_events("subprocess.Popen",("/usr/bin/hostname",))

    def test_warm_once_then_private_rank_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=dict(allow_runtime_jit=True,project_root=tmp,jit_warmup_probe="shapes.py",test_timeout_seconds=10)
            c.update({k:"fixture" for k in ("training_image_digest","driver_version","gpu_architecture","git_commit")})
            (root/"shapes.py").write_text("# synthetic CPU probe")
            roots={k:str(root/k) for k in CACHES}
            calls=[]
            for rank in (0,1):
                env=dict(roots)
                def warmup(_path,_context):
                    calls.append(rank)
                    (Path(env["TRITON_CACHE_DIR"])/"compiled").write_text("fixture")
                caches,meta=configure(c,root/"run",env,rank,warmup=warmup)
                self.assertEqual((caches["TRITON_CACHE_DIR"]/"compiled").read_text(),"fixture")
                self.assertEqual(meta["warmup"]["cache_changes"]["added_or_modified"],1)
                before=inventory(caches)
                (caches["TRITON_CACHE_DIR"]/f"rank-{rank}").touch()
                self.assertEqual(changes(before,inventory(caches))["added_or_modified"],1)
                self.assertFalse((caches["TRITON_CACHE_DIR"]/f"rank-{1-rank}").exists())
            self.assertEqual(calls,[0])

    def test_postwarm_shape_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile=Path(tmp)/"warm.py"
            profile.write_text('def allow_cache_change(backend, relative_path, config):\n    return relative_path == "timing.json"\n')
            c={"project_root":tmp,"jit_warmup_probe":"warm.py"}
            check_warm_scope(c,{},{("cache","timing.json"):(3,4)})
            with self.assertRaisesRegex(ValueError,"unapproved"):
                check_warm_scope(c,{},{("cache","unexpected.cubin"):(5,6)})

    def test_worker_entrypoint_honors_argv_and_rejects_compiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            entry=root/"train.py"
            entry.write_text('import sys\nassert sys.argv[1:]==["a b", "$literal"]\n')
            state=root/"state.json"
            state.write_text(json.dumps(dict(config={"allow_runtime_jit":False},execution_dir=tmp,
                                             entry=["train.py","a b","$literal"])))
            cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/"scripts/jit_policy.py"),str(state)]
            env=dict(os.environ,LOCAL_RANK="0",RANK="0")
            subprocess.run(cmd,env=env,cwd=root,check=True,timeout=10)
            evidence=root/"jit-rank-0.json"
            self.assertEqual(json.loads(evidence.read_text())["state"],"finished")
            entry.write_text('import subprocess\nsubprocess.run(["nvcc","-c","fixture.cu"])\n')
            proc=subprocess.run(cmd,env=env,cwd=root,capture_output=True,text=True,timeout=10)
            self.assertNotEqual(proc.returncode,0)
            self.assertIn("allow_runtime_jit=false",proc.stderr)
            self.assertEqual(json.loads(evidence.read_text())["state"],"failed")

    def test_denied_profile_outside_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=dict(allow_runtime_jit=True,project_root=tmp,jit_warmup_probe="../unreviewed.py")
            with self.assertRaisesRegex(ValueError,"project-local"):
                configure(c,Path(tmp),{},0,warmup=lambda *a:self.fail())
