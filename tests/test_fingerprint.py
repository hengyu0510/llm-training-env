import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import jsonschema
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from collect_run_meta import start,finish,git_state
from compare_env import compare
from core import read
from fingerprint import make_fingerprint

class ReproTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.t=Path(self.tmp.name)
        self.c=yaml.safe_load((ROOT/"assets/cluster.yaml").read_text())
    def test_stability_and_revalidation(self):
        lock=self.t/"uv.lock";lock.write_text("fixture-before")
        self.c["uv_lock_path"]=str(lock)
        a=make_fingerprint(self.c,{"hostname":"a"})
        b=make_fingerprint(dict(reversed(list(self.c.items()))),{"hostname":"b","timestamp":9})
        self.assertEqual(a,b)
        jsonschema.validate(a,read(ROOT/"assets/schemas/environment_fingerprint.schema.json"))
        lock.write_text("fixture-after");c=make_fingerprint(self.c)
        self.assertNotEqual(a["environment_hash"],c["environment_hash"])
        self.c["training_args"]=["--changed"];d=make_fingerprint(self.c)
        self.assertNotEqual(d["experiment_hash"],c["experiment_hash"])
        self.assertEqual(d["environment_hash"],c["environment_hash"])
    def test_git_staged_unstaged_untracked_metadata_and_archive(self):
        repo=self.t/"repo";repo.mkdir()
        def git(*args):
            subprocess.run(["git","-C",str(repo),*args],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        git("init");p=repo/"main.py";p.write_text("a=1\n");git("add",".");git("-c","user.name=Fixture","-c","user.email=test@example.invalid","commit","-m","fixture")
        clean=git_state(repo);self.assertFalse(clean[1])
        p.write_text("a=2\n");unstaged=git_state(repo);git("add",".");staged=git_state(repo)
        (repo/"new.py").write_text("x=4\n");untracked=git_state(repo)
        self.assertTrue(all(r[1] for r in [staged,unstaged,untracked]))
        self.assertEqual(len({r[2] for r in [clean,staged,unstaged,untracked]}),4)
        self.c["project_root"]=str(repo);run=self.t/"run"
        meta=start({"config":self.c},run,"test-run")
        self.assertTrue(Path(meta["source_snapshot_path"]).is_file())
        finish(run,meta,130)
        saved=read(run/"run_meta.json");self.assertEqual(saved["run_status"],"CANCELLED")
        jsonschema.validate(saved,read(ROOT/"assets/schemas/run_meta.schema.json"))
    def test_external_argv_secret(self):
        a={"training_args":["--api-key","fixture-sensitive-a"]}
        b={"training_args":["--api-key","fixture-sensitive-b"]}
        self.assertNotIn("fixture-sensitive",json.dumps(compare(a,b)))
    def test_diff_classification(self):
        rows=compare({"gpus":[{"uuid":"a"}],"driver_version":"x"},{"gpus":[{"uuid":"b"}],"driver_version":"y"})
        self.assertTrue(any(r["potential_abi_break"] and r["required_revalidation"] for r in rows))
        self.assertTrue(any(r["classification"]=="Expected Difference" and not r["required_revalidation"] for r in rows))

