"""CPU tests for image identity, manifests, frozen application installation and ABI protection."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from check_dependencies import snapshot
from image_pipeline import check_manifest_text, inspect_archive, validate_inputs, verify_base, stage
from image_support import load_toml
from install_image import install_application, verify_lock


def fixture_wheel(dir_, name, version):
    f = dir_/f"{name}-{version}-py3-none-any.whl"
    info = name+"-"+version+".dist-info/"
    content = {name+"/__init__.py":f"VERSION={version!r}\n",
               info+"METADATA":f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
               info+"WHEEL":"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    with zipfile.ZipFile(f,"w") as z:
        for path,value in content.items():
            z.writestr(path,value)
        z.writestr(info+"RECORD","".join(p+",,\n" for p in [*content,info+"RECORD"]))
    return f


class ImmutableBuild(unittest.TestCase):
    def test_protected_pin_conflicts(self):
        protected = {"torch":{"version":"2.0"}}
        verify_lock(protected,{"package":[{"name":"torch","version":"2.0"}]}, {})
        with self.assertRaisesRegex(ValueError,"conflict"):
            verify_lock(protected,{"package":[{"name":"torch","version":"2.1"}]}, {})
        with self.assertRaisesRegex(ValueError,"source"):
            verify_lock(protected,{"package":[]},{"tool":{"uv":{"sources":{"torch":{"git":"unreviewed"}}}}})

    def test_missing_digest_or_lock(self):
        with self.assertRaisesRegex(ValueError,"uv_lock_path"):
            validate_inputs({"config":{},"required_inputs":["uv_lock_path"]})
        with self.assertRaisesRegex(ValueError,"digest"):
            validate_inputs({"config":{"base_image":"base:pin","training_image":"image:test"}})

    def test_archived_oci_content_is_hashed(self):
        files = {}
        def add(obj, media):
            raw=json.dumps(obj).encode()
            digest=hashlib.sha256(raw).hexdigest()
            files["blobs/sha256/"+digest]=raw
            return {"digest":"sha256:"+digest,"size":len(raw),"mediaType":media}
        conf=add({"os":"linux","architecture":"arm64"},"application/vnd.oci.image.config.v1+json")
        desc=add({"schemaVersion":2,"config":conf,"layers":[]},"application/vnd.oci.image.manifest.v1+json")
        files["index.json"]=json.dumps({"schemaVersion":2,"manifests":[desc]}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.tar"
            def archive():
                with tarfile.open(path,"w") as tar:
                    for name,data in files.items():
                        inf=tarfile.TarInfo(name)
                        inf.size=len(data)
                        tar.addfile(inf,io.BytesIO(data))
            archive()
            result=inspect_archive(path, desc["digest"], "linux/arm64")
            self.assertNotEqual(result["image_config_digest"],result["training_image_digest"])
            with self.assertRaisesRegex(ValueError,"platform"):
                inspect_archive(path, desc["digest"],"linux/amd64")
            files["blobs/sha256/"+conf["digest"][7:]]=b'{}'
            archive()
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                inspect_archive(path,desc["digest"],"linux/arm64")

    def test_reviews_and_build_inputs_are_stage_specific(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=yaml.safe_load((ROOT/"assets/cluster.yaml").read_text())
            # All identities here belong to this synthetic CPU-side context only.
            digest="sha256:"+hashlib.sha256(b"base fixture").hexdigest()
            uvwheel=fixture_wheel(root,"uv","0.12.13")
            c.update(project_root=tmp,base_image_digest=digest,uv_lock_path="uv.lock",wheelhouse_path=".",
                     uv_version="0.12.13",python_version="3.10",base_image="example.invalid/base:fixed",
                     training_image="example.invalid/derived:fixed",gpu_architecture="8.0",
                     driver_version="fixture",container_cuda_version="fixture",target_platform="linux/amd64",
                     compatibility_review="review.json",heavy_deps_lock_path="heavy-deps.lock",
                     uv_wheel_sha256=hashlib.sha256(uvwheel.read_bytes()).hexdigest())
            review={k:c[k] for k in ("base_image_digest","gpu_architecture","driver_version","container_cuda_version")}
            review.update(supported=True,sources=["https://docs.nvidia.com/deploy/cuda-compatibility/"],reviewed_at="2025-01-01")
            (root/"review.json").write_text(json.dumps(review))
            doc={"config":c,"conflicts":[],"required_inputs":["training_image_digest","runtime_image_sha256","node_list"]}
            validate_inputs(doc)
            with self.assertRaises(FileNotFoundError):
                stage(c,root/"missing")
            for filename in ("pyproject.toml","uv.lock"):
                shutil.copyfile(ROOT/"assets"/filename,root/filename)
            shutil.copyfile(ROOT/"assets/heavy-deps.lock.template",root/"heavy-deps.lock")
            (root/"secret.txt").write_text("secret fixture omitted")
            stage(c,root/"ctx")
            self.assertFalse(list((root/"ctx").rglob("secret.txt")))
            self.assertTrue((root/"ctx/artifacts"/uvwheel.name).is_file())
            review["driver_version"]="another"
            (root/"review.json").write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,"review"):
                validate_inputs(doc)
            with patch("image_pipeline.subprocess.check_output",return_value=json.dumps([{"RepoDigests":["repo@"+digest],"Os":"linux","Architecture":"arm64","Id":"fixture"}])):
                with self.assertRaisesRegex(ValueError,"platform"):
                    verify_base(c,False)

    def test_manifest_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"uv.lock"
            for value in ['https://user:secret@registry.local/simple','https://registry.local/?token=fake_token']:
                f.write_text('url = "'+value+'"')
                with self.assertRaisesRegex(ValueError,"credentials"):
                    check_manifest_text(f)

    @unittest.skipUnless(shutil.which("uv"),"requires uv")
    def test_real_offline_protected_install(self):
        # A private CPU wheel simulates the installed base and application. Exercising
        # the actual uv commands catches lock/export/install CLI regressions.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            wheels=root/"wheels"
            wheels.mkdir()
            pkg=fixture_wheel(wheels,"layerapp","1.0")
            base=fixture_wheel(wheels,"layerbase","1.0")
            (root/"pyproject.toml").write_text('[project]\nname="training"\nversion="1"\nrequires-python=">=3.10"\ndependencies=["layerapp==1.0","layerbase==1.0"]\n[tool.uv]\npackage=false\n')
            uv=shutil.which("uv")
            with contextlib.ExitStack() as stack:
                cwd=os.getcwd()
                stack.callback(os.chdir,cwd)
                os.chdir(root)
                from unittest.mock import patch
                stack.enter_context(patch.dict(os.environ,{"UV_CACHE_DIR":str(root/"cache"), "UV_NO_CONFIG":"1","UV_OFFLINE":"1","UV_PYTHON_DOWNLOADS":"never"}))
                def call(*args):
                    subprocess.run([uv,*map(str,args)],check=True,timeout=45,capture_output=True)
                call("venv","--python",sys.executable,"venv")
                py=root/"venv/bin/python"
                call("pip","install","--python",py,"--no-index","--no-deps",base)
                # file:// simple index allows real uv offline resolution including wheel hashes.
                index=root/"simple"
                for wheel,name in [(pkg,"layerapp"),(base,"layerbase")]:
                    item=index/name
                    item.mkdir(parents=True)
                    sha=hashlib.sha256(wheel.read_bytes()).hexdigest()
                    (item/"index.html").write_text(f'<a href="{wheel.as_uri()}#sha256={sha}">{wheel.name}</a>\n')
                call("lock","--default-index",index.as_uri(),"--offline","--python",py)
                lock=load_toml(root/"uv.lock")
                verify_lock({"layerbase":{"version":"1.0"}},lock,{})
                def base_snapshot():
                    env=dict(os.environ,PYTHONPATH=str(ROOT/"scripts"))
                    return subprocess.check_output([py,"-c","import json;from check_dependencies import snapshot;print(json.dumps(snapshot(['layerbase']),sort_keys=True))"],env=env)
                before=base_snapshot()
                install_application(uv,wheels,py,["layerbase"],root/"export.txt")
                self.assertEqual(before,base_snapshot())
                self.assertEqual(subprocess.check_output([py,"-c","import layerapp;print(layerapp.VERSION)"],text=True).strip(),"1.0")

if __name__=="__main__":
    unittest.main()
