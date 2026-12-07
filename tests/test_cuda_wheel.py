"""Optional CPU-side CUDA compilation test. No GPU, driver or kernel execution."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BACKEND='''
from pathlib import Path
import os
import subprocess
import zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    sm = os.environ["TORCH_CUDA_ARCH_LIST"].replace(".","")
    subprocess.run(["nvcc","--fatbin",f"-arch=sm_{sm}","twice.cu","-o","twice.fatbin"],check=True)
    name="skill_cuda_fixture-1-py3-none-linux_x86_64.whl"
    info="skill_cuda_fixture-1.dist-info/"
    entries={"skill_cuda_fixture/twice.fatbin":Path("twice.fatbin").read_bytes(),
             info+"METADATA":b"Metadata-Version: 2.1\\nName: skill-cuda-fixture\\nVersion: 1\\n",
             info+"WHEEL":b"Wheel-Version: 1.0\\nRoot-Is-Purelib: false\\nTag: py3-none-linux_x86_64\\n"}
    records="".join(k+",,\\n" for k in [*entries,info+"RECORD"])
    with zipfile.ZipFile(Path(wheel_directory)/name,"w") as z:
        for k,v in entries.items():
            z.writestr(k,v)
        z.writestr(info+"RECORD",records)
    return name
'''


@unittest.skipUnless(os.environ.get("LLM_WHEEL_TEST_PYTHON") and shutil.which("nvcc")
                     and os.uname().machine == "x86_64", "needs an explicitly selected CUDA builder interpreter")
class CUDAWheel(unittest.TestCase):
    def test_compile_archive_and_record_verified_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            source=path/"source"
            source.mkdir()
            (source/"pyproject.toml").write_text('[build-system]\nrequires=[]\nbuild-backend="backend"\nbackend-path=["."]\n')
            (source/"backend.py").write_text(BACKEND)
            (source/"twice.cu").write_text('extern "C" __global__ void twice(float *p) {p[threadIdx.x]*=2;}\n')
            archive=path/"skill_cuda_fixture-1.tar.gz"
            with tarfile.open(archive,"w:gz") as t:
                t.add(source,arcname="skill_cuda_fixture-1")
            def hashfile(p):
                return hashlib.sha256(p.read_bytes()).hexdigest()
            args=[os.environ["LLM_WHEEL_TEST_PYTHON"],str(ROOT/"scripts/build_wheel.py"),"--name","skill-cuda-fixture",
                  "--version","1","--source",str(archive),"--source-url","https://example.invalid/fixture.tar.gz",
                  "--source-sha256",hashfile(archive),"--arch","8.0","--required-op","twice",
                  "--wheelhouse",str(path/"wheels"),"--lock",str(path/"heavy-deps.lock"),"--authorize-build","--timeout","120"]
            subprocess.run(args,check=True,timeout=150)
            entry=json.loads((path/"heavy-deps.lock").read_text())["packages"][0]
            wheel=path/"wheels"/entry["wheel_filename"]
            self.assertEqual(entry["wheel_sha256"],hashfile(wheel))
            self.assertEqual(entry["source_hash"],hashfile(archive))
            self.assertEqual(entry["build_flags"]["TORCH_CUDA_ARCH_LIST"],"8.0")
            with zipfile.ZipFile(wheel) as f:
                fatbin=path/"verified.fatbin"
                fatbin.write_bytes(f.read("skill_cuda_fixture/twice.fatbin"))
            listed=subprocess.check_output(["cuobjdump","--list-elf",fatbin],text=True,timeout=30)
            self.assertIn("sm_80",listed)
            print("Verified build toolchain:",{k:entry[k] for k in ("cuda_version","pytorch_version","compiler_version","python_abi")})
