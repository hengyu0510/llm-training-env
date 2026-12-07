#!/usr/bin/env python3
"""Build a hash-verified sdist in a disposable, offline target-ABI builder."""
import argparse
import email.parser
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from image_support import norm, read, sha256, write


def toolchain():
    import torch
    def output(argv):
        return subprocess.check_output(argv, text=True, timeout=30)
    nvcc = re.search(r"release (\d+\.\d+)", output(["nvcc", "--version"]))
    if not nvcc:
        raise ValueError("unable to identify nvcc release")
    return dict(python_abi=sysconfig.get_config_var("SOABI"), pytorch_version=str(torch.__version__),
                cuda_version=nvcc.group(1), compiler_version=output(["c++", "--version"]).splitlines()[0])


def wheel_metadata(path):
    with zipfile.ZipFile(path) as z:
        names = [s for s in z.namelist() if s.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("wheel must contain one METADATA")
        return email.parser.BytesParser().parsebytes(z.read(names[0]))


def validate_recipe(a):
    if not a.source.is_file() or sha256(a.source) != a.source_sha256:
        raise ValueError("source archive SHA256 mismatch")
    url = urlsplit(a.source_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("use a canonical HTTPS source URL without credentials or query")
    if a.commit and not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", a.commit):
        raise ValueError("source commit must be full-length")
    if not all(re.fullmatch(r"[0-9]+\.[0-9]+[a-z]?(?:\+PTX)?", arch) for arch in a.arch):
        raise ValueError("use PyTorch compute capability notation such as 9.0")
    flags = {"TORCH_CUDA_ARCH_LIST":";".join(a.arch)}
    for flag in a.flag:
        key, sep, value = flag.partition("=")
        if not sep or not re.fullmatch(r"(?:DS_BUILD_[A-Z_]+|MAX_JOBS|NVTE_CUDA_ARCHS|NVTE_FRAMEWORK|FLASH_ATTENTION_FORCE_BUILD|APEX_CPP_EXT|APEX_CUDA_EXT)",key) or not re.fullmatch(r"[a-zA-Z0-9_.,;+ -]{1,128}",value):
            raise ValueError("unsupported build flag; review the upstream build recipe")
        flags[key] = value
    if norm(a.name) == "deepspeed" and not any(k.startswith("DS_BUILD_") and v=="1" for k,v in flags.items()):
        raise ValueError("select DeepSpeed ops to precompile")
    return flags


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["name","version","source-url","source-sha256"]:
        p.add_argument("--"+k, required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--wheelhouse",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--commit")
    p.add_argument("--arch",action="append",required=True)
    p.add_argument("--required-op",action="append",required=True)
    p.add_argument("--flag",action="append",default=[])
    p.add_argument("--authorize-build",action="store_true")
    p.add_argument("--timeout",type=int,default=3600)
    a = p.parse_args()
    if a.timeout<=0:
        p.error("--timeout must be positive")
    flags = validate_recipe(a)
    cmd = [sys.executable, "-m","pip","wheel","--no-index","--no-cache-dir","--no-deps",
           "--no-build-isolation",str(a.source.resolve()),"--wheel-dir"]
    print(json.dumps({"argv":cmd+["(private staging directory)"],"flags":flags,
                      "impact":"compile one package on this builder","output":str(a.wheelhouse)}),file=sys.stderr if a.authorize_build else sys.stdout,flush=True)
    if not a.authorize_build:
        return 3
    env = dict(os.environ, **flags, PIP_DISABLE_PIP_VERSION_CHECK="1")
    abi = toolchain()
    a.wheelhouse.mkdir(parents=True,exist_ok=True)
    a.lock.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.wheelhouse) as tmp:
        subprocess.run(cmd+[tmp], env=env, stdout=sys.stderr, check=True,timeout=a.timeout)
        wheels = list(Path(tmp).glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("expected exactly one wheel")
        wheel = wheels[0]
        meta = wheel_metadata(wheel)
        if norm(meta["Name"]) != norm(a.name) or meta["Version"] != a.version:
            raise ValueError("built wheel metadata disagrees with target")
        row = dict(package_name=meta["Name"],package_version=meta["Version"],source_url=a.source_url,
                   source_hash=a.source_sha256,source_commit=a.commit,wheel_filename=wheel.name,
                   wheel_sha256=sha256(wheel),target_gpu_architectures=a.arch,build_flags=flags,
                   required_ops=a.required_op,build_status="built",**abi)
        with Path(str(a.lock)+".lck").open("a") as mutex:
            fcntl.flock(mutex,fcntl.LOCK_EX)
            lock = read(a.lock) if a.lock.exists() else {"schema_version":1,"packages":[]}
            dest = a.wheelhouse / wheel.name
            if dest.exists() and sha256(dest) != row["wheel_sha256"]:
                raise ValueError("conflicting wheel filename; use a new versioned wheelhouse")
            if not dest.exists():
                shutil.move(wheel, dest)
            lock["packages"] = [x for x in lock["packages"] if norm(x["package_name"])!=norm(a.name)] + [row]
            write(a.lock,lock)
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError,OSError,ImportError,subprocess.SubprocessError) as e:
        print(e,file=sys.stderr)
        sys.exit(1)
