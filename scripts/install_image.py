"""Internal immutable-image build step; invoked inside the derived layer only."""
import importlib.metadata as md
import os
import shutil
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from build_wheel import toolchain
from image_support import load_toml, norm, read, sha256, write


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True, timeout=1800)


def fresh_snapshot(names):
    # A .pth file or an unexpected site directory may affect only the NEXT
    # interpreter. Checking the original process's sys.path misses that case.
    with tempfile.TemporaryDirectory() as directory:
        snapshot_file = Path(directory) / "observed.json"
        run(sys.executable, Path(__file__).with_name("check_dependencies.py"),
            "snapshot","--snapshot",snapshot_file,"--packages",*names)
        return read(snapshot_file)


def verify_lock(protected, lock, project):
    # Universal locks may encode multiple platform forks. Conservatively require
    # all protected candidates to agree; split target profiles for differing ABIs.
    uv_settings = project.get("tool",{}).get("uv",{})
    for name in uv_settings.get("sources",{}):
        if norm(name) in protected:
            raise ValueError(f"protected package source conflicts with base-image provenance: {name}")
    for pkg in lock["package"]:
        name = norm(pkg["name"])
        if (name.startswith(("nvidia-","pytorch-triton")) or name in {"torch","triton","numpy"}) and name not in protected:
            raise ValueError(f"protect or explicitly reconcile the ABI dependency first: {name}")
        if name in protected and pkg["version"] != protected[name]["version"]:
            raise ValueError(f"protected dependency conflict: {name}")
    if project.get("tool",{}).get("uv",{}).get("override-dependencies"):
        raise ValueError("dependency overrides prohibited")


def install_application(uv, wheels, interpreter, protected, reqs):
    export = [uv,"export","--frozen","--offline","--format","requirements.txt",
              "--no-dev","--no-emit-project","--no-header","--output-file",reqs]
    for name in protected:
        export.extend(["--no-emit-package",name])
    run(*export)
    for line in reqs.read_text().splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith(("#","--hash=")) and ("==" not in cleaned or "://" in cleaned or " @ " in cleaned or cleaned.startswith("-")):
            raise ValueError("application export requires immutable hashed wheel requirements")
    run(uv,"pip","install","--python",interpreter,"--no-index","--no-deps","--reinstall","--require-hashes",
        "--only-binary",":all:","--find-links",wheels,"-r",reqs)


def main():
    inputs = Path("/inputs")
    wheels = Path("/wheels")
    settings = read(inputs/"settings.json")
    if any(os.environ.get(k) for k in ("VIRTUAL_ENV","CONDA_PREFIX")):
        if Path(sys.prefix).resolve() != Path(os.environ.get("VIRTUAL_ENV") or os.environ["CONDA_PREFIX"]).resolve():
            raise ValueError("base interpreter disagrees with activated environment")
    if not sys.version.split()[0].startswith(settings["python_version"]+".") and sys.version.split()[0] != settings["python_version"]:
        raise ValueError("target interpreter version mismatch")
    base = Path("/opt/llm")
    evidence = base/"evidence"
    evidence.mkdir()
    (base/"bin").mkdir()
    interpreter = base/"bin/python"
    interpreter.write_text("#!/bin/sh\nexec "+shlex.quote(sys.executable)+' "$@"\n')
    interpreter.chmod(0o755)
    # Pin uv independently, extracting only its verified wheel into a tools directory.
    uv_wheel = wheels/settings["uv_wheel"]
    if sha256(uv_wheel) != settings["uv_wheel_sha256"]:
        raise ValueError("uv wheel digest mismatch")
    run(sys.executable,"-m","pip","install","--no-index","--no-deps","--target",base/"tools",uv_wheel)
    uv = base/"tools/bin/uv"
    version = subprocess.check_output([uv,"--version"],text=True,timeout=10).split()[1]
    if version != settings["uv_version"]:
        raise ValueError("uv version mismatch")
    for pkg in settings["system_deps"]:
        name,version = pkg.split("=",1)
        installed = subprocess.check_output(["dpkg-query","-W","-f=${Version}",name],text=True,timeout=30)
        if installed != version:
            raise ValueError(f"system package mismatch: {name}")
    os.environ.update(UV_OFFLINE="1",UV_PYTHON_DOWNLOADS="never",PIP_NO_INDEX="1",
                      PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    lock = load_toml(inputs/"uv.lock")
    project = load_toml(inputs/"pyproject.toml")
    if sorted(project["project"]["dependencies"]) != sorted(settings["python_deps"]):
        raise ValueError("pyproject dependencies differ from cluster.yaml")
    projectdir = base/"application"
    projectdir.mkdir()
    for file in ("uv.lock","pyproject.toml"):
        shutil.copyfile(inputs/file,projectdir/file)
    os.chdir(projectdir)
    run(uv,"lock","--check","--offline","--python",sys.executable)
    # Hash the original base before installing heavy wheels as well as the application.
    original = fresh_snapshot(settings["protected_deps"])
    protected = original["packages"]
    verify_lock(protected,lock,project)
    heavy = read(inputs/"heavy-deps.lock")["packages"]
    if heavy:
        abi = toolchain()
        for pkg in heavy:
            if any(pkg[key]!=value for key,value in abi.items()):
                raise ValueError(f"wheel ABI mismatch: {pkg['package_name']}")
            wheel = wheels/pkg["wheel_filename"]
            if sha256(wheel) != pkg["wheel_sha256"]:
                raise ValueError("wheel hash mismatch")
            run(sys.executable,"-m","pip","install","--force-reinstall","--no-deps","--no-index",wheel)
    if original != fresh_snapshot(protected):
        raise ValueError("heavy wheel changed protected dependencies")
    # Keep the verified binary wheels with the protected stack during application install.
    protected = fresh_snapshot([*protected,*[p["package_name"] for p in heavy]])
    verify_lock(protected["packages"],lock,project)
    install_application(uv, wheels, sys.executable, protected["packages"], base/"application.requirements")
    if protected != fresh_snapshot(protected["packages"]):
        raise ValueError("application changed protected package version, path, origin or content")
    run(sys.executable,"-m","pip","check")
    write(evidence/"protected.json",protected)
    for file in ("uv.lock","heavy-deps.lock","pyproject.toml","settings.json"):
        shutil.copyfile(inputs/file,evidence/file)
    with (evidence/"system-packages.txt").open("w") as f:
        if shutil.which("dpkg-query"):
            subprocess.run(["dpkg-query","-W"],stdout=f,check=True,timeout=60)
        else:
            f.write("dpkg-query unavailable; use base digest and distro-specific inventory\n")


if __name__ == "__main__":
    main()
