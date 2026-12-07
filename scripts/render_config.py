#!/usr/bin/env python3
"""Render launch assets without building images or submitting workloads."""
import argparse
import copy
import json
from pathlib import Path
import shlex
import sys
import tempfile
import os
import yaml

from core import ROOT, read, scan_config, write
from launch_env import settings


def atomic_text(path, value, mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(value)
        os.fchmod(f.fileno(), mode)
    os.replace(f.name, path)


def wall_seconds(value):
    import re
    if isinstance(value, int) and value > 0:
        return value
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", str(value))
    if not m:
        raise ValueError("walltime must use positive seconds or [D-]HH:MM:SS")
    d,h,minutes,s = [int(v or 0) for v in m.groups()]
    seconds = 86400*d + h*3600 + minutes*60 + s
    if seconds <= 0:
        raise ValueError("zero walltime")
    return seconds


def pinned(c):
    tag, digest = c.get("training_image"), c.get("training_image_digest")
    import re
    if not tag or not digest:
        return None
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:_-]*", tag):
        raise ValueError("invalid training image name or manifest digest")
    return tag + "@" + digest


def k8s_manifest(c, *, hosts, gpus, name, state, timeout):
    """Render structured scalars, including ints/arrays; opaque user data stays data."""
    mapping = dict(NAME=name, NAMESPACE=c.get("namespace"), GPUS=gpus, TIMEOUT=timeout,
                   NODES=hosts, IMAGE=pinned(c), PYTHON=c.get("training_python"),
                   NODE_SCRIPT=str(ROOT/"scripts/launch_node.py"), STATE=str(state),
                   PORT=c.get("master_port"), PVC_PATH=c.get("pvc_mount_path"),
                   PVC=c.get("pvc_name"), SHM=c.get("k8s_shm_size") or "1Gi")
    def fill(obj):
        if isinstance(obj, dict):
            return {k:fill(v) for k,v in obj.items()}
        if isinstance(obj, list):
            if obj == ["@NODES@"]:
                return hosts
            return [fill(v) for v in obj]
        if isinstance(obj, str) and obj.startswith("@") and obj.endswith("@"):
            return mapping[obj[1:-1]]
        return obj
    doc = fill(yaml.safe_load((ROOT/"assets/launchers/k8s.yaml").read_text()))
    spec = doc["spec"]
    spec["nprocPerNode"] = str(gpus) if gpus else None
    replicas = spec["pytorchReplicaSpecs"]
    replicas["Worker"] = copy.deepcopy(replicas["Master"])
    if len(hosts) == 1:
        del replicas["Worker"]
    else:
        replicas["Worker"]["replicas"] = len(hosts)-1 if hosts else None
    for replica in replicas.values():
        pod = replica["template"]["spec"]
        container = pod["containers"][0]
        if not c.get("allow_network_access"):
            container["imagePullPolicy"] = "Never"
        if c.get("gang_scheduler"):
            pod["schedulerName"] = c["gang_scheduler"]
        if c.get("rdma_resource_name") and c.get("network_backend") in ("ib","roce"):
            for resources in container["resources"].values():
                resources[c["rdma_resource_name"]] = 1
    if c.get("gang_scheduler"):
        spec["runPolicy"]["schedulingPolicy"] = {"minAvailable": len(hosts)}
        if c.get("queue"):
            spec["runPolicy"]["schedulingPolicy"]["queue"] = c["queue"]
    return doc


def application_manifest(c):
    """Preserve an existing resolver project and its provenance-bearing uv settings."""
    from image_support import load_toml
    from image_pipeline import check_manifest_text
    lock=c.get("uv_lock_path")
    actual=Path(lock).parent/"pyproject.toml" if lock else None
    if actual and actual.is_file():
        check_manifest_text(actual)
        project=load_toml(actual)
        if sorted(project["project"]["dependencies"])!=sorted(c["python_deps"]):
            raise ValueError("existing pyproject dependencies disagree with cluster.yaml")
        return actual.read_text()
    text=(ROOT/"assets/pyproject.toml").read_text()
    dependencies=json.dumps(c["python_deps"],ensure_ascii=False,indent=2)
    text=text.replace("dependencies = []","dependencies = "+dependencies)
    if c.get("python_version"):
        import re
        version=c["python_version"]
        if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?",version):
            raise ValueError("python_version requires major.minor or major.minor.patch")
        spec="=="+version+(".*" if version.count(".")==1 else "")
        text=text.replace('requires-python = ">=3.10"', 'requires-python = '+json.dumps(spec))
    return text


def render(envelope, cfg_path, out, dry=False):
    c = envelope["config"]
    scan_config(c)
    files = ["env.sh","launchers/local.sh","launchers/slurm.sh","launchers/ssh.sh",
             "launchers/k8s.yaml","Dockerfile",".dockerignore","pyproject.toml","constraints.txt","heavy-deps.lock.template"]
    info = dict(files=files, required_inputs=envelope.get("required_inputs", []), conflicts=envelope.get("conflicts", []))
    if dry:
        return info
    exports = "\n".join(f"export {k}={shlex.quote(v)}" for k,v in settings(c).items())
    atomic_text(out/"env.sh", (ROOT/"assets/env.sh.template").read_text().replace("@EXPORTS@", exports), 0o700)
    for scheduler in ("local","slurm","ssh"):
        command = [sys.executable, str(ROOT/"scripts/launch.py"), "--scheduler", scheduler,
                   "--config", str(cfg_path.resolve()), "--report-dir", str(out.resolve())]
        wrapper = '#!/usr/bin/env bash\nset -euo pipefail\nexec '+shlex.join(command)+' "$@"\n'
        atomic_text(out/f"launchers/{scheduler}.sh", wrapper, 0o700)
    k8s = k8s_manifest(c, hosts=c.get("node_list") or [], gpus=c.get("gpus_per_node"),
                       name="llm-preview", state=out.resolve()/"preview/launch_state.json",
                       timeout=wall_seconds(c["walltime"]) if c.get("walltime") else None)
    atomic_text(out/"launchers/k8s.yaml", yaml.safe_dump(k8s, sort_keys=False))
    for path in files[5:]:
        atomic_text(out/path, application_manifest(c) if path=="pyproject.toml" else (ROOT/"assets"/path).read_text())
    write(out/"render_report.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(render(read(args.config), args.config, args.report_dir, args.dry_run), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"render: {error}\n")


if __name__ == "__main__":
    main()
