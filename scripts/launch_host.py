"""Host-side checks for one run on SSH/local Docker/Apptainer or a Slurm allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import resource
import signal
import subprocess as sp
import time


def image_file(c):
    path = Path(c.get("runtime_image_path") or c.get("apptainer_image") or "")
    expected = c.get("runtime_image_sha256") or c.get("apptainer_sha256")
    if not path.is_absolute() or c.get("runtime_image_source_digest") != c.get("training_image_digest"):
        raise ValueError("offline runtime image requires verified source digest and absolute file path")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    if h.hexdigest() != expected:
        raise ValueError("offline runtime image checksum mismatch")
    return str(path)


def devices(c, host, count):
    requested = c.get("docker_gpu_devices")
    if isinstance(requested, dict):
        requested = requested.get(host)
    if not requested:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        requested = visible.split(",") if visible else []
    if len(requested) < count or len(set(requested)) != len(requested):
        raise ValueError("explicit Docker GPU allocation required (docker_gpu_devices or CUDA_VISIBLE_DEVICES)")
    selected = [str(i) for i in requested[:count]]
    if any(not re.fullmatch(r"(?:\d+|GPU-[\w-]+|MIG-[\w/-]+)", i) for i in selected):
        raise ValueError("invalid allocated GPU selector")
    return selected


def host_command(s, rank):
    c = s["config"]
    node = s["hosts"][rank]
    command = [c["training_python"], str(Path(__file__).with_name("launch_node.py")), s["state_path"]]
    if c["container_runtime"] == "docker":
        gpu_ids = devices(c, node, s["gpus"])
        args = ["docker","run","--rm","--init","--pull=never","--name",s["run_id"]+f"-n{rank}",
                "--network=host","--user",f"{os.getuid()}:{os.getgid()}",
                "--gpus",'"device=' + ",".join(gpu_ids) + '"',
                "--shm-size", c.get("k8s_shm_size") or "1g",
                "--env",f"LLM_NODE_RANK={rank}", "--env",f"LLM_PHYSICAL_NODE={node}"]
        if c.get("network_backend") in ("ib","roce"):
            nodes = []
            requested = set(c.get("rdma_devices") or [])
            for path in sorted(Path("/dev/infiniband").glob("uverbs*")):
                mapping = Path("/sys/class/infiniband_verbs")/path.name/"ibdev"
                if path.is_char_device() and (not requested or mapping.read_text().strip() in requested):
                    nodes.append(path)
            if not nodes:
                raise ValueError("no allowed RDMA verbs devices on host")
            cm = Path("/dev/infiniband/rdma_cm")
            if cm.is_char_device():
                nodes.append(cm)
            for path in nodes:
                args.extend(["--device",str(path)])
            soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            args.extend(["--ulimit",f"memlock={soft}:{hard}"])
        for path, readonly in s["mounts"]:
            args.extend(["--mount",f"type=bind,src={path},dst={path}"+(",readonly" if readonly else "")])
        return [*args,"--entrypoint",command[0], s["image"], *command[1:]]
    if c["container_runtime"] == "apptainer":
        args = ["apptainer","exec","--nv"]
        for path, readonly in s["mounts"]:
            args.extend(["--bind",f"{path}:{path}:" + ("ro" if readonly else "rw")])
        os.environ.update(LLM_NODE_RANK=str(rank), LLM_PHYSICAL_NODE=node)
        return [*args, image_file(c), *command]
    raise ValueError("SSH/local requires Docker or Apptainer")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state",type=Path)
    p.add_argument("rank",type=int,nargs="?",default=0)
    p.add_argument("--verify-image",action="store_true")
    p.add_argument("--cancel",action="store_true")
    a = p.parse_args()
    s = json.loads(a.state.read_text())
    if a.verify_image:
        image_file(s["config"])
        return
    host = s["hosts"][a.rank]
    if host not in (socket.gethostname(), socket.getfqdn(), socket.gethostname().split(".")[0]):
        raise ValueError("node identity differs from configured host")
    receipt = Path(s["execution_dir"]) / f"host-{a.rank}.json"
    if a.cancel:
        if not receipt.is_file():
            return
        data = json.loads(receipt.read_text())
        pid = data["pid"]
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().rsplit(")",1)[1].split()[19] == data["start_time"]:
            os.killpg(pid, signal.SIGTERM)
        if s["config"]["container_runtime"] == "docker":
            sp.run(["docker","stop","--time=3",s["run_id"]+f"-n{a.rank}"],timeout=8,check=False)
        return
    cancelled = Path(s["execution_dir"])/"cancelled.json"
    if cancelled.is_file():
        raise ValueError("coordinator cancelled before remote startup")
    if any(not Path(path).exists() for path,_ in s["mounts"]):
        raise ValueError("project, dataset, or run mounts unavailable at expected paths")
    cmd = host_command(s, a.rank)
    if s["scheduler"] == "local":
        os.execvp(cmd[0],cmd)
    proc = sp.Popen(cmd, start_new_session=True)
    stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps({"pid":proc.pid,"start_time":stat[19]}))
    tmp.replace(receipt)
    def terminate(signum, frame):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    signal.signal(signal.SIGHUP,terminate)
    signal.signal(signal.SIGTERM,terminate)
    deadline = time.monotonic() + s["timeout"]
    while proc.poll() is None:
        if cancelled.is_file() or time.monotonic() >= deadline:
            terminate(None,None)
            try:
                proc.wait(timeout=4)
            except sp.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
            break
        time.sleep(.2)
    code = proc.wait()
    raise SystemExit(code if code >= 0 else 128-code)


if __name__ == "__main__":
    main()
