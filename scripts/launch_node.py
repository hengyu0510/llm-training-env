"""Inside the pinned training image. One node launcher or one direct Slurm task."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time

from launch_env import check_nccl_vars, settings


def identity(s):
    sched, e = s["scheduler"], os.environ
    if sched == "slurm":
        return int(e["SLURM_NODEID"]), int(e["SLURM_LOCALID"]), e["SLURMD_NODENAME"]
    if sched == "kubernetes":
        role = e["LLM_REPLICA_TYPE"].lower()
        if role not in ("master", "worker"):
            raise ValueError("missing Training Operator replica labels")
        return int(e["LLM_REPLICA_INDEX"]) + (role == "worker"), 0, e["LLM_PHYSICAL_NODE"]
    return int(e.get("LLM_NODE_RANK", "0")), 0, e.get("LLM_PHYSICAL_NODE", socket.gethostname())


def rendezvous(s, leader):
    """Coordinate a single endpoint via this run's shared directory."""
    c = s["config"]
    if s["scheduler"] == "kubernetes":
        # The controller owns the Service/Pod IP namespace and port.
        return os.environ.get("PET_MASTER_ADDR") or os.environ["MASTER_ADDR"], int(c["master_port"])
    address = c["master_addr"]
    endpoint = Path(s["execution_dir"]) / "endpoint.json"
    if leader:
        reserved = os.environ.get("SLURM_STEP_RESV_PORTS", "").split(",")[0].split("-")[0]
        port = int(reserved or c["master_port"])
        choices = [port] if reserved else list(range(port, min(65536, port + (c.get("port_attempts") or 1))))
        for candidate in choices:
            try:
                with socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET) as sock:
                    sock.bind((address, candidate))
                # Serialize cooperating jobs on this physical master. Non-cooperating
                # processes can still race the close-to-torchrun interval.
                directory = Path(c.get("local_scratch") or tempfile.gettempdir()) / f".llm-ports-{os.getuid()}"
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(directory / str(candidate), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    os.close(fd)
                    raise
                os.set_inheritable(fd, True)
                break
            except OSError:
                continue
        else:
            raise ValueError("master cannot bind any configured endpoint port")
        temporary = endpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps([address, candidate]))
        temporary.replace(endpoint)
    deadline = time.monotonic() + c["rendezvous_timeout_seconds"]
    while not endpoint.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("coordinator endpoint did not arrive on shared storage")
        time.sleep(.2)
    addr, port = json.loads(endpoint.read_text())
    socket.getaddrinfo(addr, port, type=socket.SOCK_STREAM)
    return addr, port


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("--worker", action="store_true")
    a = p.parse_args()
    s = json.loads(a.state.read_text())
    c, e = s["config"], os.environ
    rank, local_task, physical = identity(s)
    if physical not in s["hosts"] or (s["scheduler"] != "kubernetes" and physical != s["hosts"][rank]):
        raise ValueError("physical training allocation differs from validated node list")
    os.chdir(c["project_root"])
    direct = s["scheduler"] == "slurm" and c.get("slurm_layout") == "per_gpu"
    env = settings(c, 1 if direct else s["gpus"], runtime=True)
    if s["probe"] == "collective":
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET",
                   NCCL_DEBUG_FILE=str(Path(s["report_dir"]) / "nccl.%h.%p.log"))
    if c.get("network_backend") in ("roce","ib") and e.get("NCCL_IB_DISABLE") == "1":
        raise ValueError("inherited NCCL_IB_DISABLE conflicts with requested RDMA")
    e.update(env)
    py = c["training_python"]
    if a.worker:
        # Check actual mapping before invoking project code. Allocator owns ordinals.
        import torch
        check_nccl_vars(torch.cuda.nccl.version(), c, env)
        if torch.cuda.device_count() < s["gpus"] or int(e["WORLD_SIZE"]) != len(s["hosts"]) * s["gpus"]:
            raise ValueError("worker GPU visibility or WORLD_SIZE differs from plan")
        if not s["probe"]:
            actual = getattr(torch.cuda.get_device_properties(int(e["LOCAL_RANK"])), "uuid", None)
            if not actual or str(actual) != s["validated_gpu_uuids"][physical].get(e["LOCAL_RANK"]):
                raise ValueError("selected GPU UUID differs from target-scale validation")
            # The immutable image binds user-space libraries. Re-sample the node's
            # driver, actual runtime, affinity-derived env and package paths at launch.
            if int(e["LOCAL_RANK"])==0:
                from core import digest
                from smoke_train import runtime
                from collect_run_meta import git_state
                local_git=list(git_state(c["project_root"]))
                if local_git[0] is None:
                    from source_snapshot import verify_mount
                    verify_mount(c["project_root"],json.loads((a.state.parent/"source_manifest.json").read_text()))
                elif local_git!=s["validated_git"]:
                    raise ValueError("node checkout differs from the validated project state")
                torch.cuda.set_device(0)
                if digest(runtime(torch,c))!=s["validated_runtime_hash"]:
                    raise ValueError("production node runtime differs from target-scale validation")
        e["LLM_RESOLVED_CONFIG"] = str(a.state.parent / "resolved_config.json")
        e["NODE_RANK"] = str(rank)
        e["LLM_PHYSICAL_NODE"] = physical
        e["LLM_ENV_NODE_NAME"] = physical
        e["LLM_RUN_ID"] = s["run_id"]
        e["LLM_COLLECTIVE_TIMEOUT_SECONDS"] = str(c["collective_timeout_seconds"])
        record = Path(s["execution_dir"]) / ("rank-" + e["RANK"] + ".json")
        record.write_text(json.dumps({"rank":int(e["RANK"]), "local_rank":int(e["LOCAL_RANK"]),
                                     "node_rank":rank, "world_size":int(e["WORLD_SIZE"]), "node":physical,
                                     "master_addr":e["MASTER_ADDR"], "master_port":e["MASTER_PORT"],
                                     "visible_devices":e.get("CUDA_VISIBLE_DEVICES"),"python":sys.executable,
                                     "started":datetime.datetime.now(datetime.timezone.utc).isoformat()}))
        os.execv(py, [py, str(Path(__file__).with_name("jit_policy.py")), str(a.state)])
    addr, port = rendezvous(s, rank == 0 and local_task == 0)
    e.update(MASTER_ADDR=addr, MASTER_PORT=str(port), NODE_RANK=str(rank))
    worker = [__file__, str(a.state), "--worker"]
    if direct:
        e.update(RANK=e["SLURM_PROCID"], LOCAL_RANK=e["SLURM_LOCALID"], WORLD_SIZE=str(len(s["hosts"])*s["gpus"]),
                 LOCAL_WORLD_SIZE=str(s["gpus"]), GROUP_RANK=str(rank), TORCHELASTIC_RUN_ID=s["rdzv_id"])
        os.execv(py, [py, *worker])
    backend = c["rendezvous_backend"]
    endpoint = f"[{addr}]:{port}" if ":" in addr else f"{addr}:{port}"
    conf = ("timeout=" if backend == "static" else "join_timeout=") + str(c["rendezvous_timeout_seconds"])
    command = [py, "-m", "torch.distributed.run", f"--nnodes={len(s['hosts'])}", f"--nproc-per-node={s['gpus']}",
               f"--node-rank={rank}", f"--rdzv-backend={backend}", f"--rdzv-endpoint={endpoint}",
               f"--rdzv-id={s['rdzv_id']}", f"--rdzv-conf={conf}", f"--max-restarts={c['max_restarts']}",
               f"--log-dir={s['execution_dir']}/workers", "--redirects=3", *worker]
    os.execv(py, command)


if __name__ == "__main__":
    main()
