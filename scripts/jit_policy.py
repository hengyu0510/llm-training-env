"""Per-worker JIT policy, node-local prewarming and bounded cache evidence."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
import uuid

from image_support import read, write

CACHES = ("TORCH_EXTENSIONS_DIR","TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR")


def inventory(paths, limit=100000):
    """Bound work and report file metadata; avoid reading or logging compiled content."""
    files = {}
    for name,p in paths.items():
        if not p.is_dir():
            continue
        for root, _, names in os.walk(p):
            for f in names:
                file = Path(root)/f
                if file.is_symlink():
                    continue
                try:
                    stat = file.stat()
                except FileNotFoundError:
                    continue
                files[(name,str(file.relative_to(p)))]=(stat.st_size,stat.st_mtime_ns)
                if len(files)>limit:
                    raise ValueError("JIT cache exceeds evidence inventory bound")
    return files


def changes(before,after):
    changed = [k for k,v in after.items() if v!=before.get(k)]
    return {"added_or_modified":len(changed),"removed":len(before.keys()-after.keys()),
            "changed_bytes":sum(after[k][0] for k in changed)}


def load_probe(path):
    spec=importlib.util.spec_from_file_location("llm_jit_warmup",path)
    probe=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def invoke_warmup(path,context):
    if load_probe(path).warmup(context) is not True:
        raise ValueError("JIT warmup must verify finite kernel results and return True")


def configure(c, report_dir, environ, local_rank, *, warmup):
    if not c.get("allow_runtime_jit"):
        # ENOTDIR even under root. Common compiler-backed paths cannot materialize code.
        for name in CACHES:
            environ[name] = "/dev/null/llm-runtime-jit-disabled"
        return {}, {"allowed":False,"writable_compiler_caches":[]}
    root = Path(c["project_root"]).resolve()
    probe = (root/(c.get("jit_warmup_probe") or "")).resolve()
    if not probe.is_relative_to(root) or probe.suffix!=".py" or not probe.is_file():
        raise ValueError("reviewed project-local jit_warmup_probe required")
    identity = [c[k] for k in ("training_image_digest","driver_version","gpu_architecture","git_commit")]
    identity += [hashlib.sha256(probe.read_bytes()).hexdigest(), c.get("training_args"),c.get("precision"),
                 c.get("parallelism_config"),c.get("optimizer_config"),environ.get("LLM_PHYSICAL_NODE") or socket.gethostname()]
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    bases = {}
    for name in CACHES:
        path=environ.get(name)
        if not path or not Path(path).is_absolute():
            raise ValueError("explicit local compiler cache roots required for JIT")
        bases[name] = Path(path)/key
    anchor=bases[CACHES[0]]
    anchor.mkdir(parents=True,exist_ok=True)
    with (anchor/"warm.lock").open("a") as mutex:
        # Launcher job deadline bounds the lock wait. Only the first local worker
        # compiles; all others wait before entering project code.
        fcntl.flock(mutex,fcntl.LOCK_EX)
        marker=anchor/"warm.json"
        if not marker.is_file():
            attempt=uuid.uuid4().hex
            warmed={k:base/("warm-"+attempt) for k,base in bases.items()}
            for k,p in warmed.items():
                p.mkdir(parents=True,exist_ok=True)
                environ[k]=str(p)
            before=inventory(warmed)
            start=time.monotonic()
            warmup(probe,{"config":c,"device":local_rank,"distributed":False})
            write(marker,{"seconds":time.monotonic()-start,"cache_changes":changes(before,inventory(warmed)),
                          "profile_hash":key,"attempt":attempt})
        summary=read(marker)
        warmed={k:base/("warm-"+summary["attempt"]) for k,base in bases.items()}
        caches={}
        # Use one writable overlay per job and local rank. Use reflinks where
        # available. The prewarmed source remains read-only to training workers.
        for k,p in warmed.items():
            dest=bases[k]/"runs"/report_dir.name/str(local_rank)
            dest.mkdir(parents=True,exist_ok=True)
            subprocess.run(["cp","-a","--reflink=auto",str(p)+"/.",str(dest)],check=True,timeout=c["test_timeout_seconds"])
            environ[k]=str(dest)
            caches[k]=dest
    return caches,{"allowed":True,"profile_hash":key,"warmup":summary}


def check_warm_scope(c,before,after):
    changed=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    if not changed:
        return
    # A reviewed shape profile can accept specific cache activity (e.g. a
    # known framework metadata write). Unanticipated misses invalidate that run.
    root=Path(c["project_root"]).resolve()
    path=(root/c["jit_warmup_probe"]).resolve()
    validator=getattr(load_probe(path),"allow_cache_change",None)
    for backend,relative in changed:
        if validator is None or validator(backend,relative,c) is not True:
            raise ValueError("unapproved post-warmup cache change; update the reviewed shape profile")


def block_compiler_events(event,args):
    if event=="subprocess.Popen":
        executable = args[0]
        if isinstance(executable, (bytes,str,os.PathLike)):
            name=Path(os.fsdecode(executable)).name
            argv=args[1] if len(args)>1 else ()
            if isinstance(argv,(list,tuple)) and len(argv)==2 and argv[1] in ("--version","-dumpversion","-dumpfullversion"):
                return
            if name in {"nvcc","ptxas","ninja","c++","gcc","g++","clang","clang++"}:
                raise PermissionError("runtime compiler invocation conflicts with allow_runtime_jit=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("state",type=Path)
    p.add_argument("--warmup",action="store_true")
    a=p.parse_args()
    state=read(a.state)
    c=state["config"]
    out=Path(state["execution_dir"])
    local=int(os.environ["LOCAL_RANK"])
    log=out/("jit-rank-"+os.environ["RANK"]+".json")
    if a.warmup:
        import torch
        torch.cuda.set_device(local)
        root=Path(c["project_root"]).resolve()
        probe=(root/c["jit_warmup_probe"]).resolve()
        if not probe.is_relative_to(root):
            raise ValueError("warmup outside project")
        sys.path.insert(0,str(root))
        invoke_warmup(probe,{"config":c,"device":local,"distributed":False})
        return
    def isolated_warmup(path, context):
        subprocess.run([sys.executable,__file__,str(a.state),"--warmup"],check=True,timeout=c["test_timeout_seconds"])
    caches,policy=configure(c,out,os.environ,local,warmup=isolated_warmup)
    before=inventory(caches)
    write(log,dict(policy,state="running"))
    sys.argv=state["entry"]
    target=Path(sys.argv[0]).resolve()
    sys.path[0]=str(target.parent)
    if not c.get("allow_runtime_jit"):
        sys.addaudithook(block_compiler_events)
    try:
        try:
            runpy.run_path(str(target),run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (0,None):
                raise
        after=inventory(caches)
        if policy["allowed"]:
            check_warm_scope(c,before,after)
    except BaseException:
        write(log,dict(policy,state="failed",cache_changes=changes(before,inventory(caches))))
        raise
    write(log,dict(policy,state="finished",cache_changes=changes(before,after)))


if __name__=="__main__":
    main()
