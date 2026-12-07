#!/usr/bin/env python3
"""Capture and compare ABI packages with the actual training interpreter."""
import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from image_support import emit, norm, read, report, sha256, write


def snapshot(names):
    available = {}
    for dist in md.distributions():
        name = dist.metadata.get("Name")
        if name:
            available.setdefault(norm(name), []).append(dist)
    result = {}
    for item in names:
        name = norm(item)
        dists = available.get(name, [])
        roots = {str(d.locate_file("").resolve()) for d in dists}
        if len(dists) != 1 and not (len(roots) == 1 and len({str(d._path) for d in dists}) == 1):
            raise ValueError(f"{name}: absent or multiple installed distributions")
        dist = dists[0]
        files = dist.files
        if not files:
            raise ValueError(f"{name}: no installed file inventory")
        digests = hashlib.sha256()
        for f in sorted(files, key=str):
            if f.suffix == ".pyc":
                continue
            path = Path(dist.locate_file(f))
            if not path.is_file():
                raise ValueError(f"{name}: incomplete installed files")
            digests.update(json.dumps([str(f), str(path.resolve()), sha256(path)]).encode())
        modules = (dist.read_text("top_level.txt") or name.replace("-", "_")).split()
        origins = {}
        for mod in modules:
            if re.fullmatch(r"[A-Za-z_]\w*", mod):
                spec = importlib.util.find_spec(mod)
                if spec:
                    origins[mod] = [spec.origin, list(spec.submodule_search_locations or [])]
        result[name] = {"version":dist.version, "root":str(dist.locate_file("").resolve()),
                        "import_paths":origins, "files_hash":digests.hexdigest(),
                        "direct_url_hash":hashlib.sha256((dist.read_text("direct_url.json") or "").encode()).hexdigest()}
    return {"python_executable":os.path.realpath(sys.executable), "packages":result}


def kernel(op):
    import torch
    if op == "flash-attn":
        from flash_attn import flash_attn_func
        q = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        flash_attn_func(q, q, q).sum().backward()
        out = q.grad
    elif op == "transformer-engine-linear":
        from transformer_engine.pytorch import Linear
        layer = Linear(32, 32).cuda()
        layer(torch.randn(8, 32, device="cuda")).sum().backward()
        out = layer.weight.grad
    elif op in ("deepspeed-fused-adam", "apex-fused-adam"):
        if op.startswith("apex"):
            from apex.optimizers import FusedAdam
        else:
            from deepspeed.git_version_info import installed_ops
            if not installed_ops.get("fused_adam"):
                raise ValueError("DeepSpeed fused_adam was not precompiled")
            from deepspeed.ops.adam import FusedAdam
        p = torch.nn.Parameter(torch.ones(32, device="cuda"))
        optimizer = FusedAdam([p])
        p.square().sum().backward()
        optimizer.step()
        if torch.all(p == 1):
            raise ValueError("optimizer failed to update CUDA parameter")
        out = p
    else:
        raise ValueError(f"{op}: add a project-specific audited kernel adapter before acceptance")
    torch.cuda.synchronize()
    if out is None or not torch.isfinite(out).all().item():
        raise ValueError(f"{op}: missing or non-finite CUDA result")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["snapshot","verify","kernels"])
    p.add_argument("--packages", nargs="*", default=[])
    p.add_argument("--snapshot", type=Path, default=Path("/opt/llm/evidence/protected.json"))
    p.add_argument("--heavy-lock", type=Path, default=Path("/opt/llm/evidence/heavy-deps.lock"))
    p.add_argument("--authorize-gpu", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--constraints",type=Path,help="snapshot: also export observed exact package versions for uv resolution")
    args = p.parse_args()
    try:
        if args.constraints and (args.action != "snapshot" or args.constraints.resolve()==args.snapshot.resolve()):
            p.error("--constraints requires snapshot and a separate output path")
        if args.action == "snapshot":
            data = snapshot(args.packages)
            write(args.snapshot, data)
            if args.constraints:
                args.constraints.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile("w",dir=args.constraints.parent,delete=False) as f:
                    for name, item in sorted(data["packages"].items()):
                        f.write(f"{name}=={item['version']}\n")
                    temp = f.name
                os.replace(temp,args.constraints)
        elif args.action == "verify":
            baseline = read(args.snapshot)
            if snapshot(baseline["packages"]) != baseline:
                raise ValueError("protected distribution files, origin, version or interpreter changed")
            subprocess.run([sys.executable,"-m","pip","check"], stdout=sys.stderr, check=True, timeout=120)
        else:
            if not args.authorize_gpu:
                emit(report("dependencies","NOT_RUN", None,"GPU run requires explicit authorization",
                            "allocate one GPU and pass --authorize-gpu"), args.report)
                return 3
            for entry in read(args.heavy_lock)["packages"]:
                for op in entry["required_ops"]:
                    kernel(op)
        emit(report("dependencies", "PASS", args.action, "completed", ""),args.report)
        return 0
    except (OSError, RuntimeError, ValueError, ImportError, KeyError, subprocess.SubprocessError) as exc:
        emit(report("dependencies","FAIL",None,str(exc),"rebuild from matching base and lock"),args.report)
        return 1


if __name__ == "__main__":
    sys.exit(main())
