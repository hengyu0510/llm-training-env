#!/usr/bin/env python3
"""Compute independent software, cluster and experiment identities."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from core import digest, file_hash, read, write

ENV_KEYS="NCCL_IB_HCA NCCL_SOCKET_IFNAME NCCL_IB_DISABLE NCCL_ALGO NCCL_PROTO TORCH_NCCL_ASYNC_ERROR_HANDLING OMP_NUM_THREADS MKL_NUM_THREADS".split()
EXPERIMENT="git_commit training_entrypoint training_args parallelism_config optimizer_config precision dataset_version seed".split()

def lockhash(path):
    return file_hash(path) if path and Path(path).is_file() else None

def protected(names):
    result={}
    for name in names:
        try:
            d=md.distribution(name)
            record=d.read_text("RECORD")
            result[name]={"version":d.version,"location":str(d.locate_file("")),"record_hash":digest(record) if record else None}
        except md.PackageNotFoundError:
            result[name]=None
    return result

def runtime():
    data={"python_version":platform.python_version(),"python_executable":sys.executable,
          "os_version":platform.platform(),"compiler_version":platform.python_compiler(),
          "pytorch_version":None,"pytorch_cuda_version":None,"nccl_version":None,"cuda_runtime_version":None}
    try:
        import torch
        data.update(pytorch_version=str(torch.__version__),pytorch_cuda_version=torch.version.cuda)
        if torch.version.cuda:
            data["nccl_version"]=".".join(map(str,torch.cuda.nccl.version()))
            # Query the loaded runtime API. CUDA initialization failure stays visible.
            result=torch.cuda.cudart().cudaRuntimeGetVersion()
            if isinstance(result,tuple) and int(result[0])==0:
                data["cuda_runtime_version"]=result[1]
    except (ImportError,OSError,RuntimeError,AttributeError,TypeError): pass
    try:
        data["compiler_version"]=subprocess.check_output(["c++","-dumpfullversion"],timeout=3,text=True).strip()
    except (OSError,subprocess.SubprocessError): pass
    return data

def make_fingerprint(config,node=None):
    c=config; n=node or {}
    # Coordinator-only calls never claim their Python installation describes the image.
    observed=n.get("runtime",{})
    sw={k:observed.get(k) for k in ("os_version","python_version","python_executable","pytorch_version","pytorch_cuda_version","nccl_version","cuda_runtime_version","compiler_version")}
    sw.update({k:c.get(k) for k in ("base_image_digest","training_image_digest","framework_version")})
    sw.update(uv_lock_hash=lockhash(c.get("uv_lock_path")),heavy_deps_hash=lockhash(c.get("heavy_deps_lock_path")),
              protected_deps_hash=digest(observed.get("protected_deps",c.get("protected_deps",[]))))
    hw={k:n.get(k) or c.get(k) for k in ("gpu_architecture","gpu_type","driver_version","gpus_per_node")}
    hw.update({k:c.get(k) for k in ("network_backend","rdma_devices","rdma_ports","socket_interfaces","rdma_implementation","num_network_rails","gpudirect_rdma")})
    env=observed.get("relevant_env_vars",{})
    env={k:env[k] for k in ENV_KEYS if k in env}
    soft_hash=digest(sw)
    hardware_hash=digest({"hardware":hw,"environment":env})
    return {"schema_version":1,**sw,**hw,"relevant_env_vars":env,"software_hash":soft_hash,
            "hardware_hash":hardware_hash,"experiment_hash":digest({k:c.get(k) for k in EXPERIMENT}),
            "environment_hash":digest([soft_hash,hardware_hash])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True);p.add_argument("--report-dir",type=Path,required=True)
    p.add_argument("--node",help="actual host report");p.add_argument("--in-training-runtime",action="store_true",help="assert this is the target interpreter and collect actual runtime fields")
    a=p.parse_args(); c=read(a.config)["config"]; n=read(a.node) if a.node else {}
    if a.in_training_runtime:
        n["runtime"]={**runtime(),"protected_deps":protected(c["protected_deps"]),"relevant_env_vars":{k:os.environ[k] for k in ENV_KEYS if k in os.environ}}
    fp=make_fingerprint(c,n)
    write(a.report_dir/"environment_fingerprint.json",fp)
    print(json.dumps(fp))
if __name__=="__main__":main()

