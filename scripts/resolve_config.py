#!/usr/bin/env python3
"""Resolve declarative targets and record provenance without changing cluster.yaml."""
import argparse
import json
from pathlib import Path
import re
import sys
import yaml
import jsonschema
from core import ROOT, PLACEHOLDER, file_hash, read, scan_config, write

BASE_REQUIRED = """project_name project_root training_entrypoint git_commit framework_version python_version parallel_framework
num_nodes gpus_per_node node_list gpu_type gpu_architecture driver_version container_cuda_version
base_image base_image_digest training_image training_image_digest target_platform scheduler container_runtime
uv_version uv_lock_path heavy_deps_lock_path wheelhouse_path master_addr master_port rendezvous_id
checkpoint_path log_path output_dir dataset_path network_backend training_python compatibility_review walltime""".split()
NODE_FIELDS = ("gpu_type","gpu_architecture","gpus_per_node","driver_version","host_cuda_toolkit_version","cpu_cores_per_node")
PATH_FIELDS = """output_dir uv_lock_path heavy_deps_lock_path wheelhouse_path checkpoint_path log_path dataset_path local_scratch
uv_cache_dir hf_cache_dir torch_extensions_dir triton_cache_dir jit_cache_dir build_cache_dir
bandwidth_baseline_path compatibility_review dataset_manifest_path source_snapshot_path""".split()

class UniqueLoader(yaml.SafeLoader):
    pass

def unique(loader, node):
    pairs = loader.construct_pairs(node, deep=True)
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate YAML configuration key")
    return dict(pairs)

UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique)

def resolve(path, node=None):
    path = Path(path).resolve()
    target = yaml.load(path.read_text(), Loader=UniqueLoader)
    scan_config(target)
    schema = read(ROOT/"assets/schemas/cluster.schema.json")
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(target))
    if errors:
        raise ValueError("configuration schema error at " + ", ".join(".".join(map(str,e.path)) or "(root)" for e in errors))
    c = yaml.safe_load((ROOT/"assets/cluster.yaml").read_text())
    sources = {k:"unknown" if v is None else "recommended_default" for k,v in c.items()}
    for k,v in target.items():
        if v is not None:
            c[k] = v
            sources[k] = "user_provided"
    differences = []
    if node is not None:
        for k in NODE_FIELDS:
            actual = node.get(k)
            if actual is None:
                continue
            if c[k] is None:
                if k=="gpus_per_node" and actual==0:
                    continue
                c[k],sources[k]=actual,"auto_detected"
            elif (actual < c[k] if k=="cpu_cores_per_node" else actual != c[k]):
                differences.append({"field":k,"target":c[k],"observed":actual})
    if c["project_root"]:
        root = (path.parent/c["project_root"]).resolve()
        c["project_root"] = str(root)
        for k in PATH_FIELDS:
            if c.get(k):
                c[k] = str((root/c[k]).resolve())
    needed = set(BASE_REQUIRED)
    if c["allow_runtime_jit"]:
        needed.update(("jit_warmup_probe","jit_cache_dir","torch_extensions_dir","triton_cache_dir"))
    if c["scheduler"] in ("slurm","ssh"): needed.add("container_integration")
    if c["container_runtime"]=="apptainer" or c.get("runtime_image_path"):
        needed.update(("runtime_image_source_digest",))
        if not (c["runtime_image_sha256"] or c["apptainer_sha256"]): needed.add("runtime_image_sha256")
    if c["scheduler"]=="k8s":
        needed.update(("namespace","pvc_name","pvc_mount_path"))
        if c["network_backend"] in ("ib","roce"): needed.add("rdma_resource_name")
    missing = {k for k in needed if c.get(k) in (None, "", [], "auto")}
    missing.update(k for k,v in c.items() if PLACEHOLDER.search(json.dumps(v)))
    def conflict(key, msg):
        differences.append({"field":key,"reason":msg})
    if c["git_commit"] and not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",c["git_commit"]):
        conflict("git_commit","pin a full Git object id")
    if c["node_list"] and (len(set(c["node_list"]))!=len(c["node_list"]) or c["num_nodes"]!=len(c["node_list"])):
        conflict("node_list","node names must be unique and cover target count")
    if c["scheduler"]=="local" and c["num_nodes"] not in (None,1):
        conflict("num_nodes","local launch requires one node")
    if c["network_backend"]=="tcp" and (c["gpudirect_rdma"] or c["rdma_devices"] or c["rdma_implementation"] in ("peermem","dmabuf")):
        conflict("network_backend","TCP target conflicts with requested RDMA")
    if c["rdma_ports"] and len(c["rdma_ports"])!=len(c["rdma_devices"]):
        conflict("rdma_ports","provide one port per selected device")
    if c["gpudirect_rdma"] and c["rdma_implementation"]=="disabled":
        conflict("rdma_implementation","GPUDirect requested with RDMA disabled")
    if c["parallel_framework"]=="megatron" and c["num_nodes"] and c["gpus_per_node"]:
        p = c["parallelism_config"]
        factors=[p.get(k,1) for k in ("tensor_parallel_size","pipeline_parallel_size","context_parallel_size")]
        world=c["num_nodes"]*c["gpus_per_node"]
        if not all(type(i) is int and i>=1 for i in factors):
            conflict("parallelism_config","parallel group sizes must be positive integers")
        else:
            import math
            group=math.prod(factors)
            if world%group or p.get("data_parallel_size",world//group)!=world//group:
                conflict("parallelism_config","world must equal TP × PP × CP × DP")
    return {"source_config_path":str(path),"source_config_sha256":file_hash(path),
            "discovered_fields":{k:node[k] for k in NODE_FIELDS if node and k in node},
            "config":c,"sources":sources,"required_inputs":sorted(missing),"conflicts":differences}

def input_report(envelope):
    c=envelope["config"]
    build_fields=("project_root","base_image","base_image_digest","training_image","target_platform",
                  "gpu_architecture","container_cuda_version","driver_version","compatibility_review","uv_version",
                  "uv_wheel_sha256","uv_lock_path","heavy_deps_lock_path","wheelhouse_path","python_version")
    files=("uv_lock_path","heavy_deps_lock_path","compatibility_review")
    missing_files={k:c[k] for k in files if c.get(k) and not Path(c[k]).is_file()}
    if c.get("wheelhouse_path") and not Path(c["wheelhouse_path"]).is_dir():
        missing_files["wheelhouse_path"]=c["wheelhouse_path"]
    return {"required_inputs":envelope["required_inputs"],"conflicts":envelope["conflicts"],
            "build_required_inputs":[k for k in build_fields if not c.get(k)],
            "missing_local_artifacts":missing_files}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--discovered",help="only supply evidence from an intended target node")
    p.add_argument("--report-dir",required=True,type=Path)
    args=p.parse_args()
    resolved=resolve(args.config, read(args.discovered) if args.discovered else None)
    write(args.report_dir/"resolved_config.json",resolved)
    write(args.report_dir/"required_inputs.json",input_report(resolved))
    return 2 if resolved["conflicts"] else 0

if __name__=="__main__":
    try: sys.exit(main())
    except (ValueError,OSError,yaml.YAMLError) as e:
        print(type(e).__name__ if isinstance(e,yaml.YAMLError) else str(e),file=sys.stderr)
        sys.exit(2)

