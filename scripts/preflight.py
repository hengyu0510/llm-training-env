#!/usr/bin/env python3
"""Evaluate one bounded validation campaign and bind production readiness to its evidence."""
import argparse
import ast
import datetime as dt
import json
import fcntl
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

import jsonschema
import yaml
from core import ROOT, check, digest, exit_checks, file_hash, now, read, scan_config, table, write
from resolve_config import BASE_REQUIRED, resolve


def steps(cfg, level):
    """GPU limit is total across nodes. Preserve the target when the requested level requires it."""
    n, g = cfg.get("num_nodes"), cfg.get("gpus_per_node")
    cap = cfg["max_test_gpus"]
    result = []
    if level >= 1:
        result.append(("L1.cuda","cuda",1,1))
    if not n or not g:
        return result
    if level >= 2 and g > 1:
        result.append(("L2.collective","collective",1,max(2,min(g,cap))))
    if level >= 3 and n > 1:
        result.append(("L3.collective","collective",2,max(1,min(g,cap//2))))
    if level >= 4:
        # Select the smallest model-parallel group that exercises the actual project layout.
        pc = cfg.get("parallelism_config") or {}
        mp = math.prod(pc.get(k,1) for k in ("tensor_parallel_size","pipeline_parallel_size","context_parallel_size"))
        world = mp if mp > 1 else min(2,n*g)
        for hosts in range(1, n+1):
            if world % hosts == 0 and world//hosts <= g:
                result.append(("L4.smoke","smoke",hosts,world//hosts))
                break
        else:
            raise ValueError("cannot place a representative model-parallel group on this allocation")
    if level >= 5:
        if n*g > 1:
            result.append(("L5.collective","collective",n,g))
        result.append(("L5.target","smoke",n,g))
    return result


def verify_source(envelope):
    source=envelope.get("source_config_path")
    if not source or file_hash(source)!=envelope.get("source_config_sha256"):
        raise ValueError("cluster.yaml changed or missing; resolve configuration again")
    expected=resolve(source,envelope.get("discovered_fields"))
    if any(envelope.get(k)!=expected.get(k) for k in ("config","sources","conflicts","required_inputs")):
        raise ValueError("resolved configuration differs from cluster.yaml and captured discovery")


def static_checks(envelope,path):
    cfg = envelope["config"]
    checks = []
    def attempt(key, fn):
        try:
            fn()
            checks.append(check(key,"PASS","checked against installed skill and resolved target"))
        except (ValueError,TypeError,OSError,AssertionError,SyntaxError,subprocess.SubprocessError,
                KeyError, jsonschema.ValidationError,yaml.YAMLError) as e:
            # ValidationError text can echo configuration values.
            checks.append(check(key,"FAIL",type(e).__name__ + " while checking " + key,
                                remediation="inspect the indicated file, schema or command"))
    def structure():
        text = (ROOT/"SKILL.md").read_text()
        head, front, body = text.split("---", 2)
        data = yaml.safe_load(front)
        if head or data.get("name") != ROOT.name or not 0 < len(data["description"]) <= 1024:
            raise ValueError("invalid skill metadata")
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)",body):
            if "://" not in link and not (ROOT/link).exists():
                raise ValueError("missing relative reference")
        for src in ROOT.rglob("*.sh"):
            subprocess.run(["bash","-n",str(src)],check=True,timeout=10)
        for src in (ROOT/"scripts").rglob("*.py"):
            ast.parse(src.read_text(),filename=str(src))
        for src in (ROOT/"assets/schemas").glob("*.json"):
            jsonschema.Draft7Validator.check_schema(read(src))
        for src in (ROOT/"assets").rglob("*.yaml"):
            yaml.safe_load(src.read_text())
        docker = (ROOT/"assets/Dockerfile").read_text()
        if 'FROM ${BASE_IMAGE_REF}' not in docker or 'CMD ["/bin/bash"]' not in docker:
            raise ValueError("unexpected base reference or default command")
    attempt("L0.skill",structure)
    def schema():
        scan_config(cfg)
        jsonschema.Draft7Validator(read(ROOT/"assets/schemas/cluster.schema.json")).validate(cfg)
    attempt("L0.schema",schema)
    attempt("L0.source",lambda:verify_source(envelope))
    def rendering():
        from render_config import render
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(envelope,path,out)
            for sh in out.rglob("*.sh"):
                subprocess.run(["bash","-n",str(sh)],check=True,timeout=10)
            doc=yaml.safe_load((out/"launchers/k8s.yaml").read_text())
            if doc["kind"] != "PyTorchJob":
                raise ValueError("unexpected controller")
    attempt("L0.render",rendering)
    missing = sorted(set(envelope["required_inputs"]) | {key for key in BASE_REQUIRED if cfg.get(key) in (None,"",[],"auto")})
    checks.append(check("L0.inputs", "FAIL" if envelope["conflicts"] else "NOT_RUN" if missing else "PASS",
                        "unresolved target" if missing else "config conflict" if envelope["conflicts"] else "target resolved",
                        observed=missing, evidence=["required_inputs.json"]))
    if not missing and not envelope["conflicts"]:
        def locks():
            from image_support import load_toml
            uv = load_toml(cfg["uv_lock_path"])
            if not uv.get("version") or not uv.get("package"):
                raise ValueError("invalid uv lock")
            heavy = read(cfg["heavy_deps_lock_path"])
            jsonschema.Draft7Validator(read(ROOT/"assets/schemas/heavy_deps.schema.json")).validate(heavy)
            for key in ("base_image_digest","training_image_digest"):
                if not re.fullmatch(r"sha256:[0-9a-f]{64}",cfg[key]):
                    raise ValueError("missing manifest digest")
            root = Path(cfg["project_root"]).resolve(strict=True)
            entry = (root/cfg["training_entrypoint"]).resolve(strict=True)
            if not entry.is_file() or not entry.is_relative_to(root):
                raise ValueError("entrypoint must be a project file")
            head = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True, timeout=10)
            if head.strip() != cfg["git_commit"]:
                raise ValueError("git HEAD differs from target commit")
        attempt("L0.artifacts",locks)
    return checks


def assert_fresh(timestamp,cfg):
    age = (dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(timestamp.replace("Z","+00:00"))).total_seconds()
    if not 0 <= age <= cfg["validation_max_age_seconds"]:
        raise ValueError("expired or future-dated evidence")


def cluster(cfg,out):
    from check_cluster import aggregate
    data = read(out/"cluster_checks.json")
    if data.get("config_hash") != digest(cfg):
        raise ValueError("node reports came from a different configuration")
    assert_fresh(data["timestamp"],cfg)
    for node in data["reports"]:
        assert_fresh(node["timestamp"],cfg)
    if exit_checks(aggregate(cfg,data["reports"])):
        raise ValueError("node inventory, compatibility, storage or topology failed")
    return data


def selected_transport(text, backend, gdr):
    # NCCL may use Socket for bootstrap on a perfectly healthy IB fabric.
    routes=re.findall(r"\bvia NET/([^\s]+)",text,flags=re.I)
    matches={"tcp":"socket","ib":"ib","roce":"ib"}
    if backend not in matches:
        raise ValueError("select an explicit transport for acceptance")
    if not routes or any(not x.lower().startswith(matches[backend]+"/") for x in routes):
        raise ValueError("expected channel transport not demonstrated on every recorded inter-node route")
    if gdr and not all("GDRDMA" in x.upper() for x in routes):
        raise ValueError("channel trace does not demonstrate required GPU Direct RDMA")
    return sorted(set(routes))


def validate_ranks(cfg, directory, kind, nodes, gpus, *, target=False):
    rank_files = list(directory.glob("rank-*.json"))
    ranks = [read(x) for x in rank_files]
    world = nodes*gpus
    if sorted(r["rank"] for r in ranks) != list(range(world)):
        raise ValueError("incomplete actual rank inventory")
    if {r["hostname"] for r in ranks} != set(cfg["node_list"][:nodes]):
        raise ValueError("observed host allocation differs from plan")
    if len({digest(r["runtime"]) for r in ranks}) != 1:
        raise ValueError("training runtime differs across ranks")
    for h in cfg["node_list"][:nodes]:
        subset = [r for r in ranks if r["hostname"]==h]
        if sorted(r["local_rank"] for r in subset)!=list(range(gpus)) or len({r["gpu_uuid"] for r in subset})!=gpus:
            raise ValueError("GPU mapping collision or missing local rank")
    metrics = {}
    expected_groups = {}
    net_logs = {}
    for r in ranks:
        if r["world_size"] != world or r["probe"]!=kind:
            raise ValueError("actual world size or probe differs from plan")
        if target and not r.get("target_probe"):
            raise ValueError("real project target-scale probe missing")
        if kind=="smoke" and not r.get("resumed"):
            raise ValueError("checkpoint resume failed")
        if kind=="collective":
            if nodes>1 and not r.get("shared_storage"):
                raise ValueError("missing cross-node checkpoint-path verification")
            keys=set()
            for row in r["metrics"]:
                key=(row["op"],row["bytes"])
                if any(not math.isfinite(row[k]) or row[k]<=0 for k in ("alg_GBps","bus_GBps","latency_us")):
                    raise ValueError("invalid collective metric")
                keys.add(key)
                metrics.setdefault(key,[]).append((row["bus_GBps"],r["rank"],r["hostname"]))
            if len(keys)!=9 or {s[0] for s in keys}!={"all_reduce","all_gather","reduce_scatter"}:
                raise ValueError("collective or message sizes missing")
            expected_groups[r["rank"]] = keys
            if nodes>1:
                logs=list(directory.glob(f"nccl.*.{r['pid']}.log"))
                # PIDs can repeat across container namespaces. Use the hostname printed in the filename.
                if len(logs)>1:
                    logs=[p for p in logs if p.name==f"nccl.{r.get('log_hostname',r['hostname'])}.{r['pid']}.log"]
                if len(logs)!=1:
                    raise ValueError("rank-specific NCCL diagnostics missing")
                net_logs.setdefault(r["hostname"],[]).append(logs[0].read_text(errors="replace"))
    for logs in net_logs.values():
        # A rank can communicate exclusively over NVLink/PCIe and reach the network
        # through another local rank. Require a witnessed external channel on each host.
        selected_transport("\n".join(logs),cfg["network_backend"],cfg.get("gpudirect_rdma"))
    if expected_groups and any(keys != expected_groups[0] for keys in expected_groups.values()):
        raise ValueError("rank benchmark sizes differ")
    worst = [dict(op=key[0],bytes=key[1],min_bus_GBps=min(rows)[0],slow_rank=min(rows)[1],slow_node=min(rows)[2])
             for key,rows in sorted(metrics.items())]
    baseline = cfg.get("bandwidth_baseline_path")
    if metrics and baseline:
        baseline_data=read(baseline)
        matched = [r for r in baseline_data["benchmarks"] if r["nodes"]==nodes and r["gpus_per_node"]==gpus and
                   all(r.get(k)==cfg.get(k) for k in ("network_backend","gpu_architecture","nic_link_speed","num_network_rails"))]
        for row in worst:
            limits=[r["min_bus_GBps"] for r in matched if r["op"]==row["op"] and r["bytes"]==row["bytes"]]
            if len(limits)!=1 or limits[0]<=0 or row["min_bus_GBps"]<limits[0]:
                raise ValueError("missing applicable baseline or measured bandwidth below acceptance")
    if (metrics and baseline and cfg.get("expected_bandwidth") and
            nodes==cfg.get("num_nodes") and gpus==cfg.get("gpus_per_node")):
        largest=max((row for row in worst if row["op"]=="all_reduce"),key=lambda row:row["bytes"])
        if largest["min_bus_GBps"]<cfg["expected_bandwidth"]:
            raise ValueError("target-scale all-reduce below configured expected bandwidth")
    return {"rank_count":world,"runtime":ranks[0]["runtime"],"worst_rank_by_message":worst}


def fingerprint(cfg,node):
    from fingerprint import make_fingerprint
    return make_fingerprint(cfg,node)


def project_file(cfg, path):
    root=Path(cfg["project_root"]).resolve(strict=True)
    file=(root/path).resolve(strict=True)
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError("probe or training entrypoint outside reviewed project")
    return file


def attest(cfg, report_dir, runtime=None):
    """Bind report to today's target, deployment evidence, locks and project files."""
    data = cluster(cfg, report_dir)
    fp = fingerprint(cfg,{**data["reports"][0],"runtime":runtime or {}})
    files = [cfg.get(k) for k in ("uv_lock_path","heavy_deps_lock_path","bandwidth_baseline_path","compatibility_review")]
    project = Path(cfg["project_root"])
    for file in [cfg.get("training_entrypoint"),cfg.get("framework_probe"),cfg.get("target_probe"),cfg.get("jit_warmup_probe"),*(cfg.get("kernel_probes") or {}).values()]:
        if file:
            files.append(project_file(cfg,file))
    # Account for staged, unstaged and non-ignored untracked files. The metadata helper
    # handles secret-like paths and large repositories using the same policy as launches.
    from collect_run_meta import git_state
    git = list(git_state(project))
    if git[0]!=cfg["git_commit"] or git[1] is None:
        raise ValueError("project Git evidence missing or changed")
    return dict(environment_hash=fp["environment_hash"],fingerprint=fp,cluster_hash=digest(data),
                hostnames=cfg["node_list"],framework=cfg["parallel_framework"],
                artifacts={str(p):file_hash(p) for p in files if p}, git=git)


def retained_files(directory):
    runs=list(directory.glob("llm-*/run_meta.json"))
    if len(runs)!=1:
        raise ValueError("expected one coordinator run receipt per probe")
    return [*directory.glob("rank-*.json"),*directory.glob("nccl.*.log"),*runs,
            runs[0].parent/"launch_state.json",runs[0].parent/"resolved_config.json",
            *runs[0].parent.glob("jit-rank-*.json")]


def verify_launch_receipt(cfg,directory,kind,n,g):
    meta_path=next(f for f in retained_files(directory) if f.name=="run_meta.json")
    meta=read(meta_path)
    state=read(meta_path.parent/"launch_state.json")
    resolved=read(meta_path.parent/"resolved_config.json")
    if (resolved.get("config")!=cfg or meta.get("run_status")!="SUCCEEDED" or meta.get("exit_code")!=0
            or meta.get("kind")!=kind or meta.get("run_id")!=meta_path.parent.name
            or meta.get("world_size")!=n*g or state.get("world_size")!=n*g
            or state.get("hosts")!=cfg["node_list"][:n] or state.get("gpus")!=g
            or state.get("image")!=cfg["training_image"]+"@"+cfg["training_image_digest"]):
        raise ValueError("launcher receipt disagrees with the validated image, allocation or run")
    assert_fresh(meta["end_time"],cfg)
    for rank in range(n*g):
        jit=read(meta_path.parent/f"jit-rank-{rank}.json")
        if jit.get("state")!="finished" or jit.get("allowed") != bool(cfg.get("allow_runtime_jit")):
            raise ValueError("rank JIT policy evidence incomplete")
        if jit["allowed"] and not jit.get("warmup",{}).get("profile_hash")==jit.get("profile_hash"):
            raise ValueError("rank JIT warmup profile missing or changed")


def verify_runtime(cfg,directory,kind,target):
    import hashlib
    project=Path(cfg["project_root"])
    for f in directory.glob("rank-*.json"):
        r=read(f)
        rt=r["runtime"]
        arch=rt.get("architecture") or []
        if (".".join(map(str,arch))!=cfg["gpu_architecture"] or rt.get("driver_version")!=cfg["driver_version"] or
                rt.get("framework_version")!=cfg["framework_version"] or rt.get("cuda_runtime_version")!=cfg["container_cuda_version"] or
                not all(rt.get(x) for x in ("pytorch_version","nccl_version","pytorch_cuda_version","python_executable","python_version"))):
            raise ValueError("measured worker versions or compute capability differ from resolved target")
        if kind=="cuda" or target:
            proof=r["kernel_probes"]
            hooks={name:file_hash(project_file(cfg,path)) for name,path in (cfg.get("kernel_probes") or {}).items()}
            heavy=read(cfg["heavy_deps_lock_path"])
            ops=sorted(op for pkg in heavy["packages"] if pkg["package_name"] not in hooks for op in pkg["required_ops"])
            if (proof["hooks"]!=hooks or proof["builtins"]!=ops or proof["precision"]!=cfg["precision"] or
                    not re.fullmatch("[0-9a-f]{64}",proof["protected_snapshot_sha256"]) or
                    proof["heavy_lock_sha256"]!=file_hash(cfg["heavy_deps_lock_path"]) or
                    proof["uv_lock_sha256"]!=file_hash(cfg["uv_lock_path"])):
                raise ValueError("actual kernel, protected dependency, precision or lock evidence changed")
        if kind=="smoke":
            opt_hash=hashlib.sha256(json.dumps(cfg.get("optimizer_config") or {},sort_keys=True).encode()).hexdigest()
            if r.get("precision")!=cfg["precision"] or r.get("optimizer_config_hash")!=opt_hash:
                raise ValueError("precision or optimizer differs from validated configuration")
            if cfg.get("framework_probe") and r.get("framework_probe")!=file_hash(project_file(cfg,cfg["framework_probe"])):
                raise ValueError("framework smoke hook changed")
        if target and (not cfg.get("target_probe") or r.get("target_probe")!=file_hash(project_file(cfg,cfg["target_probe"]))):
            raise ValueError("real target-scale hook missing or changed")


def verify_ready(resolved_dict,report_dir):
    """Production call site; returns only after rechecking evidence, target and expiry."""
    out=Path(report_dir)
    cfg=resolved_dict["config"]
    report=read(out/"preflight.json")
    if (report.get("readiness")!="TRAINING_READY" or report["dry_run"] or report["config_hash"]!=digest(cfg)
            or resolved_dict["required_inputs"] or resolved_dict["conflicts"]):
        raise ValueError("production readiness missing or stale for this target")
    assert_fresh(report["timestamp"],cfg)
    if report["level"]!="L5" or exit_checks(report["checks"]):
        raise ValueError("required target-scale validation incomplete")
    if not re.fullmatch("[0-9a-f]{32}",report.get("run_id","")):
        raise ValueError("invalid campaign ID")
    if exit_checks(static_checks(resolved_dict,out/"resolved_config.json")):
        raise ValueError("current target fails static verification")
    needed=set(cfg.get("required_checks") or [])|{"L0.inputs","L0.artifacts","L0.render","L0.schema","L0.source","L0.skill","cluster"}
    successful={r["check_id"] for r in report["checks"] if r.get("required") and r.get("status")=="PASS"}
    if not needed <= successful:
        raise ValueError("missing mandatory evidence")
    probes=out/"probes"/report["run_id"]
    expected={}
    runtime=None
    for key,kind,n,g in steps(cfg,5):
        if not any(r["check_id"]==key and r["required"] and r["status"]=="PASS" for r in report["checks"]):
            raise ValueError("missing successful required probe")
        directory=probes/key
        measured=validate_ranks(cfg,directory,kind,n,g,target=key=="L5.target")
        verify_launch_receipt(cfg,directory,kind,n,g)
        verify_runtime(cfg,directory,kind,key=="L5.target")
        if key=="L5.target":
            runtime=measured["runtime"]
        for f in retained_files(directory):
            if not f.resolve().is_relative_to(out.resolve()):
                raise ValueError("evidence outside report directory")
            expected[str(f.relative_to(out))]=file_hash(f)
    if not expected or expected!=report["evidence_hashes"]:
        raise ValueError("retained evidence missing or changed")
    actual=attest(cfg,out,runtime)
    if actual!=report["binding"] or actual["fingerprint"]!=report.get("fingerprint"):
        raise ValueError("configuration, code, locks or allocation changed")


def run(envelope,config_path,out,level,authorized,dry):
    out.mkdir(exist_ok=True,parents=True)
    if dry:
        return evaluate(envelope,config_path,out,level,False,True)
    with (out/".validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("a validation campaign already owns this report directory")
        return evaluate(envelope,config_path,out,level,authorized,False)


def evaluate(envelope,config_path,out,level,authorized,dry,save_plan=True):
    cfg=envelope["config"]
    scan_config(cfg)
    if not dry or save_plan:
        out.mkdir(exist_ok=True,parents=True)
    run_id=uuid.uuid4().hex
    checks=static_checks(envelope,config_path)
    static_ok=not exit_checks(checks)
    # Overwrite old READY before any side effects of a new authorized campaign.
    if authorized and not dry:
        write(out/"preflight.json",dict(schema_version=1,run_id=run_id,readiness="PARTIALLY_VALIDATED",
              level=level,checks=[check("campaign","NOT_RUN","new validation in progress")],
              timestamp=now(),dry_run=False,config_hash=digest(cfg)))
    required=set(cfg.get("required_checks") or [])
    level_num=int(level[1:])
    if level_num>1 and not (cfg.get("num_nodes") and cfg.get("gpus_per_node")):
        checks.append(check("validation_scope","NOT_RUN","target nodes or GPUs per node unresolved; no target-scale plan issued"))
    commands=[]
    evidence={}
    binding=None
    available_cluster=False
    try:
        if not static_ok:
            raise ValueError("resolve target before binding cluster inventory")
        binding=attest(cfg,out)
        available_cluster=True
    except (OSError,TypeError,KeyError,ValueError,subprocess.SubprocessError) as e:
        if level_num>=5:
            checks.append(check("cluster","FAIL" if (out/"cluster_checks.json").is_file() else "NOT_RUN",str(e),
                                remediation="refresh per-node inventory and cluster_checks.json in this report directory"))
    if available_cluster:
        checks.extend(cluster(cfg,out)["checks"])
        checks.append(check("cluster","PASS","complete fresh target allocation evidence"))
    target_runtime=None
    stop=not static_ok
    for key,kind,n,g in steps(cfg,level_num):
        directory=out/"probes"/run_id/key
        cmd=[sys.executable,str(ROOT/"scripts/launch.py"),"--config",str(config_path.resolve()),
             "--report-dir",str(directory.resolve()),"--validation-report",str((out/"preflight.json").resolve()),"--nodes",str(n),"--gpus-per-node",str(g),"--probe",kind,"--authorize-validation"]
        if key=="L5.target":
            cmd.append("--probe-arg=--target")
        commands.append(dict(check_id=key,command=cmd,nodes=n,total_gpus=n*g,impact="GPU allocation, bounded compute, logs; smoke/shared tests write fresh checkpoint directories",
                             output=str(directory)))
        reason=None
        if not authorized or dry:
            reason="explicit GPU authorization required; dry-run executes static checks only"
        elif n>cfg["max_test_nodes"] or n*g>cfg["max_test_gpus"]:
            reason="configured node or total GPU limit below requested scope"
        elif stop or (key.startswith("L5.") and not available_cluster):
            reason="prerequisite evidence missing or failed"
        if reason:
            checks.append(check(key,"NOT_RUN",reason))
            continue
        directory.mkdir(parents=True)
        write(out/"validation_plan.json",commands)
        try:
            # The launcher owns process groups, job timeout, cleanup and run metadata.
            # Preserve its stdout/stderr in the bounded run directory.
            with (directory/"launcher.log").open("w") as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"launcher exited {result.returncode}; inspect launcher.log")
            measured=validate_ranks(cfg,directory,kind,n,g,target=key=="L5.target")
            if key=="L5.target":
                target_runtime=measured["runtime"]
            verify_launch_receipt(cfg,directory,kind,n,g)
            verify_runtime(cfg,directory,kind,key=="L5.target")
            for artifact in retained_files(directory):
                evidence[str(artifact.relative_to(out))]=file_hash(artifact)
            checks.append(check(key,"PASS","all planned ranks completed actual probe",observed=measured,evidence=[str(directory)]))
            if kind=="collective":
                if cfg.get("bandwidth_baseline_path"):
                    checks.append(check(key+".performance","PASS","all matched bandwidth baselines satisfied",required=True))
                else:
                    checks.append(check(key+".performance","WARN","throughput recorded; performance regression risk is unquantified without a matched baseline",
                                        required=bool(cfg.get("expected_bandwidth")),evidence=[str(directory)]))
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as e:
            checks.append(check(key,"FAIL",str(e),evidence=[str(directory)],remediation="inspect failing rank and launcher logs"))
            stop=True
    for key in sorted(required|set(cfg.get("optional_checks") or [])):
        found=[r for r in checks if r["check_id"]==key]
        if not found:
            checks.append(check(key,"NOT_RUN","requested check did not produce scoped evidence",required=key in required))
        elif key in required:
            for r in found:
                r["required"]=True
    if target_runtime is not None:
        try:
            final_binding=attest(cfg,out)
            if final_binding!=binding:
                raise ValueError("target changed during validation")
            binding=attest(cfg,out,target_runtime)
            write(out/"environment_fingerprint.json",binding["fingerprint"])
        except (OSError,ValueError,KeyError,TypeError) as e:
            checks.append(check("binding","FAIL",str(e)))
    code=exit_checks(checks)
    if any(r["status"]=="FAIL" and r["required"] for r in checks):
        readiness="BLOCKED"
    elif envelope["required_inputs"]:
        readiness="UNCONFIGURED"
    elif level_num==5 and not code and not dry and evidence and binding:
        readiness="TRAINING_READY"
    elif any(r["check_id"].startswith(("L1.","L2.","L3.","L4.","L5.")) and r["status"]=="PASS" for r in checks):
        readiness="PARTIALLY_VALIDATED"
    else:
        readiness="CONFIGURED"
    report=dict(schema_version=1,run_id=run_id,level=level,readiness=readiness,config_hash=digest(cfg),timestamp=now(),
                dry_run=dry,binding=binding,fingerprint=(binding or {}).get("fingerprint"),
                environment_hash=(binding or {}).get("environment_hash"),evidence_hashes=evidence,checks=checks,plan=commands)
    if not dry or save_plan:
        write(out/("preflight-plan.json" if dry else "preflight.json"),report)
    return report,code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--report-dir",type=Path,required=True)
    p.add_argument("--level",choices=["L"+str(i) for i in range(6)])
    p.add_argument("--authorize-gpu",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    data=read(a.config)
    result,code=run(data,a.config,a.report_dir,a.level or data["config"]["validation_level"],a.authorize_gpu,a.dry_run)
    table(result["checks"])
    print(json.dumps(result))
    return code


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as err:
        print(err,file=sys.stderr)
        sys.exit(2)
