#!/usr/bin/env python3
"""Plan and supervise one bounded distributed probe or explicitly authorized training run."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess as sp
import sys
import time
import uuid
import yaml
import jsonschema

from core import ROOT, PLACEHOLDER, digest, read, scan_config, write
from render_config import atomic_text, k8s_manifest, pinned, wall_seconds

SCRIPTS = ROOT/"scripts"
SSH = ["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=8","--"]


def mount_plan(c, execution, reports):
    ordered = [(c["project_root"],True),(str(ROOT),True),(c.get("dataset_path"),True),
               (c.get("checkpoint_path"),False),(c.get("log_path"),False),
               (c.get("local_scratch"),False),(c.get("uv_cache_dir"),False),
               (c.get("hf_cache_dir"),False),(c.get("jit_cache_dir"),False),
               (c.get("triton_cache_dir"),False),(c.get("torch_extensions_dir"),False),
               (c.get("uv_lock_path"),True),(c.get("heavy_deps_lock_path"),True),
               (c.get("dataset_manifest_path"),True),(c.get("compatibility_review"),True),
               (c.get("nccl_tests_dir"),True),(str(reports),False),(str(execution),False)]
    mounts = {}
    for path, readonly in ordered:
        if not path:
            continue
        if not Path(path).is_absolute() or path == "/" or any(x in path for x in (",", ":", "\n")):
            raise ValueError("runtime mounts require absolute, non-root paths without separators (: , newline)")
        mounts[path] = mounts.get(path,True) and readonly
    return sorted(mounts.items(), key=lambda item:len(Path(item[0]).parts))


def state(envelope, a, run_id):
    c = dict(envelope["config"])
    scan_config(c)
    problems = list(jsonschema.Draft7Validator(read(ROOT/"assets/schemas/cluster.schema.json")).iter_errors(c))
    if problems:
        raise ValueError("resolved configuration schema error at " + ".".join(map(str,problems[0].path)))
    if not isinstance(c.get("training_args"),list) or not all(isinstance(i,str) for i in c["training_args"]):
        raise ValueError("training_args must be a string array")
    entrypoint = Path(c.get("training_entrypoint") or "")
    if entrypoint.is_absolute() or ".." in entrypoint.parts or str(entrypoint).startswith("-") or entrypoint.suffix != ".py":
        raise ValueError("training_entrypoint must be a project-relative Python file")
    if envelope.get("required_inputs") or envelope.get("conflicts") or PLACEHOLDER.search(json.dumps(c)):
        raise ValueError("resolve required_inputs, conflicts and placeholders before launch")
    c.setdefault("rendezvous_timeout_seconds", 120)
    c["training_python"] = c.get("training_python") or "/opt/llm/bin/python"
    scheduler = "kubernetes" if c["scheduler"] == "k8s" else c["scheduler"]
    if a.scheduler and a.scheduler != scheduler:
        raise ValueError("wrapper does not match resolved scheduler")
    if not Path(c["training_python"]).is_absolute() or c["rendezvous_backend"] not in ("static","c10d"):
        raise ValueError("require absolute training_python and static or c10d rendezvous")
    if c.get("port_attempts") and not 1 <= c["port_attempts"] <= 16:
        raise ValueError("port_attempts outside 1..16")
    if scheduler != "kubernetes" and not c.get("master_addr"):
        raise ValueError("master_addr is required")
    if not isinstance(c.get("master_port"),int) or not 1<=c["master_port"]<=65535:
        raise ValueError("a coordinated master port is required")
    hosts = c.get("node_list") or []
    if len(hosts) != c["num_nodes"] or len(set(hosts)) != len(hosts) or any(not re.fullmatch(r"[a-zA-Z0-9][\w.-]*",n) for n in hosts):
        raise ValueError("node_list must contain unique allocated hostnames for every target node")
    nodes = a.nodes if a.nodes is not None else c["num_nodes"]
    gpus = a.gpus_per_node if a.gpus_per_node is not None else c["gpus_per_node"]
    if not 1<=nodes<=len(hosts) or not 1<=gpus<=c["gpus_per_node"]:
        raise ValueError("requested scope exceeds configured allocation")
    if a.probe:
        if nodes>c["max_test_nodes"] or nodes*gpus>c["max_test_gpus"]:
            raise ValueError("probe exceeds max_test_nodes or max_test_gpus")
    elif nodes != len(hosts) or gpus != c["gpus_per_node"]:
        raise ValueError("production scope must equal validated target")
    if scheduler == "local" and nodes != 1:
        raise ValueError("local launcher requires one node")
    if a.probe_arg and not (a.probe=="smoke" and a.probe_arg==["--target"]):
        raise ValueError("only --probe-arg=--target for smoke is supported")
    if scheduler in ("ssh","local") and c["container_runtime"] not in ("docker","apptainer"):
        raise ValueError("SSH/local runtime must be docker or apptainer")
    if scheduler == "slurm" and c.get("container_integration") not in ("pyxis","apptainer"):
        raise ValueError("Slurm container_integration requires site-supported pyxis or apptainer")
    if scheduler == "kubernetes" and c.get("network_backend") in ("ib","roce") and not c.get("rdma_resource_name"):
        raise ValueError("the Kubernetes RDMA device plugin resource name is required")
    if scheduler == "kubernetes" and (not c.get("namespace") or not c.get("pvc_name") or not c.get("pvc_mount_path")):
        raise ValueError("Kubernetes requires namespace, pvc_name and pvc_mount_path")
    if scheduler not in ("slurm","ssh","kubernetes","local") or not pinned(c):
        raise ValueError("require supported scheduler and immutable training image")
    reports = a.report_dir.resolve()
    execution = reports/run_id
    state_path = execution/"launch_state.json"
    config_path = execution/"resolved_config.json"
    if a.probe:
        entry = [str(SCRIPTS/"smoke_train.py"),"--probe",a.probe,"--config",str(config_path),
                 "--report-dir",str(reports),"--expected-nodes",str(nodes),"--expected-gpus",str(gpus),*a.probe_arg]
    else:
        entry = [c["training_entrypoint"],*c["training_args"]]
    if c.get("max_restarts",0) and a.probe:
        c["max_restarts"] = 0
    timeout = c["test_timeout_seconds"] if a.probe else wall_seconds(c["walltime"])
    return dict(config=c, scheduler=scheduler, hosts=hosts[:nodes], gpus=gpus, world_size=nodes*gpus,
                timeout=timeout, run_id=run_id, rdzv_id=str(c["rendezvous_id"])+"-"+run_id, probe=a.probe,
                entry=entry, report_dir=str(reports),execution_dir=str(execution), state_path=str(state_path),
                image=pinned(c), mounts=mount_plan(c,execution,reports))


def slurm_commands(s):
    c = s["config"]
    n, g = len(s["hosts"]),s["gpus"]
    direct = c.get("slurm_layout") == "per_gpu"
    prefix = ["srun","--kill-on-bad-exit=1",f"--nodes={n}","--nodelist="+",".join(s["hosts"])]
    verify = []
    bind = [path+":"+path+(":ro" if readonly else ":rw") for path,readonly in s["mounts"]]
    args = [f"--ntasks={n*g if direct else n}",f"--ntasks-per-node={g if direct else 1}",
            f"--gpus-per-node={g}","--gpu-bind=none","--distribution=block:block",
            "--output="+s["execution_dir"]+"/slurm-%N-%t.out","--error="+s["execution_dir"]+"/slurm-%N-%t.err"]
    allocation_cpus = os.environ.get("SLURM_JOB_CPUS_PER_NODE","")
    if allocation_cpus:
        tokens = allocation_cpus.split(",")
        counts = [int(token.split("(")[0]) for token in tokens]
        cpus = min(counts) // (g if direct else 1)
        if cpus < 1:
            raise ValueError("insufficient allocated CPU cores for Slurm process layout")
        args += [f"--cpus-per-task={cpus}","--cpu-bind=cores"]
    local_image = c.get("runtime_image_path") or c.get("apptainer_image")
    if local_image:
        verify.append(prefix+[f"--ntasks={n}","--ntasks-per-node=1","python3",str(SCRIPTS/"launch_host.py"),
                              s["state_path"],"--verify-image"])
    if c["container_integration"]=="pyxis":
        image = local_image
        if not image:
            if not c.get("allow_network_access"):
                raise ValueError("offline Pyxis requires locally verified squashfs artifact")
            registry, sep, rest = s["image"].partition("/")
            if not sep:
                raise ValueError("Pyxis requires registry-qualified image")
            image = registry+"#"+rest
        args += ["--container-image="+image,"--container-mounts="+",".join(bind)]
    else:
        if not local_image:
            raise ValueError("Apptainer requires verified SIF artifact")
        args += ["apptainer","exec","--nv","--bind",",".join(bind),local_image]
    cmd = prefix+args+[c["training_python"],str(SCRIPTS/"launch_node.py"),s["state_path"]]
    return verify, [cmd]


def commands(s):
    if s["scheduler"]=="slurm":
        return slurm_commands(s)
    if s["scheduler"]=="kubernetes":
        k = ["kubectl","--request-timeout=20s","-n",s["config"]["namespace"]]
        file = str(Path(s["execution_dir"])/"job.yaml")
        return [], [k+["create","-f",file]]
    local = ["python3",str(SCRIPTS/"launch_host.py"),s["state_path"]]
    jobs,verify=[],[]
    for i,host in enumerate(s["hosts"]):
        cmd = local+[str(i)]
        if s["scheduler"]=="ssh":
            # OpenSSH passes remote argv through a login shell. Quote once here.
            verify.append([*SSH,host,shlex.join(["test","-r",s["state_path"]])])
            cmd = [*SSH,host,shlex.join(cmd)]
        jobs.append(cmd)
    return verify,jobs


def query(cmd, timeout=25):
    r = sp.run(cmd,stdout=sp.PIPE,stderr=sp.PIPE,text=True,timeout=timeout)
    if r.returncode:
        raise ValueError(f"{cmd[0]} {cmd[1]} returned {r.returncode}; check site capability and permissions")
    return r.stdout


def capabilities(s):
    c=s["config"]
    if s["scheduler"]=="slurm":
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_NODELIST"):
            raise ValueError("launch requires an existing Slurm allocation")
        allocated = query(["scontrol","show","hostnames",os.environ["SLURM_JOB_NODELIST"]]).splitlines()
        if [h for h in allocated if h in s["hosts"]] != s["hosts"]:
            raise ValueError("Slurm allocation or node order differs from validated node_list")
        if c.get("partition") and os.environ.get("SLURM_JOB_PARTITION") != c["partition"]:
            raise ValueError("Slurm partition differs from resolved allocation")
        if c.get("account") and os.environ.get("SLURM_JOB_ACCOUNT") != c["account"]:
            raise ValueError("Slurm account differs from resolved allocation")
        if c.get("container_integration")=="pyxis" and "--container-image" not in query(["srun","--help"]):
            raise ValueError("Slurm allocation has no Pyxis container-image option")
    if s["scheduler"]=="kubernetes":
        k=["kubectl","--request-timeout=15s","-n",c["namespace"]]
        resources = query(k+["api-resources","--api-group=kubeflow.org","-o","name"]).splitlines()
        if "pytorchjobs.kubeflow.org" not in resources:
            raise ValueError("PyTorchJob v1 CRD unavailable")
        # An active legacy Training Operator Deployment is a separate capability.
        deployment = c.get("operator_deployment") or "kubeflow/training-operator"
        ns,name = deployment.split("/",1)
        operator = json.loads(query(["kubectl","--request-timeout=15s","-n",ns,"get","deployment",name,"-o","json"]))
        if not operator.get("status",{}).get("availableReplicas"):
            raise ValueError("Training Operator deployment unavailable")
        claim=json.loads(query(k+["get","pvc",c["pvc_name"],"-o","json"]))
        if claim.get("status",{}).get("phase")!="Bound":
            raise ValueError("PVC is not Bound")
        if len(s["hosts"])>1 and "ReadWriteMany" not in claim["spec"]["accessModes"]:
            raise ValueError("multi-node shared run directory needs a ReadWriteMany PVC")
        if c.get("gang_scheduler"):
            if c["gang_scheduler"]!="volcano":
                raise ValueError("supported gang scheduler is volcano")
            query(k+["get","crd","podgroups.scheduling.volcano.sh"])
            if not any("volcano" in arg for container in operator["spec"]["template"]["spec"]["containers"]
                       for arg in container.get("args",[])):
                raise ValueError("confirm Operator is configured for Volcano gang scheduling")
        for host in s["hosts"]:
            node=json.loads(query(k+["get","node",host,"-o","json"]))
            alloc=node["status"]["allocatable"]
            if int(alloc.get("nvidia.com/gpu",0))<s["gpus"] or (c.get("rdma_resource_name") and
                  int(alloc.get(c["rdma_resource_name"],0))<1):
                raise ValueError("required Kubernetes GPU/RDMA resource unavailable on "+host)
        query(k+["create","--dry-run=server","--validate=strict","-f",str(Path(s["execution_dir"])/"job.yaml"),"-o","name"])


def supervise(s, jobs):
    children, logs = [], []
    successful = False
    directory = Path(s["execution_dir"])
    deadline = time.monotonic()+s["timeout"]
    try:
        for i,cmd in enumerate(jobs):
            stream=(directory/f"launcher-{i}.log").open("xb")
            logs.append(stream)
            children.append(sp.Popen(cmd,stdin=sp.DEVNULL,stdout=stream,stderr=sp.STDOUT,start_new_session=True))
        while True:
            codes=[p.poll() for p in children]
            if any(v not in (None,0) for v in codes) or all(v is not None for v in codes):
                successful = all(v==0 for v in codes)
                break
            if time.monotonic()>=deadline:
                raise TimeoutError("job deadline exceeded")
            time.sleep(.25)
    finally:
        if children and not successful:
            write(directory/"cancelled.json", {"run_id":s["run_id"],"reason":"coordinator stopping remaining processes"})
            for p in children:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            if s["scheduler"]=="ssh":
                def remote_cancel(item):
                    i,host = item
                    cmd=["python3",str(SCRIPTS/"launch_host.py"),s["state_path"],str(i),"--cancel"]
                    try:
                        result=sp.run([*SSH,host,shlex.join(cmd)],stdout=sp.DEVNULL,stderr=sp.DEVNULL,timeout=12)
                        return {"node":host,"confirmed":result.returncode==0}
                    except (OSError,sp.TimeoutExpired):
                        return {"node":host,"confirmed":False}
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    receipts=list(pool.map(remote_cancel,enumerate(s["hosts"][:len(children)])))
                write(directory/"remote-cancellation.json",receipts)
                if not all(r["confirmed"] for r in receipts):
                    print("remote stop unconfirmed; inspect remote-cancellation.json and run-specific process receipts",file=sys.stderr)
            for p in children:
                try:
                    p.wait(timeout=4)
                except sp.TimeoutExpired:
                    try:
                        os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
        for stream in logs:
            stream.close()
        write(directory/"launcher_results.json", [dict(index=i,exit_code=p.poll()) for i,p in enumerate(children)])
    return next((min(255,max(1,v if v>=0 else 128-v)) for v in codes if v not in (None,0)),0)


def kubernetes_run(s, cmd):
    k=cmd[:cmd.index("create")]
    name=s["run_id"]
    deadline=time.monotonic()+s["timeout"]
    created=False
    try:
        try:
            query(cmd)
            created=True
        except (ValueError,sp.TimeoutExpired):
            # Admission can succeed even when the response is lost. Reconcile by run label.
            existing = json.loads(query(k+["get","pytorchjob",name,"-o","json","--ignore-not-found"]) or "{}")
            created = existing.get("metadata",{}).get("labels",{}).get("llm-run")==name
            if not created:
                raise
        failures=0
        while time.monotonic()<deadline:
            try:
                job=json.loads(query(k+["get","pytorchjob",name,"-o","json"]))
                failures=0
            except (ValueError,sp.TimeoutExpired):
                failures+=1
                if failures>=3:
                    raise
                time.sleep(min(1,max(0,deadline-time.monotonic())))
                continue
            cond=job.get("status",{}).get("conditions",[])
            write(Path(s["execution_dir"])/"controller-status.json",
                  [{"type":v.get("type"),"status":v.get("status"),"reason":v.get("reason")} for v in cond])
            active={v["type"] for v in cond if v.get("status")=="True"}
            if "Failed" in active or "Succeeded" in active:
                return int("Failed" in active)
            time.sleep(min(3,max(0,deadline-time.monotonic())))
        raise TimeoutError("PyTorchJob deadline exceeded")
    except BaseException:
        if created:
            # Only cancel this unique run. Logs/metadata on PVC survive deletion.
            sp.run(k+["delete","pytorchjob",name,"--wait=false"],timeout=25,check=False,stdout=sys.stderr)
        raise


def launch(a):
    envelope=read(a.config)
    run_id="llm-"+uuid.uuid4().hex[:20]
    s=state(envelope,a,run_id)
    c=s["config"]
    verify,jobs=commands(s)
    plan={"run_id":run_id, "resource_scope":{"hosts":s["hosts"],"gpus_per_node":s["gpus"],
          "world_size":s["world_size"],"timeout_seconds":s["timeout"]},
          "commands":verify+jobs,"entry_argv":s["entry"],"image":s["image"],"output":s["execution_dir"],
          "impact":"start allocated GPU processes and write rank logs, checkpoints and metadata"}
    plan["container_runtime"]=c["container_runtime"]
    plan["mounts"]=s["mounts"]
    plan["layout"]="one task per GPU" if s["scheduler"]=="slurm" and c.get("slurm_layout")=="per_gpu" else "one torchrun per node"
    if s["scheduler"]=="kubernetes":
        plan["manifest"]=k8s_manifest(c,hosts=s["hosts"],gpus=s["gpus"],name=run_id,state=s["state_path"],timeout=s["timeout"])
    if a.dry_run or not (a.authorize_training or a.authorize_validation):
        print(json.dumps(plan,indent=2))
        return 0
    if (a.probe and not a.authorize_validation) or (not a.probe and not a.authorize_training):
        raise ValueError("authorization does not match requested launch")
    if s["scheduler"]!="local" and not c["allow_job_submission"]:
        raise ValueError("allow_job_submission=false")
    from preflight import verify_source
    verify_source(envelope)
    from resolve_config import BASE_REQUIRED
    if any(c.get(key) in (None,"",[],"auto") for key in BASE_REQUIRED):
        raise ValueError("effective configuration is incomplete; regenerate resolved_config.json")
    if not a.probe:
        from preflight import verify_ready
        verify_ready(envelope, a.report_dir.resolve())
        validated = read(a.report_dir/"preflight.json")
        evidence = a.report_dir/"probes"/validated["run_id"]/"L5.target"
        s["validated_git"]=validated["binding"]["git"]
        from source_snapshot import source_manifest
        manifest=source_manifest(c["project_root"])
        s["validated_gpu_uuids"] = {host:{} for host in s["hosts"]}
        for path in evidence.glob("rank-*.json"):
            rank = read(path)
            s["validated_gpu_uuids"][rank["hostname"]][str(rank["local_rank"])] = rank["gpu_uuid"]
            s["validated_runtime_hash"]=digest(rank["runtime"])
    if a.probe:
        reports=Path(s["report_dir"])
        reports.mkdir(parents=True,exist_ok=True)
        if any(reports.glob("rank-*.json")) or any(reports.glob("llm-*/run_meta.json")):
            raise ValueError("probe evidence directory already contains another run")
        with (reports/".probe-owner").open("x") as claim:
            claim.write(run_id)
    directory=Path(s["execution_dir"])
    directory.mkdir(parents=True,exist_ok=False,mode=0o700)
    from collect_run_meta import start,finish
    meta=start(envelope,directory,run_id,kind=a.probe or "training",
               validation_report_path=str(a.validation_report.resolve() if a.probe and a.validation_report else a.report_dir.resolve()/"preflight.json"))
    meta.update(num_nodes=len(s["hosts"]),gpus_per_node=s["gpus"],world_size=s["world_size"],hostname_list=s["hosts"])
    if s["scheduler"]=="kubernetes":
        meta["job_id"]=run_id
    write(directory/"run_meta.json",meta)
    code=1
    try:
        write(directory/"resolved_config.json",envelope)
        write(directory/"plan.json",plan)
        if not a.probe:
            write(directory/"source_manifest.json",manifest)
        write(s["state_path"],s)
        if s["scheduler"]=="kubernetes":
            pvc=Path(c["pvc_mount_path"])
            # Image-local ephemeral caches may live outside this PVC. Shared inputs,
            # project, skill code, reports and durable outputs must be visible.
            for path in [ROOT,directory,Path(c["project_root"]),*[Path(c[k]) for k in
                         ("log_path","dataset_path","checkpoint_path","uv_lock_path","heavy_deps_lock_path",
                          "compatibility_review","dataset_manifest_path") if c.get(k)]]:
                if not path.is_relative_to(pvc):
                    raise ValueError(f"{path} must be below PVC mount {pvc}")
            doc=k8s_manifest(c,hosts=s["hosts"],gpus=s["gpus"],name=run_id,
                             state=s["state_path"],timeout=s["timeout"])
            atomic_text(directory/"job.yaml",yaml.safe_dump(doc,sort_keys=False))
        capabilities(s)
        for cmd in verify:
            query(cmd,timeout=s["timeout"])
        code=kubernetes_run(s,jobs[0]) if s["scheduler"]=="kubernetes" else supervise(s,jobs)
        if a.probe and code==0:
            from fingerprint import make_fingerprint
            # Only rank evidence from this distinct probe directory may describe its image.
            sample=read(a.report_dir/"rank-0.json")["runtime"]
            fp=make_fingerprint(c,{"runtime":sample,"driver_version":sample["driver_version"]})
            write(directory/"environment_fingerprint.json",fp)
            meta.update(environment_hash=fp["environment_hash"],driver_version=sample["driver_version"],
                        cuda_version=fp["cuda_runtime_version"],pytorch_version=fp["pytorch_version"],
                        nccl_version=fp["nccl_version"],framework_version=sample["framework_version"])
        return code
    except KeyboardInterrupt:
        code=130
        raise
    except (TimeoutError,sp.TimeoutExpired):
        code=124
        raise
    except Exception:
        code=1
        raise
    finally:
        finish(directory,meta,code)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True,help="resolved_config.json")
    p.add_argument("--report-dir",type=Path,required=True,help="validated directory or dedicated probe evidence directory")
    p.add_argument("--validation-report",type=Path,help="parent preflight report for a bounded probe")
    p.add_argument("--scheduler",choices=["local","ssh","slurm","kubernetes"])
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true",help="print command arrays and bounds (default)")
    mode.add_argument("--authorize-validation",action="store_true",help="approved bounded GPU probe")
    mode.add_argument("--authorize-training",action="store_true",help="approved production run after readiness gate")
    p.add_argument("--probe",choices=["cuda","collective","smoke"])
    p.add_argument("--nodes",type=int)
    p.add_argument("--gpus-per-node",type=int)
    p.add_argument("--probe-arg",action="append",default=[],help="only --probe-arg=--target for L5")
    return p


if __name__=="__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    try:
        sys.exit(launch(parser().parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
    except (sp.TimeoutExpired,TimeoutError) as error:
        print(f"launch timed out: {error}",file=sys.stderr)
        sys.exit(124)
    except (ValueError,KeyError,OSError,TypeError) as error:
        print(f"launch blocked: {error}",file=sys.stderr)
        sys.exit(2)
