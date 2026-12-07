#!/usr/bin/env python3
"""Coordinator-owned experiment metadata; no command environment or raw diff in logs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from core import digest, file_hash, now, read, scan_config, write
from source_snapshot import relevant, snapshot
from fingerprint import EXPERIMENT, lockhash, make_fingerprint

def git_state(root):
    """Hash the index, working tree diff and relevant untracked files separately."""
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args],stderr=subprocess.DEVNULL,timeout=20)
    try:
        root=Path(root).resolve()
        commit=git("rev-parse","HEAD").decode().strip()
        def names(raw):
            return sorted(p for p in (Path(os.fsdecode(field)) for field in raw.split(b"\0") if field) if relevant(p))
        # NUL-separated path records handle spaces, newlines and non-ASCII paths.
        # Inspect blob IDs for staged changes and only hash relevant working files.
        staged=names(git("diff","--cached","--relative","--name-only","-z","--no-renames","--","."))
        records={}
        if staged:
            for item in git("ls-files","-z","--stage","--",".").split(b"\0"):
                if item:
                    flags,raw=item.split(b"\t",1)
                    records[Path(os.fsdecode(raw))]=flags.decode("ascii")
        index=[(str(path),records.get(path)) for path in staged]
        modified=names(git("diff","--relative","--name-only","-z","--no-renames","--","."))
        untracked=names(git("ls-files","--others","--exclude-standard","-z","--","."))
        def mark(rel):
            path=root/rel
            if path.is_symlink():
                return str(rel),"link",os.readlink(path)
            if path.is_file() and path.resolve().is_relative_to(root):
                return str(rel),path.stat().st_mode & 0o111,file_hash(path)
            return str(rel),"absent",None
        return commit,bool(index or modified or untracked),digest([index,list(map(mark,modified)),list(map(mark,untracked))])
    except (OSError,subprocess.SubprocessError):
        return None,None,None

def start(config_envelope,run_dir,run_id,kind="training",validation_report_path=None):
    run_dir=Path(run_dir)
    c=config_envelope["config"]
    scan_config(c)
    commit,dirty,diff=git_state(c["project_root"]) if c.get("project_root") else (None,None,None)
    snap=run_dir/"config_snapshot.json"
    write(snap,c)
    proof=read(validation_report_path) if validation_report_path and Path(validation_report_path).is_file() else {}
    fp=make_fingerprint(c)
    for key in fp:
        if isinstance(proof.get("fingerprint"),dict) and key in proof["fingerprint"]:
            fp[key]=proof["fingerprint"][key]
    meta={k:c.get(k) for k in ("source_snapshot_path","base_image_digest","training_image_digest","driver_version","framework_version","gpu_type","num_nodes","gpus_per_node","parallel_framework","parallelism_config","optimizer_config","precision","dataset_version","seed","checkpoint_path","log_path")}
    meta.update(schema_version=1,run_id=run_id,job_id=os.environ.get("SLURM_JOB_ID"),kind=kind,git_commit=commit,git_dirty=dirty,git_diff_hash=diff,
                environment_hash=proof.get("environment_hash") or fp["environment_hash"],cuda_version=fp["cuda_runtime_version"],
                pytorch_version=fp["pytorch_version"],nccl_version=fp["nccl_version"],uv_lock_hash=fp["uv_lock_hash"],heavy_deps_hash=fp["heavy_deps_hash"],
                hostname_list=c.get("node_list"),world_size=(c.get("num_nodes") or 0)*(c.get("gpus_per_node") or 0),training_config_hash=digest({k:c.get(k) for k in EXPERIMENT}),
                config_snapshot_path=str(snap),dataset_manifest_hash=lockhash(c.get("dataset_manifest_path")),start_time=now(),end_time=None,exit_code=None,
                validation_report_path=str(validation_report_path) if validation_report_path else None,run_status="STARTED")
    if dirty and not meta["source_snapshot_path"]:
        try:
            meta["source_snapshot_path"]=snapshot(c["project_root"],run_dir)
        except (OSError,UnicodeError,ValueError,subprocess.SubprocessError) as exc:
            # This path is created exclusively for the current run.
            if not isinstance(exc,FileExistsError):
                (run_dir/"source.tar.gz").unlink(missing_ok=True)
            meta["source_snapshot_status"]="unavailable: "+type(exc).__name__
    if meta["source_snapshot_path"]:
        meta["source_snapshot_hash"]=lockhash(meta["source_snapshot_path"])
    write(run_dir/"run_meta.json",meta)
    return meta

def finish(run_dir,meta,exit_code):
    meta.update(end_time=now(),exit_code=exit_code,run_status="SUCCEEDED" if exit_code==0 else "CANCELLED" if exit_code in (-2,-15,130,143) else "FAILED")
    write(Path(run_dir)/"run_meta.json",meta)
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report-dir",type=Path,required=True)
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("start");s.add_argument("--config",required=True);s.add_argument("--run-id",required=True)
    f=sub.add_parser("finish");f.add_argument("--exit-code",type=int,required=True)
    a=p.parse_args()
    if a.cmd=="start":
        if (a.report_dir/"run_meta.json").exists():p.error("run directory already in use")
        m=start(read(a.config),a.report_dir,a.run_id)
    else:m=finish(a.report_dir,read(a.report_dir/"run_meta.json"),a.exit_code)
    print(json.dumps(m))
if __name__=="__main__":main()

