#!/usr/bin/env python3
"""LLM Training Environment Engineering & Validation. Defaults to read-only inspection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import yaml
from core import ROOT, read, write, scan_config
from resolve_config import input_report, resolve

def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("mode",nargs="?",default="inspect",choices="inspect generate build validate diagnose compare".split())
    p.add_argument("--config",type=Path,default=ROOT/"assets/cluster.yaml",help="target cluster.yaml")
    p.add_argument("--report-dir",type=Path,help="dedicated output directory; inspect prints only unless provided")
    p.add_argument("--project",type=Path,help="directory to inspect without recursive scanning")
    p.add_argument("--discovered",type=Path,help="explicit report from intended target, for resolution")
    p.add_argument("--base-archive",type=Path,help="local OCI base archive for offline verification")
    p.add_argument("--level",choices=[f"L{i}" for i in range(6)])
    p.add_argument("--dry-run",action="store_true",help="plan without build, dispatch or persistent writes")
    for flag in ("authorize-build","authorize-push","authorize-network","authorize-gpu","offline-builder"):
        p.add_argument("--"+flag,action="store_true")
    p.add_argument("--log",action="append",type=Path,help="existing log for diagnosis")
    p.add_argument("--left",type=Path);p.add_argument("--right",type=Path)
    p.add_argument("--expected",action="append",default=[]);p.add_argument("--format",choices=["json","table"],default="json")
    return p

def main():
    p=parser();a=p.parse_args()
    def script(name,*args,**kwargs):
        return subprocess.run([sys.executable if name.endswith(".py") else "bash",str(ROOT/"scripts"/name),*map(str,args)],**kwargs)
    if a.mode=="compare":
        if not a.left or not a.right:p.error("compare needs --left and --right")
        return script("compare_env.py",a.left,a.right,"--format",a.format,*[v for k in a.expected for v in ("--expected",k)]).returncode
    if a.mode=="diagnose":
        if not a.log:p.error("diagnose needs --log")
        return script("diagnose.py",*a.log).returncode
    discovered=read(a.discovered) if a.discovered else None
    env=resolve(a.config,discovered)
    if a.mode=="inspect":
        if a.dry_run:
            print(json.dumps({"mode":"inspect","command":["bash","scripts/discover_env.sh","--project",str(a.project or Path.cwd())],"impact":"local read-only sample","output":str(a.report_dir or "stdout")}))
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Path(tmp)/"config.json"; write(cfg,env)
            result=script("discover_env.sh","--config",cfg,"--project",a.project or env["config"].get("project_root") or Path.cwd(),capture_output=True,text=True)
        if result.returncode:
            print(result.stderr,file=sys.stderr);return result.returncode
        data=json.loads(result.stdout)
        if not a.discovered and data["hostname"] in (env["config"].get("node_list") or []):
            env=resolve(a.config,data)
        if a.report_dir:
            write(a.report_dir/"discovered_env.json",data)
            write(a.report_dir/"resolved_config.json",env)
            write(a.report_dir/"required_inputs.json",input_report(env))
        print(json.dumps(data,ensure_ascii=False));return 0
    if not a.report_dir and not a.dry_run:p.error("--report-dir required; use a dedicated work directory")
    requested=(a.report_dir or Path.cwd()).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp) if a.dry_run else requested
        path=out/"resolved_config.json"
        write(path,env)
        write(out/"required_inputs.json",input_report(env))
        dry=["--dry-run"] if a.dry_run else []
        if a.mode=="generate":
            code=script("render_config.py","--config",path,"--report-dir",requested,*dry).returncode
            return code or (2 if env["conflicts"] else 0)
        if a.mode=="build":
            flags=["--"+k.replace("_","-") for k in ("authorize_build","authorize_push","authorize_network","offline_builder") if getattr(a,k)]
            if a.base_archive:flags+=["--base-archive",str(a.base_archive)]
            return script("build_image.sh","--config",path,"--report-dir",requested,*dry,*flags).returncode
        if a.dry_run:
            from preflight import evaluate
            from core import table
            result,code=evaluate(env,requested/"resolved_config.json",requested,a.level or env["config"]["validation_level"],False,True,save_plan=False)
            table(result["checks"])
            print(json.dumps(result,ensure_ascii=False))
            return code
        flags=["--authorize-gpu"] if a.authorize_gpu else []
        if a.level:flags+=["--level",a.level]
        return script("preflight.py","--config",path,"--report-dir",out,*flags,*dry).returncode

if __name__=="__main__":
    try:sys.exit(main())
    except (ValueError,OSError,yaml.YAMLError) as e:
        print("configuration or I/O error: "+(type(e).__name__ if isinstance(e,yaml.YAMLError) else str(e)),file=sys.stderr)
        sys.exit(2)

