#!/usr/bin/env python3
"""Run bounded official nccl-tests on allocated visible devices or an explicit MPI host allocation."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from core import check, exit_checks, table, write

OPS = ("all_reduce","all_gather","reduce_scatter")


def commands(bindir, nodes, gpus):
    total = len(nodes) * gpus
    for op in OPS:
        exe = Path(bindir) / (op + "_perf")
        cmd = [str(exe), "-b", "1K", "-e", "4M", "-f", "2", "-c", "1", "-n", "5", "-w", "2",
               "-g", str(gpus if len(nodes) == 1 else 1)]
        if len(nodes) > 1:
            hosts = ",".join(f"{node}:{gpus}" for node in nodes)
            cmd = ["mpirun","-np",str(total),"--host",hosts,"--map-by",f"ppr:{gpus}:node",*cmd]
        yield op, cmd


def run_bench(bindir, nodes, gpus, report, timeout):
    total=len(nodes)*gpus
    checks=[]
    for op, cmd in commands(bindir,nodes,gpus):
        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                                    text=True, env={k:v for k,v in os.environ.items() if k!="NCCL_TESTS_SPLIT"})
            raw = result.stdout
            rawfile = report / (op + ".log")
            rawfile.write_text(raw)
            # Inspect the rank inventory; a non-MPI build under mpirun produces many rank zeros.
            ranks = {int(v) for v in re.findall(r"^#\s+Rank\s+(\d+)\s+Group\b", raw, re.M | re.I)}
            if not ranks:
                ranks = {int(v) for v in re.findall(r"^#\s+Rank\s+(\d+)\s+Pid\b", raw, re.M | re.I)}
            errors = re.findall(r"Out of bounds values\s*:\s*(\d+)", raw)
            if result.returncode or ranks != set(range(total)) or errors != ["0"]:
                raise ValueError("rank inventory, correctness summary or process exit failed")
            checks.append(check(op, "PASS", "official ranks and correctness summary verified", evidence=[str(rawfile)]))
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            checks.append(check(op, "FAIL", str(e), remediation="inspect MPI build, placement and retained logs"))
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", required=True)
    p.add_argument("--nodes", nargs="+", required=True)
    p.add_argument("--gpus-per-node", type=int, required=True)
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--authorize-gpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", x) for x in a.nodes) or len(set(a.nodes)) != len(a.nodes):
        p.error("provide unique hostnames")
    if min(a.timeout,a.gpus_per_node) < 1:
        p.error("timeout and GPU count must be positive")
    import json
    plan=dict(commands=[cmd for _,cmd in commands(a.bin_dir,a.nodes,a.gpus_per_node)], nodes=a.nodes,
              total_gpus=len(a.nodes)*a.gpus_per_node, max_seconds=3*a.timeout,
              impact="three GPU collective benchmarks in existing allocation",output=str(a.report_dir))
    print(json.dumps(plan),file=sys.stderr)
    a.report_dir.mkdir(exist_ok=True, parents=True)
    if a.dry_run or not a.authorize_gpu:
        checks = [check("nccl-tests","NOT_RUN","requires allocation and --authorize-gpu",
                        observed=plan)]
    else:
        import socket
        if len(a.nodes)==1 and a.nodes[0]!=socket.gethostname():
            p.error("single-host benchmark must name the current allocated host")
        checks = run_bench(a.bin_dir,a.nodes,a.gpus_per_node,a.report_dir,a.timeout)
    write(a.report_dir/"nccl-tests.json", {"checks":checks})
    table(checks)
    print(json.dumps(checks))
    return exit_checks(checks)


if __name__ == "__main__":
    sys.exit(main())
