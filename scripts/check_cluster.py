#!/usr/bin/env python3
"""Compare allocation membership, required node invariants and transport capabilities."""
import argparse
import json
from pathlib import Path
import re
import sys
from core import check, digest, exit_checks, now, read, scan_config, table, write

MEMORY_UNITS = {"B":1, "KiB":1024, "MiB":1024**2, "GiB":1024**3, "TiB":1024**4,
                "KB":1000, "MB":1000**2, "GB":1000**3, "TB":1000**4}
RATE_UNITS = {"Mb/s":1, "Mbit/s":1, "Mbps":1, "Gb/s":1000, "Gbit/s":1000,
              "Gbps":1000, "Gb/sec":1000, "Mb/sec":1, "Tb/sec":1000000, "Tb/s":1000000, "Tbit/s":1000000, "Tbps":1000000}


def quantity(value, units):
    """Compare in bytes or decimal megabits per second. Require an explicit unit."""
    m=re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z/]+)\s*",str(value))
    if m and m[2] in units and float(m[1])>0:
        return float(m[1])*units[m[2]]
    return None


def positive(value):
    if value is not None and str(value).isdecimal() and int(value)>0:
        return int(value)
    return None


def resource_checks(c,n,test):
    def minimum(key,target,observed,units=None):
        numeric=quantity(target,units) if units else target
        if numeric is None:
            test(key,"a positive quantity with units",target,False)
        else:
            test(key,target,observed,observed is not None and observed>=numeric)
    if c.get("cpu_cores_per_node"):
        minimum("allocated_cpu_count",c["cpu_cores_per_node"],positive(n.get("cpu_cores_per_node")))
    if c.get("memory_per_node"):
        host_kib=positive(n.get("memory_kib"))
        host_bytes=host_kib*1024 if host_kib else None
        limits=[v for v in [host_bytes,positive(n.get("cgroup_memory_limit_bytes"))] if v]
        minimum("available_node_memory_bytes",c["memory_per_node"],min(limits) if limits else None,MEMORY_UNITS)
    if c.get("gpu_memory"):
        sizes=[positive(g.get("memory_mib")) for g in n.get("gpus",[])]
        size=min(sizes)*1024**2 if sizes and all(sizes) else None
        minimum("smallest_gpu_memory_bytes",c["gpu_memory"],size,MEMORY_UNITS)


def link_checks(c,n,ports,test):
    """Site rail map assigns independent fabric IDs to physical ports or TCP interfaces."""
    rdma=c.get("network_backend") in ("roce","ib")
    ids=[]; rates=[]
    devices=c.get("rdma_devices") or []
    numbers=c.get("rdma_ports") or []
    for p in ports:
        if devices and not any(p["device"]==name and (not numbers or p["port"]==port)
                               for name,port in zip(devices,numbers or [None]*len(devices))):
            continue
        ids.append(f"{p['device']}:{p['port']}")
        rates.append(quantity(str(p.get("rate","")).split("(")[0],RATE_UNITS))
    if not rdma:
        for nic in n.get("nics",[]):
            if nic["name"] in (c.get("socket_interfaces") or []) and nic.get("state") in ("up","unknown"):
                ids.append(nic["name"])
                rates.append(positive(nic.get("speed_mbps")))
    if c.get("nic_link_speed"):
        target=quantity(c["nic_link_speed"],RATE_UNITS)
        rate=min(rates) if rates and all(rates) else None
        if target is None:
            test("nic_link_speed","positive per-link rate with explicit bits/s units",c["nic_link_speed"],False)
        else:
            test("nic_link_speed",f">= {target:g} Mb/s per selected link",rate,rate is not None and rate>=target)
    if c.get("num_network_rails"):
        minimum=c["num_network_rails"]
        mapping=n.get("rail_map") or {}
        unique={mapping[k] for k in ids if k in mapping}
        actual=len(unique) if ids and all(k in mapping for k in ids) else None
        if ids and len(set(ids))<minimum:
            test("network_rails",f">= {minimum} independent rails",len(set(ids)),False)
        else:
            test("network_rails",f">= {minimum} site-mapped rails",actual,actual is not None and actual>=minimum)


def host_checks(c,n,scope="all"):
    rows=[]
    def test(key, expected, actual, ok=None):
        status="NOT_RUN" if actual is None else "PASS" if (actual==expected if ok is None else ok) else "FAIL"
        rows.append(check(key,status, f"expected {expected!s}; observed {actual!s}",node=n.get("hostname"),expected=expected,observed=actual,evidence=["node report"]))
    if scope in ("host","all"):
        for key in ("driver_version","gpu_type","gpus_per_node","gpu_architecture"):
            if c.get(key) is not None:
                test(key,c[key],n.get(key))
        resource_checks(c,n,test)
        for g in n.get("gpus",[]):
            for key,field in (("gpu_type","name"),("gpu_architecture","compute_cap"),("driver_version","driver_version")):
                if c.get(key) is not None: test(key+".device",c[key],g.get(field))
        test("gpu_inventory","at least one visible device",len(n.get("gpus",[])),bool(n.get("gpus")))
        health=n.get("gpu_health","")
        # Driver releases rename counters, and unsupported counters are "N/A".
        label=(r"(?:Uncorrectable(?: SRAM| DRAM)?|(?:SRAM|DRAM) Uncorrectable"
               r"(?: Parity| SEC-DED)?|Double Bit|Pending Page Blacklist|"
               r"Pending Page Retirement|Row Remapping Pending|Remapping Failure Occurred)")
        samples=re.findall(r"(?im)^\s*("+label+r")\s*:\s*(\d+|yes|no)\s*$",health)
        errors=[(name,value) for name,value in samples if value.lower()=="yes" or value.isdigit() and int(value)>0]
        if samples:
            test("gpu_health","no reported uncorrectable errors or pending recovery",errors,not errors)
        else:
            rows.append(check("gpu_health","NOT_RUN","no readable numeric ECC or retirement status; hardware health coverage is limited",
                              required=False,node=n.get("hostname"),evidence=["gpu_health"]))
        if c.get("scheduler")=="slurm" and c.get("container_integration")=="pyxis":
            test("slurm_pyxis","--container-image",n.get("pyxis"),"--container-image" in (n.get("pyxis") or ""))
        review=c.get("compatibility_review")
        if review and Path(review).is_file():
            reviewed=read(review)
            keys=("gpu_architecture","driver_version","container_cuda_version","base_image_digest")
            good=all(reviewed.get(k) and reviewed[k]==c.get(k) for k in keys)
            good=good and reviewed.get("supported") is True and bool(reviewed.get("sources")) and bool(reviewed.get("reviewed_at"))
            test("cuda_matrix","reviewed target combination",reviewed.get("supported"),good)
        else:
            test("cuda_matrix","recorded version-specific compatibility review",None)
    if scope in ("topology","all"):
        if c.get("gpus_per_node",0) and c["gpus_per_node"]>1:
            test("gpu_topology","GPU affinity matrix",bool(n.get("gpu_topology")),bool(n.get("gpu_topology")))
        backend=c.get("network_backend")
        ports=[]
        for interface in c.get("socket_interfaces") or []:
            test("socket_interface","interface up",interface,any(x["name"]==interface and x["state"] in ("up","unknown") for x in n.get("nics",[])))
        if backend in ("ib","roce"):
            layer="InfiniBand" if backend=="ib" else "Ethernet"
            ports=[p for p in n.get("rdma",[]) if p["link_layer"]==layer and re.fullmatch(r"(?:4:\s*)?ACTIVE", p["state"].strip(), re.I)]
            test("rdma_link",layer+" active",len(ports),bool(ports))
            for i,dev in enumerate(c.get("rdma_devices") or []):
                allowed=c.get("rdma_ports") or []
                test("rdma_port","active device/port",dev,any(p["device"]==dev and (not allowed or p["port"]==allowed[i]) for p in ports))
            test("rdma_userspace","visible verbs device",n.get("rdma_device_nodes"),"uverbs" in n.get("rdma_device_nodes",""))
            if n.get("verbs_devices") is not None:
                accessible={x["device"] for x in n["verbs_devices"] if x.get("accessible")}
                selected=set(c.get("rdma_devices") or [])
                ok=selected<=accessible if selected else any(p["device"] in accessible for p in ports)
                test("verbs_access","selected HCA has a readable/writable verbs device",sorted(accessible),ok)
            if c.get("gpudirect_rdma") and c.get("rdma_implementation")=="dmabuf":
                dma=n.get("dmabuf") or {}
                visible=bool(dma.get("verbs_symbol")) and "Open Kernel Module" in dma.get("driver_info","")
                reason=("userspace export and open driver observed; actual registration is checked by the GPU probe"
                        if visible else "host-only DMA-BUF capability is inconclusive; require GPU transport evidence")
                rows.append(check("dmabuf_prerequisites","PASS" if visible else "NOT_RUN",reason,required=False,
                                  node=n.get("hostname"),observed=dma,evidence=["dmabuf", "verbs_devices"]))
            if c.get("gpudirect_rdma") and c.get("rdma_implementation")=="peermem":
                test("peer_memory","nvidia_peermem",n.get("modules"),"nvidia_peermem" in n.get("modules",[]))
        link_checks(c,n,ports,test)
        if c.get("num_nodes",0) and c["num_nodes"]>1:
            ntp=str(n.get("ntp_synchronized","")).lower()
            chrony=n.get("chrony") or ""
            synced=ntp in ("yes","true") or bool(re.search(r"(?im)^Leap status\s*:\s*Normal\s*$",chrony))
            rows.append(check("time_sync","PASS" if synced else "WARN" if ntp in ("no","false") else "NOT_RUN",
                              "time sync confirmed" if synced else "clock sync unconfirmed; cross-node log timestamps may be offset",
                              required=False,node=n.get("hostname"),evidence=["chrony","ntp_synchronized"]))
            if c.get("scheduler")!="k8s" and c.get("master_addr"):
                route=n.get("master_route")
                rows.append(check("master_route","PASS" if route else "NOT_RUN",
                                  "kernel routing lookup recorded" if route else "no route lookup recorded; rendezvous tests end-to-end reachability",
                                  required=False,node=n.get("hostname"),observed=route,evidence=["master_ip","master_route"]))
        if backend=="tcp":
            rows.append(check("rdma_link","SKIP","TCP validation uses IP interfaces",required=False,node=n.get("hostname")))
    if scope in ("storage","all"):
        for key in ("dataset_path","checkpoint_path","log_path","local_scratch"):
            if not c.get(key): continue
            field="readable" if key=="dataset_path" else "writable"
            st=n.get("storage",{}).get(key,{})
            test(key,{"path":c[key],field:True},st or None,st.get("path")==c[key] and st.get(field) is True and st.get("exists") is True)
    return rows

def aggregate(c,nodes):
    names=[n.get("hostname") for n in nodes]
    target=c.get("node_list") or []
    equal=bool(target) and sorted(names)==sorted(target) and len(names)==len(set(names))==c.get("num_nodes")
    rows=[check("node_membership","PASS" if equal else "FAIL","allocation reports must cover each target hostname once",expected=target,observed=names)]
    for n in nodes:
        rows+=host_checks(c,n)
    for key in ("driver_version","gpu_type","gpu_architecture","gpus_per_node"):
        vals=[n.get(key) for n in nodes]
        rows.append(check("uniform."+key,"NOT_RUN" if not vals or None in vals else "PASS" if len(set(vals))==1 else "FAIL","allocation-wide comparison",observed=vals))
    fingerprints=[n.get("runtime_fingerprint") for n in nodes]
    if any(fingerprints):
        for key in ("software_hash","training_image_digest","base_image_digest","uv_lock_hash","heavy_deps_hash",
                    "protected_deps_hash","python_executable","pytorch_version","cuda_runtime_version","nccl_version"):
            values=[(fp or {}).get(key) for fp in fingerprints]
            known=all(values)
            same=known and len(set(values))==1
            target=c.get(key)
            rows.append(check("runtime."+key,"NOT_RUN" if not known else "PASS" if same and (not target or values[0]==target) else "FAIL",
                              "attached training-runtime evidence across allocated nodes",expected=target,observed=values))
    for key in ("kernel","os_version","host_cuda_toolkit_version","cpuset","gpu_topology"):
        if len({n.get(key) for n in nodes})>1:
            rows.append(check("variation."+key,"WARN","node variation may affect kernel, scheduling or performance; review before allocating",required=False))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--reports",nargs="+",required=True)
    p.add_argument("--report-dir",type=Path)
    p.add_argument("--scope",choices=["cluster","host","storage","topology"],default="cluster")
    a=p.parse_args()
    c=read(a.config)["config"]
    nodes=[read(path) for path in a.reports]
    try:
        for node in nodes:
            scan_config(node)
    except ValueError:
        p.error("credential-like input in external node report; provide a sanitized report")
    rows=aggregate(c,nodes) if a.scope=="cluster" else [r for n in nodes for r in host_checks(c,n,a.scope)]
    result={"schema_version":1,"timestamp":now(),"config_hash":digest(c),"nodes":[n["hostname"] for n in nodes],"reports":nodes,"checks":rows}
    if a.report_dir: write(a.report_dir/(a.scope+"_checks.json"),result)
    table(rows)
    print(json.dumps(result))
    return exit_checks(rows)

if __name__=="__main__":
    sys.exit(main())

