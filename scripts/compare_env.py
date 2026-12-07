#!/usr/bin/env python3
"""Compare node reports, fingerprints or experiments; classify paths and required retests."""
import argparse
import json
import re
from core import SECRET, SECRET_VALUE, read

INSTANCE={"timestamp","start_time","end_time","hostname","gpu_uuid","uuid","job_id","run_id","pci"}
ABI={"pytorch_version","pytorch_cuda_version","cuda_runtime_version","container_cuda_version","gpu_architecture","compiler_version","python_version","driver_version","nccl_version","protected_deps_hash","heavy_deps_hash","training_image_digest"}
def flatten(value,path=()):
    if isinstance(value,dict) and value:
        for key,val in value.items():
            if SECRET.search(key):continue
            yield from flatten(val,(*path,key))
    elif isinstance(value,list) and value:
        redact_next=False
        for i,val in enumerate(value):
            if redact_next:
                yield ".".join((*path,str(i))),"[redacted]"
                redact_next=False
                continue
            redact_next=(isinstance(val,str) and val.startswith("-") and "=" not in val
                         and bool(SECRET.search(val) or re.search(r"(?i)(?:token|password|api[-_]key)$",val)))
            yield from flatten(val,(*path,str(i)))
    else:yield ".".join(path),value

def compare(a,b,expected=()):
    left,right=dict(flatten(a)),dict(flatten(b));out=[]
    for path in sorted(left.keys()|right.keys()):
        if path in left and path in right and left[path]==right[path]:continue
        keys=set(path.split("."))
        instance=bool(keys&INSTANCE) or path in expected
        abi=bool(keys&ABI)
        levels=["L1","L2","L3","L4","L5"] if abi else ["L2","L3","L5"] if re.search(r"nccl|nic|network|rdma|socket",path,re.I) else ["L4","L5"]
        def safe(obj):
            if isinstance(obj,str) and (SECRET_VALUE.search(obj) or SECRET.search(obj)):return "[redacted]"
            return obj
        out.append({"field":path,"operation":"Added" if path not in left else "Removed" if path not in right else "Changed",
                    "before":safe(left.get(path)),"after":safe(right.get(path)),
                    "classification":"Expected Difference" if instance else "Unexpected Difference",
                    "potential_abi_break":abi,"required_revalidation":[] if instance and not abi else levels})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("left");p.add_argument("right")
    p.add_argument("--expected",action="append",default=[],help="reviewed exact field path; ABI retests still apply")
    p.add_argument("--format",choices=["json","table"],default="json");a=p.parse_args()
    rows=compare(read(a.left),read(a.right),a.expected)
    if a.format=="json":print(json.dumps(rows,ensure_ascii=False,indent=2))
    else:
        print("Field\tChange\tBefore → After\tClassification\tPotential ABI Break\tRequired Revalidation")
        for r in rows:print(r["field"],r["operation"],f"{r['before']} → {r['after']}",r["classification"],r["potential_abi_break"],",".join(r["required_revalidation"]),sep="\t")
if __name__=="__main__":main()

