#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/lib/common.sh"
config=''
project=''
runtime_file=''
rail_map=''
while (($#)); do
    case "$1" in
        --config) config="${2:?resolved JSON required}"; shift 2;;
        --runtime-fingerprint) runtime_file="${2:?runtime fingerprint path required}"; shift 2;;
        --rail-map) rail_map="${2:?site rail map JSON path required}"; shift 2;;
        --project) project="${2:?project path required}"; shift 2;;
        -h|--help) echo "Usage: discover_env.sh [--config resolved_config.json] [--project DIR] [--runtime-fingerprint FILE] [--rail-map FILE] > node.json"; exit 0;;
        *) echo "Unknown argument" >&2; exit 2;;
    esac
done
need jq
need timeout
if [[ -n "$config" ]]; then
    jq -e '.config | type=="object"' "$config" >/dev/null
    [[ -n "$project" ]] || project="$(jq -r '.config.project_root // empty' "$config")"
fi
runtime='null'
if [[ -n "$runtime_file" ]]; then
    # Keep only measured software fields and image identities from this allocation.
    runtime="$(jq -ec 'select(.schema_version==1 and (.software_hash|test("^[a-f0-9]{64}$"))) |
      {software_hash,training_image_digest,base_image_digest,uv_lock_hash,heavy_deps_hash,protected_deps_hash,
       python_executable,python_version,pytorch_version,pytorch_cuda_version,cuda_runtime_version,nccl_version,compiler_version}' "$runtime_file")"
fi
rails='{}'
if [[ -n "$rail_map" ]]; then
    rails="$(jq -ec 'select(type=="object" and all(to_entries[]; (.key|test("^[A-Za-z0-9_.:-]+$")) and (.value|type=="string" and length>0)))' "$rail_map")"
fi
# memory.max from this cgroup or an ancestor can constrain the actual node budget.
cg_limits="$(for mode in v2 v1; do
    if [[ $mode == v2 ]]; then
        group=$(awk -F: '$1=="0"{print $3;exit}' /proc/self/cgroup)
        cgroot=/sys/fs/cgroup
        cap=memory.max
    else
        group=$(awk -F: '$2 ~ /(^|,)memory(,|$)/{print $3;exit}' /proc/self/cgroup)
        cgroot=/sys/fs/cgroup/memory
        cap=memory.limit_in_bytes
    fi
    [[ -n "$group" && "$group" != *..* ]] || continue
    dir="$cgroot${group%/}"
    while [[ $dir == "$cgroot" || $dir == "$cgroot/"* ]]; do
        if [[ -r "$dir/$cap" ]]; then cat "$dir/$cap"; fi
        [[ "$dir" != "$cgroot" ]] || break
        dir=${dir%/*}
    done
done | jq -Rs 'split("\n")|map(select(test("^[0-9]+$"))|tonumber)|min')"
gpus="$(probe nvidia-smi --query-gpu=uuid,name,compute_cap,memory.total,driver_version,pci.bus_id --format=csv,noheader,nounits | jq -Rs 'split("\n")|map(select(length>0)|split(", ")|{uuid:.[0],name:.[1],compute_cap:.[2],memory_mib:.[3],driver_version:.[4],pci:.[5]})')"
rdma="$(for dir in /sys/class/infiniband/*/ports/*; do
    [[ -d "$dir" ]] || continue
    dev="${dir%/ports/*}"
    jq -nc --arg device "${dev##*/}" --arg port "${dir##*/}" --arg state "$(probe cat "$dir/state")" --arg layer "$(probe cat "$dir/link_layer")" --arg rate "$(probe cat "$dir/rate")" --arg pci "$(probe readlink -f "${dev}/device")" --arg numa "$(probe cat "${dev}/device/numa_node")" --arg ndev "$(for f in "$dir"/gid_attrs/ndevs/*; do if [[ -r "$f" ]]; then cat "$f" 2>/dev/null || true; fi; done | sort -u)" '{pci:$pci,numa_node:$numa,netdevs:($ndev|split("\n")|map(select(length>0))),device:$device,port:($port|tonumber),state:$state,link_layer:$layer,rate:$rate}'
done | jq -s .)"
nics="$(for dir in /sys/class/net/*; do
    [[ -d "$dir" ]] || continue
    jq -nc --arg name "${dir##*/}" --arg speed "$(probe cat "$dir/speed")" --arg state "$(probe cat "$dir/operstate")" --arg pci "$(probe readlink -f "$dir/device")" '{name:$name,speed_mbps:$speed,state:$state,pci:$pci}'
done | jq -s .)"
storage='{}'
dns='{}'
if [[ -n "$config" ]]; then
    for key in dataset_path checkpoint_path log_path local_scratch; do
        path="$(jq -r --arg key "$key" '.config[$key] // empty' "$config")"
        [[ -n "$path" ]] || continue
        readable=false; writable=false; exists=false
        [[ -d "$path" ]] && exists=true
        [[ -r "$path" && -x "$path" ]] && readable=true
        [[ -w "$path" && -x "$path" ]] && writable=true
        storage="$(jq -nc --argjson prev "$storage" --arg key "$key" --arg path "$path" --argjson r "$readable" --argjson w "$writable" --argjson e "$exists" --arg mount "$(probe findmnt -n -T "$path" -o TARGET,FSTYPE)" --arg space "$(probe df -P -k -- "$path" | tail -1)" --arg inode "$(probe df -Pi -- "$path" | tail -1)" '$prev+{($key):{path:$path,exists:$e,readable:$r,writable:$w,mount:$mount,space_kib:$space,inodes:$inode}}')"
    done
    while IFS= read -r host; do
        dns="$(jq -nc --argjson prev "$dns" --arg host "$host" --arg ip "$(probe getent ahosts "$host" | head -c 2048)" '$prev+{($host):$ip}')"
    done < <(jq -r '.config.node_list[]?' "$config")
fi
route_target=''
master_route=''
if [[ -n "$config" ]]; then
    master="$(jq -r '.config.master_addr // empty' "$config")"
    if [[ -n "$master" && "$master" != "operator" ]]; then
        route_target="$(probe getent ahosts "$master" | awk 'NR==1{print $1}')"
        if [[ -n "$route_target" ]]; then master_route="$(probe ip -j route get "$route_target")"; fi
    fi
fi
driver_info="$(probe cat /proc/driver/nvidia/version)"
verbs_lib="$(probe ldconfig -p | awk '/libibverbs\.so\.1 / && !lib {lib=$NF} END{print lib}')"
dmabuf_symbol=''
if [[ -n "$verbs_lib" ]]; then
    dmabuf_symbol="$(probe nm -D -- "$verbs_lib" | awk '/ ibv_reg_dmabuf_mr(@|$)/{print $NF}')"
fi
stats_visible=false
if [[ -d /sys/kernel/dmabuf/buffers ]]; then stats_visible=true; fi
verb_links="$(for d in /sys/class/infiniband_verbs/uverbs*; do
    [[ -d "$d" ]] || continue
    allowed=false
    if [[ -c "/dev/infiniband/${d##*/}" && -r "/dev/infiniband/${d##*/}" && -w "/dev/infiniband/${d##*/}" ]]; then allowed=true; fi
    jq -nc --arg name "${d##*/}" --arg device "$(probe cat "$d/ibdev")" --argjson accessible "$allowed" '{name:$name,device:$device,accessible:$accessible}'
done | jq -s .)"
markers=()
if [[ -n "$project" && -d "$project" ]]; then
    for file in Dockerfile pyproject.toml uv.lock requirements.txt setup.py pretrain_gpt.py .git; do
        [[ ! -e "$project/$file" ]] || markers+=("$file")
    done
fi
jq -n --argjson gpus "$gpus" --argjson rdma "$rdma" --argjson nics "$nics" --argjson storage "$storage" --argjson dns "$dns" \
 --argjson runtime "$runtime" --argjson rails "$rails" --argjson cgmem "$cg_limits" --argjson verbs_map "$verb_links" \
 --arg master_ip "$route_target" --arg master_route "$master_route" --arg driver_info "$driver_info" --arg dmabuf_symbol "$dmabuf_symbol" --argjson dma_stats "$stats_visible" \
 --arg time "$(date -u +%FT%TZ)" --arg host "$(hostname)" --arg os "$(probe cat /etc/os-release)" --arg arch "$(uname -m)" --arg kernel "$(uname -r)" \
 --arg cores "$(nproc)" --arg cpuset "$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)" --arg numa "$(probe lscpu -p=CPU,NODE,SOCKET)" \
 --arg ram "$(awk '/MemTotal/{print $2}' /proc/meminfo)" --arg shm "$(probe df -kP /dev/shm)" --arg memlock "$(ulimit -l)" --arg files "$(ulimit -n)" \
 --arg toolkit "$(probe nvcc --version | sed -nE 's/.*release ([0-9.]+),.*/\1/p')" --arg drivercuda "$(probe nvidia-smi | sed -nE 's/.*CUDA Version: ([0-9.]+).*/\1/p' | head -1)" \
 --arg health "$(probe nvidia-smi -q -d ECC,ROW_REMAPPER,PAGE_RETIREMENT)" --arg mig "$(probe nvidia-smi -L)" --arg migmode "$(probe nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader)" \
 --arg topo "$(probe nvidia-smi topo -m)" --arg nvlink "$(probe nvidia-smi nvlink -s)" --arg pcie "$(probe lspci -D)" --arg pci_link "$(probe nvidia-smi --query-gpu=pci.bus_id,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader)" \
 --arg ip "$(probe ip -j address)" --arg route "$(probe ip -j route)" --arg verbs "$(probe ibv_devinfo -l)" --arg rdmanodes "$(probe ls /dev/infiniband)" \
 --arg modules "$(awk '/^(mlx[0-9]|ib_|nvidia_peermem|gdrdrv|rdma_)/{print $1}' /proc/modules)" --arg libs "$(probe ldconfig -p | awk '/lib(ibverbs|mlx5|gdrapi|nccl)\.so/{print}')" \
 --arg ofed "$(probe ofed_info -s)" --arg sync "$(probe timedatectl show -p NTPSynchronized --value)" --arg chrony "$(probe chronyc tracking)" \
 --arg docker "$(probe docker --version)" --arg nct "$(probe nvidia-container-cli --version)" --arg enroot "$(probe enroot version)" --arg apptainer "$(probe apptainer version)" \
 --arg slurm "$(probe srun --version)" --arg pyxis "$(probe srun --help | awk '/--container-image/{print; exit}')" --arg k8s "$(probe kubectl version --client)" \
 --arg job "${SLURM_JOB_ID:-}" --arg allocation "${SLURM_JOB_NODELIST:-}" --arg visible "${CUDA_VISIBLE_DEVICES-unset}" --arg allocated_gpus "${SLURM_JOB_GPUS:-}" --arg ntasks "${SLURM_NNODES:-}" --arg nid "${SLURM_NODEID:-}" --arg proc "${SLURM_PROCID:-}" --arg cpus "${SLURM_CPUS_PER_TASK:-}" \
 --arg markers "${markers[*]}" '
 {runtime_fingerprint:$runtime,rail_map:$rails,cgroup_memory_limit_bytes:$cgmem,verbs_devices:$verbs_map,master_ip:$master_ip,master_route:$master_route,
 dmabuf:{kernel_stats_visible:$dma_stats,driver_info:$driver_info,verbs_symbol:$dmabuf_symbol},schema_version:1,timestamp:$time,hostname:$host,os_version:$os,kernel:$kernel,cpu_architecture:$arch,cpu_cores_per_node:($cores|tonumber),cpuset:$cpuset,numa:$numa,memory_kib:$ram,shm:$shm,memlock:$memlock,nofile:$files,
 gpus:$gpus,gpus_per_node:(if ($gpus|length)>0 then $gpus|length else null end),gpu_type:($gpus|map(.name)|unique|if length==1 then .[0] else null end),gpu_architecture:($gpus|map(.compute_cap)|unique|if length==1 then .[0] else null end),driver_version:$gpus[0].driver_version,driver_cuda_ceiling:$drivercuda,host_cuda_toolkit_version:(if $toolkit=="" then null else $toolkit end),gpu_health:$health,mig:$mig,mig_mode:$migmode,gpu_topology:$topo,nvlink:$nvlink,pcie:$pcie,pci_link:$pci_link,
 rdma:$rdma,nics:$nics,ip_addresses:$ip,routes:$route,verbs:$verbs,rdma_device_nodes:$rdmanodes,modules:($modules|split("\n")),rdma_libraries:$libs,ofed:$ofed,dns:$dns,storage:$storage,ntp_synchronized:$sync,chrony:$chrony,runtimes:{docker:$docker,toolkit:$nct,enroot:$enroot,apptainer:$apptainer},slurm:$slurm,pyxis:$pyxis,kubectl:$k8s,allocation:{job_id:$job,node_list:$allocation,visible_devices:$visible,gpu_ids:$allocated_gpus,num_nodes:$ntasks,node_id:$nid,procid:$proc,cpus_per_task:$cpus},project_files:($markers|split(" ")|map(select(length>0)))}'

