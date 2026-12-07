#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/lib/common.sh"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: check_topology.sh --config RESOLVED [--report-dir DIR]'; exit 0
fi
[[ ${1:-} == --config && $# -ge 2 ]] || { echo '--config RESOLVED required' >&2; exit 2; }
config="$2"; shift 2
node="$(mktemp)"
trap 'rm -f -- "$node"' EXIT
bash "$skill_scripts/discover_env.sh" --config "$config" >"$node"
python3 "$skill_scripts/check_cluster.py" --scope topology --config "$config" --reports "$node" "$@"

