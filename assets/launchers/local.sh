#!/usr/bin/env bash
set -euo pipefail
# From the Skill tree; generated wrappers bind the resolved configuration.
skill_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec python3 "$skill_root/scripts/launch.py" --scheduler local "$@"
