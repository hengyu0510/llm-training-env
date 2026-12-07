#!/usr/bin/env bash
set -euo pipefail
skill_scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Bounded, read-only probes. Unavailable optional tools produce empty evidence.
probe() { local output; output="$(timeout 6 "$@" 2>/dev/null)" && printf '%s' "$output" || true; }
need() { command -v "$1" >/dev/null || { printf 'Missing control utility: %s\n' "$1" >&2; return 2; }; }

