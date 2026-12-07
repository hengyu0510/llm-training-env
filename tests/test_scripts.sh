#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo "Usage: bash tests/test_scripts.sh   (offline CPU static and regression suite)"; exit 0
fi
[[ $# -eq 0 ]] || exit 2
cd -- "$(dirname -- "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
out="$(mktemp -d)"
trap 'rm -rf -- "$out"' EXIT
while IFS= read -r -d '' f; do bash -n "$f"; done < <(find scripts assets tests -name '*.sh' -print0)
if command -v shellcheck >/dev/null; then
    find scripts tests assets/launchers -name '*.sh' -exec shellcheck -x -P scripts -P scripts/lib '{}' +
else echo 'NOT_RUN shellcheck (not installed)' >&2; fi
if command -v hadolint >/dev/null; then hadolint assets/Dockerfile; else echo 'NOT_RUN hadolint (not installed)' >&2; fi
python3 - <<'PY'
import ast,json,re
from pathlib import Path
import jsonschema,yaml
root=Path.cwd()
for src in root.rglob("*.py"):
    if not any(s.startswith(".") for s in src.relative_to(root).parts): ast.parse(src.read_text(),filename=str(src))
for f in (root/"assets/schemas").glob("*.json"):jsonschema.Draft7Validator.check_schema(json.loads(f.read_text()))
for folder in ("examples","assets","tests/fixtures"):
    for f in (root/folder).rglob("*.yaml"):yaml.safe_load(f.read_text())
    for f in (root/folder).rglob("*.json"):json.loads(f.read_text())
spec=json.loads(Path("assets/schemas/cluster.schema.json").read_text())
for f in [Path("assets/cluster.yaml"),*Path("examples").glob("*/cluster.yaml"),*Path("assets/profiles").glob("*.yaml")]:
    jsonschema.validate(yaml.safe_load(f.read_text()),spec)
s=Path("SKILL.md").read_text()
_,y,body=s.split("---",2);m=yaml.safe_load(y)
assert m["name"]==root.name and 0<len(m["description"])<=1024
assert len(s.splitlines())<500
for f in re.findall(r'\[[^]]*\]\(([^)]+)\)',body):
    if "://" not in f:assert not Path(f).is_absolute() and Path(f).exists(),f
PY
for name in skillctl.py resolve_config.py render_config.py check_cluster.py preflight.py smoke_train.py fingerprint.py compare_env.py diagnose.py collect_run_meta.py check_dependencies.py launch.py; do
    python3 "scripts/$name" --help >/dev/null
done
for name in discover_env.sh build_image.sh check_host.sh check_image.sh check_topology.sh check_storage.sh check_nccl.sh; do
    bash "scripts/$name" --help >/dev/null
done
for cfg in examples/*/cluster.yaml; do
    target="$out/$(basename "$(dirname "$cfg")")"
    python3 scripts/skillctl.py generate --config "$cfg" --report-dir "$target" >/dev/null
    bash -n "$target/env.sh"
    python3 scripts/skillctl.py generate --config "$cfg" --report-dir "$target/unused" --dry-run >/dev/null
    test ! -e "$target/unused"
done
python3 scripts/skillctl.py inspect --dry-run >/dev/null
rc=0
python3 scripts/skillctl.py validate --config examples/native-single-node/cluster.yaml --report-dir "$out/l0" --level L0 >"$out/report.json" || rc=$?
test "$rc" -eq 3
python3 - "$out/report.json" <<'PY'
import json,sys,jsonschema
from pathlib import Path
report=json.load(open(sys.argv[1]))
assert report["readiness"]=="UNCONFIGURED",report["readiness"]
schema=json.loads(Path('assets/schemas/check_result.schema.json').read_text())
for row in report["checks"]:jsonschema.validate(row,schema)
assert all(row["status"] in ("PASS","NOT_RUN") for row in report["checks"])
PY
python3 -m unittest discover -s tests -p 'test_*.py' -v

