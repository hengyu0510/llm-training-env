"""Small stdlib utilities shared by control and training image processes."""
import hashlib
import json
import os
import re
import socket
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return stream_hash(stream)


def stream_hash(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def report(check_id, status, observed, reason, remediation, evidence=None):
    return dict(check_id=check_id, check_name=check_id, status=status,
                required=True, severity="error" if status in ("FAIL", "NOT_RUN") else "info",
                node=socket.gethostname(), expected="all verification steps succeed",
                observed=observed, reason=reason, evidence=evidence or [], remediation=remediation,
                timestamp=datetime.now(timezone.utc).isoformat())


def emit(row, dest=None):
    if dest:
        write(dest, row)
    print(json.dumps(row, ensure_ascii=False))
    print("STATUS\tCHECK\tREASON", file=sys.stderr)
    print(row["status"], row["check_id"], row["reason"], sep="\t", file=sys.stderr)


def load_toml(path):
    try:
        import tomllib as tomli
    except ImportError:
        from pip._vendor import tomli
    return tomli.loads(Path(path).read_text(encoding="utf-8"))
