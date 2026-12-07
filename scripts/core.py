"""Shared control-plane contracts. No training dependencies."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"(?i)(?:access[_-]?token|password|passwd|secret|api[_-]?key|private[_-]?key|authorization|credential|auth[_-]?token|(?:^|[-_])token$)")
SECRET_VALUE = re.compile(r"(?i)(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://[^/\s@]+@|(?:sk-|hf_|ghp_)[A-Za-z0-9_-]{12,}|Bearer\s+\S+|[?&](?:token|signature|api_key)=)")
PLACEHOLDER = re.compile(r"\$\{[^}]+\}|\{\{.*?\}\}|<[^<>]+>|\b(?:TODO|TBD|REPLACE_ME|CHANGEME)\b")

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)

def scan_config(obj):
    """Refuse inline credentials before writing any snapshots or printing argv."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if SECRET.search(key):
                raise ValueError("credential-like configuration key; use runtime secret injection")
            scan_config(value)
    elif isinstance(obj, list):
        for value in obj:
            scan_config(value)
    elif isinstance(obj, str):
        if SECRET_VALUE.search(obj) or re.search(r"(?i)(?:--|\b)(?:[\w-]*token|password|api[_-]key|secret)(?:[:=]|\s|$)", obj):
            raise ValueError("credential-like configuration value; use runtime secret injection")
        if "\x00" in obj:
            raise ValueError("NUL in configuration")

def check(check_id, status, reason, *, required=True, node=None, expected=None, observed=None,
          evidence=None, remediation=None, severity=None, check_name=None):
    return dict(check_id=check_id, check_name=check_name or check_id, status=status,
                severity=severity or ("error" if status=="FAIL" else "warning" if status=="WARN" else "info"),
                required=required, node=node or socket.gethostname(), expected=expected,
                observed=observed, reason=reason, evidence=evidence or [],
                remediation=remediation or "", timestamp=now())

def exit_checks(checks):
    if any(c["required"] and c["status"]=="FAIL" for c in checks):
        return 1
    if any(c["required"] and c["status"]!="PASS" for c in checks):
        return 3
    return 0

def table(checks, file=None):
    file = file or sys.stderr
    for c in checks:
        print(f"{c['status']:8} {c['node']:18} {c['check_id']:26} {c['reason']}", file=file)

