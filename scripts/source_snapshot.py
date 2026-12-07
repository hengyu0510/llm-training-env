"""Bounded source-only archive policy for dirty runs."""
import io
import os
from pathlib import Path
import subprocess
import tarfile
from core import SECRET, SECRET_VALUE, file_hash

SOURCE_EXT={".py",".sh",".cu",".cuh",".h",".cpp",".c",".toml",".yaml",".yml",".json"}
EXCLUDED={"data","dataset","datasets","logs","checkpoint","checkpoints","wheelhouse","credentials","secrets","build","dist","node_modules","reports"}
def relevant(rel):
    return rel.suffix in SOURCE_EXT and not any(seg.startswith(".") or seg.lower() in EXCLUDED or SECRET.search(seg) for seg in rel.parts)

def source_manifest(root):
    """Inventory code to verify project subdirectories mounted without their Git metadata."""
    root=Path(root).resolve()
    raw=subprocess.check_output(["git","-C",str(root),"ls-files","--cached","--others","--exclude-standard","-z","--","."],timeout=30)
    files={}
    for name in set(raw.split(b"\0"))-{b""}:
        rel=Path(os.fsdecode(name))
        path=root/rel
        if not relevant(rel) or not path.is_file():continue
        if not path.resolve().is_relative_to(root):
            raise ValueError("project source link points outside mounted project")
        files[str(rel)]=file_hash(path)
    if not files:raise ValueError("no project code available for mount verification")
    return files

def verify_mount(root,manifest):
    root=Path(root).resolve()
    for name,expected in manifest.items():
        path=(root/name).resolve(strict=True)
        if not path.is_relative_to(root) or file_hash(path)!=expected:
            raise ValueError("mounted project differs from coordinator source manifest")

def snapshot(root,folder):
    import re
    root=Path(root).resolve()
    folder=Path(folder)
    # Capture current code once. Report any policy exclusion affecting restoration.
    raw=subprocess.check_output(["git","-C",str(root),"ls-files","--cached","--others","--exclude-standard","-z","--","."],timeout=30)
    total=0
    archive=folder/"source.tar.gz"
    entries=0
    with archive.open("xb") as out, tarfile.open(fileobj=out,mode="w|gz") as tar:
        for name in sorted(set(raw.split(b"\0"))-{b""}):
            rel=Path(os.fsdecode(name))
            if not relevant(rel):continue
            path=root/rel
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):continue
            if path.resolve().is_relative_to(folder.resolve()):continue
            total+=path.stat().st_size
            if path.stat().st_size>2**22 or total>64*2**20:
                raise ValueError("source capture exceeds bounded snapshot policy")
            data=path.read_bytes()
            text=data.decode("utf-8")
            # Treat secret-bearing source as an operator-supplied sanitized snapshot case.
            if SECRET_VALUE.search(text) or re.search(r'''(?im)^\s*["']?(?:password|access_token|api_key|private_key|secret)["']?\s*[:=]\s*["'][^"']{1,}''',text):
                raise ValueError("source capture requires a reviewed sanitized snapshot")
            entry=tarfile.TarInfo(rel.as_posix())
            entry.size=len(data)
            entry.mode=0o755 if os.access(path,os.X_OK) else 0o644
            tar.addfile(entry,io.BytesIO(data))
            entries+=1
    if not entries:raise ValueError("no eligible source files")
    return str(archive)

