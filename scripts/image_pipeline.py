#!/usr/bin/env python3
"""Prepare a minimal context and export/inspect a platform-specific immutable OCI image."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from datetime import date
from urllib.parse import urlsplit

from build_wheel import wheel_metadata
from image_support import emit, load_toml, norm, read, report, sha256, stream_hash, write

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
IMAGE = re.compile(r"[a-z0-9][a-z0-9._:/-]*")
TOOL_FILES = ("install_image.py","build_wheel.py","check_dependencies.py","image_support.py")


def field_path(c, key):
    path = Path(c[key])
    return path if path.is_absolute() else Path(c["project_root"])/path


def validate_inputs(doc):
    c = doc["config"]
    from core import scan_config, PLACEHOLDER
    from jsonschema import Draft7Validator
    scan_config(c)
    if list(Draft7Validator(read(ROOT/"assets/schemas/cluster.schema.json")).iter_errors(c)):
        raise ValueError("resolved input violates target schema")
    build_fields = ("project_root", "base_image", "base_image_digest", "training_image",
                    "target_platform", "gpu_architecture", "container_cuda_version",
                    "driver_version", "compatibility_review", "uv_version", "uv_wheel_sha256",
                    "uv_lock_path", "heavy_deps_lock_path", "wheelhouse_path", "python_version")
    pending = {k for k in build_fields if not c.get(k)}
    if PLACEHOLDER.search(json.dumps(c)):
        raise ValueError("resolve configuration placeholders before building")
    if pending or doc.get("conflicts"):
        raise ValueError("resolve conflicts and required inputs: "+", ".join(sorted(pending)))
    for key in ("base_image","training_image"):
        if not IMAGE.fullmatch(c.get(key) or "") or c[key].endswith(":latest"):
            raise ValueError(f"invalid or floating {key}")
    if ":" not in c["base_image"].split("/")[-1] or ":" not in c["training_image"].split("/")[-1]:
        raise ValueError("use complete base and training image tags")
    if not DIGEST.fullmatch(c.get("base_image_digest") or ""):
        raise ValueError("verified base_image_digest required")
    if c.get("training_image_digest") and not DIGEST.fullmatch(c["training_image_digest"]):
        raise ValueError("invalid training image digest")
    if not re.fullmatch(r"linux/(?:amd64|arm64)", c.get("target_platform") or ""):
        raise ValueError("target_platform must match selected CUDA base")
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", c.get("python_version") or ""):
        raise ValueError("pin the interpreter major.minor or patch")
    if not re.fullmatch(r"\d+\.\d+\.\d+", c.get("uv_version") or ""):
        raise ValueError("pin uv to an exact release")
    if c.get("build_args"):
        raise ValueError("custom build_args need a reviewed Dockerfile and explicit allowlist")
    if not all(re.fullmatch(r"[a-z0-9][a-z0-9+.-]*=[A-Za-z0-9:~.+-]+", v) for v in c["system_deps"]):
        raise ValueError("system_deps require Debian package=version")
    review = read(field_path(c, "compatibility_review"))
    if review.get("supported") is not True or any(review.get(k) != c[k] for k in
            ("gpu_architecture", "driver_version", "container_cuda_version", "base_image_digest")):
        raise ValueError("compatibility review does not approve selected driver/GPU/CUDA/base digest")
    reviewed_at = date.fromisoformat(str(review.get("reviewed_at",""))[:10])
    if reviewed_at > date.today():
        raise ValueError("review date is in the future")
    sources = review.get("sources")
    if not isinstance(sources,list) or not sources or any(not isinstance(u,str) or urlsplit(u).scheme!="https" for u in sources):
        raise ValueError("compatibility review requires official version-specific HTTPS sources")
    if not {"torch"} <= {norm(p) for p in c["protected_deps"]}:
        raise ValueError("protect the base PyTorch distribution")
    if not re.fullmatch("[0-9a-f]{64}", c.get("uv_wheel_sha256") or ""):
        raise ValueError("pin the trusted uv wheel SHA256")


def check_manifest_text(path):
    # Files enter an immutable image. URLs with embedded credentials and private
    # index auth are disallowed; use a staged public/redacted lock and wheelhouse.
    text = path.read_text()
    for url in re.findall(r'https?://[^\s"\x27]+',text):
        parsed = urlsplit(url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("credentials/query/fragment prohibited in staged URLs")
    if re.search(r"(?im)^(?:\s*)(?:password|secret|token|api[-_]key)\s*=",text) or "PRIVATE KEY-----" in text:
        raise ValueError("credential-like content in staged input")


def copy_regular(src, dest):
    if src.is_symlink() or not src.is_file():
        raise ValueError("staged inputs must be regular files")
    shutil.copyfile(src, dest)


def stage(c, context):
    from jsonschema import validate
    manifest, artifacts, tool = [context/n for n in ("manifest","artifacts","tool")]
    for d in [manifest,artifacts,tool]:
        d.mkdir(parents=True)
    lock = field_path(c,"uv_lock_path")
    heavy = field_path(c,"heavy_deps_lock_path")
    wheelhouse = field_path(c,"wheelhouse_path")
    for src,dest in [(lock,"uv.lock"),(lock.parent/"pyproject.toml","pyproject.toml"),(heavy,"heavy-deps.lock")]:
        check_manifest_text(src)
        copy_regular(src,manifest/dest)
    heavy_lock = read(manifest/"heavy-deps.lock")
    validate(heavy_lock,read(ROOT/"assets/schemas/heavy_deps.schema.json"))
    packages = heavy_lock["packages"]
    if sorted(norm(p["package_name"]) for p in packages) != sorted(map(norm,c["heavy_deps"])):
        raise ValueError("heavy_deps.lock packages differ from cluster.yaml")
    uv_lock = load_toml(manifest/"uv.lock")
    if sorted(load_toml(manifest/"pyproject.toml")["project"]["dependencies"]) != sorted(c["python_deps"]):
        raise ValueError("pyproject dependencies differ from cluster.yaml")
    valid_hashes = {w.get("hash","") for p in uv_lock["package"] for w in p.get("wheels",[])}
    uv_wheel = None
    heavy_hashes = {}
    for p in packages:
        filename = p["wheel_filename"]
        if Path(filename).name != filename or not filename.endswith(".whl"):
            raise ValueError("invalid wheel filename")
        metadata = wheel_metadata(wheelhouse/filename)
        if norm(metadata["Name"])!=norm(p["package_name"]) or metadata["Version"]!=p["package_version"]:
            raise ValueError("heavy wheel metadata mismatch")
        target = str(c["gpu_architecture"]).lower().replace("sm_", "")
        arches = [a.lower().replace(".","").removesuffix("+ptx") for a in p["target_gpu_architectures"]]
        if target.replace(".","") not in arches:
            raise ValueError("heavy wheel recipe excludes target GPU architecture")
        heavy_hashes[filename] = p["wheel_sha256"]
    for w in sorted(wheelhouse.glob("*.whl")):
        if w.is_symlink():
            raise ValueError("wheelhouse entries must be regular files")
        digest = sha256(w)
        if w.name in heavy_hashes and heavy_hashes[w.name] != digest:
            raise ValueError("heavy wheel checksum mismatch")
        if digest == c["uv_wheel_sha256"]:
            meta = wheel_metadata(w)
            if norm(meta["Name"])!="uv" or meta["Version"]!=c["uv_version"]:
                raise ValueError("uv wheel metadata mismatch")
            uv_wheel = w.name
        elif w.name not in heavy_hashes and "sha256:"+digest not in valid_hashes:
            continue
        copy_regular(w,artifacts/w.name)
    if not uv_wheel:
        raise ValueError("verified uv wheel missing")
    settings = {key:c[key] for key in ("python_deps","system_deps","uv_version","uv_wheel_sha256","protected_deps","python_version")}
    write(manifest/"settings.json",dict(settings,uv_wheel=uv_wheel))
    for f in TOOL_FILES:
        copy_regular(ROOT/"scripts"/f,tool/f)
    for f in ["Dockerfile",".dockerignore"]:
        copy_regular(ROOT/"assets"/f, context/f)


def inspect_archive(path, digest, platform, expected_base=None):
    if not DIGEST.fullmatch(digest):
        raise ValueError("a manifest/index digest is required")
    with tarfile.open(path) as archive:
        def contents(name):
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError("invalid OCI archive member")
            return archive.extractfile(member)
        def blob(desc, parse=False):
            ident = desc["digest"]
            if not DIGEST.fullmatch(ident):
                raise ValueError("unsupported OCI descriptor digest")
            name = "blobs/sha256/"+ident.split(":")[1]
            if archive.getmember(name).size != desc["size"]:
                raise ValueError("OCI content size/hash mismatch")
            with contents(name) as f:
                if stream_hash(f) != ident.split(":")[1]:
                    raise ValueError("OCI content hash mismatch")
            if parse:
                with contents(name) as f:
                    return json.load(f)
        with contents("index.json") as f:
            roots = json.load(f)["manifests"]
        def walk(desc, seen):
            if desc["digest"] in seen:
                raise ValueError("recursive OCI index")
            body = blob(desc, True)
            if "manifests" in body:
                return [d for child in body["manifests"] for d in walk(child, seen|{desc["digest"]})]
            cfg = blob(body["config"], True)
            for layer in body["layers"]:
                blob(layer)
            return [(cfg.get("os","")+"/"+cfg.get("architecture",""),desc["digest"],body["config"]["digest"],
                     (cfg.get("config") or {}).get("Labels") or {})]
        matches = [d for d in roots if d["digest"] == digest]
        if len(matches)!=1:
            raise ValueError("expected output digest absent from OCI index")
        manifests = [m for m in walk(matches[0],set()) if m[0]==platform]
        if len(manifests)!=1:
            raise ValueError("target platform manifest missing or ambiguous")
        if expected_base and manifests[0][3].get("org.opencontainers.image.base.digest")!=expected_base:
            raise ValueError("training image base label differs from approved input digest")
        return {"training_image_digest":digest,"descriptor_type":matches[0]["mediaType"],
                "platform_manifest_digest":manifests[0][1],"image_config_digest":manifests[0][2],"platform":platform}


def verify_base(c, network, archive=None):
    digest=c["base_image_digest"]
    ref=c["base_image"]+"@"+digest
    platform=c["target_platform"]
    if archive:
        identity=inspect_archive(archive,digest,platform)
        return {"digest":digest,"platform":platform,"platform_manifest":identity["platform_manifest_digest"],"source":"OCI archive"}
    if not network:
        local=json.loads(subprocess.check_output(["docker","image","inspect",ref],timeout=30))[0]
        if (not any(r.endswith("@"+digest) for r in local.get("RepoDigests",[])) or
                local.get("Os","")+"/"+local.get("Architecture","")!=platform):
            raise ValueError("local base digest or platform differs; supply verified offline archive")
        return {"digest":digest,"platform":platform,"source":"local image store","config_id":local["Id"]}
    def inspect(ref, *args):
        return subprocess.check_output(["docker","buildx","imagetools","inspect",*args,ref],timeout=90)
    raw=inspect(ref,"--raw")
    actual={"sha256:"+hashlib.sha256(data).hexdigest() for data in (raw,raw.removesuffix(b"\n"))}
    if digest not in actual:
        raise ValueError("registry base descriptor digest mismatch")
    descriptor=json.loads(raw)
    platform_digest=digest
    if "manifests" in descriptor:
        candidates=[d for d in descriptor["manifests"] if "/".join(d.get("platform",{}).get(k,"") for k in ("os","architecture"))==platform]
        if len(candidates)!=1:
            raise ValueError("missing or ambiguous base platform")
        platform_digest=candidates[0]["digest"]
    if not DIGEST.fullmatch(platform_digest):
        raise ValueError("invalid base platform digest")
    cfg=json.loads(inspect(c["base_image"]+"@"+platform_digest,"--format","{{json .Image}}"))
    if cfg.get("os","")+"/"+cfg.get("architecture","")!=platform:
        raise ValueError("base manifest config does not match target platform")
    return {"digest":digest,"platform":platform,"platform_manifest":platform_digest,"source":"registry"}


def build_argv(c, folder):
    args = ["docker","buildx","build","--platform",c["target_platform"],"--network=none",
            "--build-arg","BASE_IMAGE_REF="+c["base_image"]+"@"+c["base_image_digest"],
            "--build-arg","BASE_IMAGE_TAG="+c["base_image"],"--build-arg","BASE_IMAGE_DIGEST="+c["base_image_digest"],
            "--tag",c["training_image"],"--output","type=oci,dest="+str(folder/"training.oci.tar"),
            "--metadata-file",str(folder/"metadata.json"),str(folder/"context")]
    if c.get("build_cache_dir"):
        cache = Path(c["build_cache_dir"]).resolve()
        if not cache.is_absolute() or cache == Path("/") or "," in str(cache):
            raise ValueError("invalid local BuildKit cache root")
        # Export under immutable run-specific directories; never replace another build's cache.
        previous = sorted(cache.glob("build-*/index.json"),key=lambda p:p.stat().st_mtime,reverse=True) if cache.is_dir() else []
        cache_args = ["--cache-to", "type=local,dest="+str(cache/folder.name)+",mode=max"]
        if previous:
            cache_args += ["--cache-from","type=local,src="+str(previous[0].parent)]
        args[3:3] = cache_args
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["build","check"])
    p.add_argument("--config",required=True,type=Path,help="resolved_config.json")
    p.add_argument("--report-dir",type=Path,default=Path("reports"))
    p.add_argument("--base-archive",type=Path,help="verified offline input base OCI archive")
    p.add_argument("--archive",type=Path,help="check a previously exported OCI archive")
    p.add_argument("--authorize-build",action="store_true")
    p.add_argument("--authorize-network",action="store_true")
    p.add_argument("--offline-builder",action="store_true",help="operator confirms BuildKit egress is externally isolated")
    p.add_argument("--authorize-push",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--timeout",type=int,default=7200)
    a = p.parse_args()
    dest = None if a.dry_run else a.report_dir/("image-"+a.action+".json")
    error_code = 2
    try:
        doc = read(a.config)
        c = doc["config"]
        if a.timeout <= 0:
            p.error("--timeout must be positive")
        if a.action=="check":
            if a.dry_run:
                print(json.dumps({"action":"verify OCI blobs, identity and platform", "archive":str(a.archive) if a.archive else None,
                                  "target_platform":c.get("target_platform"), "impact":"read-only archive verification"}))
                return 0
            error_code = 1
            if not a.archive:
                row = report("image","NOT_RUN",None,"no OCI archive supplied","pass --archive and pin training_image_digest")
                emit(row, dest)
                return 3
            observed = inspect_archive(a.archive,c.get("training_image_digest") or "",c["target_platform"],c.get("base_image_digest"))
        else:
            validate_inputs(doc)
            plan = {"argv":build_argv(c,a.report_dir/"build-RUN"),"scope":"one OCI build, no GPUs",
                    "output":str(a.report_dir),"impact":"CPU, disk, BuildKit cache; registry access only if authorized"}
            if a.authorize_push:
                plan["push_argv"] = ["skopeo","copy","--all","--preserve-digests","oci-archive:OUTPUT","docker://"+c["training_image"]]
            print(json.dumps(plan,ensure_ascii=False),file=sys.stderr,flush=True)
            if a.dry_run:
                print(json.dumps(plan))
                return 0
            from preflight import verify_source
            verify_source(doc)
            if not (a.authorize_build and c.get("allow_image_build") is True):
                raise PermissionError("build requires --authorize-build and allow_image_build")
            network = a.authorize_network and c.get("allow_network_access") is True
            if not network and not a.offline_builder:
                raise PermissionError("authorize registry resolution or confirm an egress-isolated offline builder")
            if a.authorize_push and not (network and c.get("allow_image_push") is True):
                raise PermissionError("push requires explicit network and push authorization")
            a.report_dir.mkdir(exist_ok=True,parents=True)
            folder = Path(tempfile.mkdtemp(prefix="build-",dir=a.report_dir)).resolve()
            error_code = 1
            base_evidence=verify_base(c,network,a.base_archive)
            write(folder/"base-identity.json",base_evidence)
            stage(c,folder/"context")
            argv = build_argv(c,folder)
            write(folder/"plan.json",dict(plan,argv=argv))
            subprocess.run(argv,timeout=a.timeout,check=True,stdout=sys.stderr)
            actual = read(folder/"metadata.json")["containerimage.digest"]
            observed = inspect_archive(folder/"training.oci.tar",actual,c["target_platform"],c["base_image_digest"])
            if c.get("training_image_digest") and c["training_image_digest"] != actual:
                raise ValueError("export digest differs from pinned final image")
            if a.authorize_push:
                subprocess.run(["skopeo","copy","--all","--preserve-digests","oci-archive:"+str(folder/"training.oci.tar"),
                                "docker://"+c["training_image"]],timeout=a.timeout,check=True,stdout=sys.stderr)
            observed.update(readiness="BUILT",base_image_digest=c["base_image_digest"],artifact_dir=str(folder),pushed=a.authorize_push)
            write(folder/"image.json",observed)
        row = report("image-"+a.action,"PASS",observed,"verified OCI content and target platform","")
        emit(row,dest)
        return 0
    except PermissionError as e:
        emit(report("image-"+a.action,"NOT_RUN",None,str(e),"review scoped build permissions"),dest)
        return 3
    except Exception as e:
        # Validation errors may include sensitive input instances. Keep output bounded.
        message = "invalid dependency lock schema" if type(e).__name__=="ValidationError" else str(e)
        from core import SECRET_VALUE
        if SECRET_VALUE.search(message):
            message = "credential-like input rejected"
        emit(report("image-"+a.action,"FAIL",None,message,"review immutable inputs, build tools and lock"),dest)
        return error_code

if __name__=="__main__":
    sys.exit(main())
