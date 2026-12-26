"""Explicit, bounded acquisition of the pinned Option A evaluator asset."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "assets_manifests/ms_human_700.lock.json"
STORE = Path("D:/Logs/HRI-Eval/c3_v2/assets/ms_human_700")
PYTHON = Path("D:/HRI benchmark/runtime_b/venv/Scripts/python.exe")
GIB = 1024**3
MIN_FREE = 25 * GIB
DOWNLOAD_LIMIT = 2 * GIB
STORAGE_LIMIT = 4 * GIB + 100 * 1024**2
TRANSFER_SECONDS = 600
TRANSFER_RATE = 32 * 1024**2
TREE_LIMIT = 8 * 1024**2
XML_LIMIT = 4 * 1024**2
CHUNK = 128 * 1024
XML_DIRS = {"Asset", "Body_Manipulation", "Contact", "Equality", "Muscle", "Tendon"}
ASSET_DIRS = {"Geometry", "Texture", "Textures"}
SCENE_TEXTURE = ("Asset/Asset_Others.xml", "texture", "Asset/marble.png")
NO_ENV_INCLUDE = {"Body_Manipulation/Body_Waterbottle.xml", "Contact/Contact_Upperbody.xml",
                  "Asset/Asset_Others.xml"}


def read_lock():
    return json.loads(LOCK.read_bytes())


def canonical_json(document):
    return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def dependency_name(name):
    parts = name.split("/")
    if (not name or any(not re.fullmatch(r"[A-Za-z0-9_ .+()-]+", part) or part in (".", "..")
                        or part.endswith((".", " ")) for part in parts)
            or any(part.split(".")[0].rstrip().upper() in
                   {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10))}
                   for part in parts)):
        raise ValueError(f"Unsafe upstream dependency path {name!r}")
    return name


def xml_dependencies(source, filename, entrypoint):
    if re.search(rb"<!\s*(DOCTYPE|ENTITY)", source, re.I):
        raise ValueError(f"Forbidden XML declaration in {filename}")
    root = ET.fromstring(source)
    for node in root.iter():
        if (node.tag in {"plugin", "extension"} or
                {"assetdir", "meshdir", "texturedir", "strippath"} & node.attrib.keys()):
            raise ValueError(f"Unexpected MJCF resolver or plugin in {filename}")
        if "file" not in node.attrib:
            continue
        name = dependency_name(node.attrib["file"])
        path = PurePosixPath(name)
        if node.tag == "include":
            if path.suffix != ".xml" or (path.parts[0] not in XML_DIRS and name != entrypoint):
                raise ValueError(f"Unexpected MJCF include {name}")
        else:
            approved_asset = (node.tag in {"mesh", "texture", "skin", "hfield"}
                              and path.parts[0] in ASSET_DIRS
                              and path.suffix.lower() in {".stl", ".obj", ".png", ".jpg"})
            if not approved_asset and (filename, node.tag, name) != SCENE_TEXTURE:
                raise ValueError(f"Unexpected external MJCF asset {name}")
        yield name


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Acquisition:
    def __init__(self, working):
        self.working = working
        self.opener = urllib.request.build_opener(NoRedirect())
        self.start = time.monotonic()
        self.received = 0
        self.next_chunk_at = self.start

    def check_space(self):
        if shutil.disk_usage(self.working).free < MIN_FREE + CHUNK:
            raise ValueError("MS-Human staging reached the 25 GiB free-space floor")

    def fetch(self, url, sink, limit, expected=None):
        request = urllib.request.Request(url, headers={"User-Agent": "HRI-Eval-M3a",
                                                       "Accept-Encoding": "identity"})
        if time.monotonic() - self.start >= TRANSFER_SECONDS:
            raise ValueError("MS-Human staging transfer deadline expired")
        count = 0
        with self.opener.open(request, timeout=15) as response:
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError(f"Unexpected content encoding for {url}")
            while chunk := response.read1(CHUNK):
                self.received += len(chunk)
                count += len(chunk)
                if count > limit or self.received > DOWNLOAD_LIMIT:
                    raise ValueError(f"MS-Human staging transfer cap exceeded for {url}")
                elapsed = time.monotonic() - self.start
                if elapsed >= TRANSFER_SECONDS:
                    raise ValueError(f"MS-Human staging transfer deadline exceeded for {url}")
                self.check_space()
                sink(chunk)
                self.next_chunk_at = max(self.next_chunk_at, time.monotonic()) + len(chunk) / TRANSFER_RATE
                ahead = self.next_chunk_at - time.monotonic()
                if ahead > 0:
                    time.sleep(ahead)
        if expected is not None and count != expected:
            raise ValueError(f"Pinned Git tree size mismatch for {url}")

    def retrieve(self, lock):
        from io import BytesIO
        from urllib.parse import quote

        repository, commit, entry = (lock[k] for k in ("repository", "commit", "entrypoint"))
        metadata = BytesIO()
        self.fetch(f"https://api.github.com/repos/{repository}/git/trees/{commit}?recursive=1",
                   metadata.write, TREE_LIMIT)
        tree = json.loads(metadata.getvalue())
        if tree.get("truncated") is not False:
            raise ValueError("Pinned Git tree is incomplete")
        entries = {item["path"]: item for item in tree["tree"]}
        if len(entries) != len(tree["tree"]):
            raise ValueError("Duplicate paths in pinned Git tree")
        upstream = self.working / "upstream"
        all_paths = set()
        queued = [entry, "LICENSE"]
        asset_paths = set()
        download_size = self.received
        casefold_paths = {}

        def register(name):
            nonlocal download_size
            dependency_name(name)
            item = entries.get(name, {})
            size = item.get("size")
            if (item.get("type") != "blob" or item.get("mode") not in ("100644", "100755")
                    or type(size) is not int or size <= 0
                    or not re.fullmatch(r"[0-9a-f]{40}", item.get("sha", ""))):
                raise ValueError(f"Missing, aliased, or non-regular pinned Git dependency {name}")
            path = PurePosixPath(name)
            for prefix in (*reversed(path.parents), path):
                spelling = prefix.as_posix()
                if casefold_paths.setdefault(spelling.casefold(), spelling) != spelling:
                    raise ValueError(f"Case-aliased pinned Git dependency {name}")
            all_paths.add(name)
            download_size += size
            if download_size > DOWNLOAD_LIMIT:
                raise ValueError("Pinned dependencies exceed the 2 GiB download cap")
            return item

        def download(name, item):
            path = upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            git_hash = hashlib.sha1(f"blob {item['size']}\0".encode(), usedforsecurity=False)
            with path.open("xb") as out:
                def consume(chunk):
                    git_hash.update(chunk)
                    out.write(chunk)
                self.fetch(f"https://raw.githubusercontent.com/{repository}/{commit}/{quote(name)}",
                           consume, item["size"], item["size"])
            with path.open("rb") as source:
                if source.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                    raise ValueError(f"Unresolved Git LFS pointer {name}")
            if git_hash.hexdigest() != item["sha"]:
                raise ValueError(f"Pinned Git blob mismatch for {name}")
            return path

        for name, pin in lock["git_blobs"].items():
            if entries.get(name, {}).get("sha") != pin:
                raise ValueError(f"Pinned Git tree contradicts lock for {name}")
        while queued:
            name = queued.pop(0)
            if name in all_paths:
                continue
            item = register(name)
            if item["size"] > XML_LIMIT:
                raise ValueError(f"MJCF or license dependency exceeds text size bound {name}")
            path = download(name, item)
            if name.endswith(".xml"):
                for dependency in xml_dependencies(path.read_bytes(), name, entry):
                    if dependency.endswith(".xml"):
                        queued.append(dependency)
                    else:
                        asset_paths.add(dependency)
        assets = [(name, register(name)) for name in sorted(asset_paths - all_paths)]
        if not lock["git_blobs"].keys() <= all_paths:
            raise ValueError("Pinned XML is missing from the manipulation closure")
        if shutil.disk_usage(self.working).free < MIN_FREE + 2 * download_size + CHUNK:
            raise ValueError("Insufficient D-drive reserve for the enumerated asset closure")
        for name, item in assets:
            download(name, item)
        shutil.copyfile(upstream / "LICENSE", self.working / "LICENSE")
        return self.received


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inventory(mj, model):
    counts = {name: int(getattr(model, name)) for name in
              ("nq", "nv", "nu", "na", "njnt", "ntendon", "neq", "nbody", "nsite", "nwrap", "ncam")}
    kinds = {"joints": ("njnt", model.joint), "tendons": ("ntendon", model.tendon),
             "equalities": ("neq", model.equality), "sites": ("nsite", model.site),
             "actuators": ("nu", model.actuator), "bodies": ("nbody", model.body)}
    counts.update({label: [accessor(i).name for i in range(counts[count])]
                   for label, (count, accessor) in kinds.items()})
    counts["muscles"] = [model.actuator(i).name for i in range(model.nu)
                         if model.actuator_gaintype[i] == mj.mjtGain.mjGAIN_MUSCLE
                         and model.actuator_biastype[i] == mj.mjtBias.mjBIAS_MUSCLE
                         and model.actuator_dyntype[i] == mj.mjtDyn.mjDYN_MUSCLE
                         and model.actuator_trntype[i] == mj.mjtTrn.mjTRN_TENDON]
    return counts


def derive(working, lock, mj):
    upstream, derived = working / "upstream", working / "derived"
    entry = lock["entrypoint"]
    try:
        original = mj.MjModel.from_xml_path(str(upstream / entry))
    except ValueError as error:
        raise ValueError(f"Untouched upstream MJCF did not compile: {error}") from error
    upstream_inventory = inventory(mj, original)
    root = ET.parse(upstream / entry).getroot()
    world = root.find("worldbody")
    for node in list(world):
        if node.tag in {"geom", "camera", "include"} or node.get("name") == "table":
            world.remove(node)
    for node in list(root):
        if node.tag in {"keyframe", "visual"} or node.get("file") in NO_ENV_INCLUDE:
            root.remove(node)
    for body in world.iter("body"):
        for light in body.findall("light"):
            body.remove(light)
    root.find("size").attrib.pop("nkey")
    option = ET.SubElement(root, "option", timestep="0.001")
    ET.SubElement(option, "flag", contact="disable")
    ET.indent(root)
    derived.mkdir()
    ET.ElementTree(root).write(derived / entry, encoding="utf-8")
    pending = [entry]
    seen = {entry}
    while pending:
        name = pending.pop()
        for dependency in xml_dependencies((derived / name).read_bytes(), name, entry):
            if dependency in seen:
                continue
            if shutil.disk_usage(working).free < MIN_FREE + (upstream / dependency).stat().st_size:
                raise ValueError("Insufficient D-drive reserve for derived asset")
            seen.add(dependency)
            target = derived / dependency
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(upstream / dependency, target)
            if dependency.endswith(".xml"):
                pending.append(dependency)
    try:
        projection = mj.MjModel.from_xml_path(str(derived / entry))
    except ValueError as error:
        raise ValueError(f"Derived evaluator MJCF did not compile: {error}") from error
    derived_inventory = inventory(mj, projection)
    scene_sites = {"Object", "waterbottle_up", "waterbottle_down", "target_indicator"}
    scene_bodies = {"waterbottle", "target", "table"}
    if (len(derived_inventory["muscles"]) != lock["muscles"] or
            any(derived_inventory[name] != upstream_inventory[name]
                for name in ("actuators", "muscles", "tendons", "equalities", "nwrap"))
            or derived_inventory["sites"] != [name for name in upstream_inventory["sites"] if name not in scene_sites]
            or derived_inventory["bodies"] != [name for name in upstream_inventory["bodies"] if name not in scene_bodies]
            or derived_inventory["joints"] != upstream_inventory["joints"][:-6]
            or derived_inventory["ncam"] != 0 or projection.nkey != 0
            or projection.nq != original.nq - 6 or projection.nv != original.nv - 6):
        raise ValueError("Derived MJCF changed anatomical definitions or retained environment")
    return {"upstream": upstream_inventory, "derived": derived_inventory}


def stage(*, storage_approved):
    import mujoco as mj

    lock = read_lock()
    if not storage_approved:
        raise ValueError("Separate download and storage approval is required")
    if (Path(sys.executable).resolve() != PYTHON.resolve() or sys.version_info[:2] != (3, 13)
            or mj.__version__ != lock["mujoco"]):
        raise ValueError("Run staging using the pinned Python 3.13 / MuJoCo 3.17.0 runtime")
    store = STORE.resolve()
    if store != STORE.absolute() or store.drive.upper() != "D:":
        raise ValueError("MS-Human asset staging must resolve to the designated D-drive directory")
    if shutil.disk_usage(store.anchor).free < MIN_FREE:
        raise ValueError("MS-Human staging requires at least 25 GiB free on D:")
    store.mkdir(parents=True, exist_ok=True)
    final = store / lock["commit"]
    if final.exists() or final.is_symlink():
        raise ValueError(f"Staging refuses to overwrite {final}")
    with tempfile.TemporaryDirectory(prefix="partial-", dir=store) as folder:
        working = Path(folder) / lock["commit"]
        working.mkdir()
        received = Acquisition(working).retrieve(lock)
        counts = derive(working, lock, mj)
        files = {path.relative_to(working).as_posix(): {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
                 for path in sorted(working.rglob("*")) if path.is_file()}
        manifest = dict(schema="hri.c3.ms_human_700.v1", commit=lock["commit"],
                        entrypoint=lock["entrypoint"], repository=lock["repository"],
                        license=lock["license"], python=lock["python"], mujoco=lock["mujoco"],
                        files=files, inventory=counts)
        raw = canonical_json(manifest)
        if len(raw) + sum(info["bytes"] for info in files.values()) > STORAGE_LIMIT:
            raise ValueError("MS-Human staged tree exceeds the combined D-drive storage cap")
        digest = hashlib.sha256(raw).hexdigest()
        if lock["manifest_sha256"] is not None and lock["manifest_sha256"] != digest:
            raise ValueError("Staged manifest differs from the evaluator lock")
        (working / "manifest.json").write_bytes(raw)
        working.rename(final)
    print(json.dumps(dict(asset_dir=str(final), received_bytes=received,
                          manifest_sha256=digest, inventory={
                              version: {**{k: info[k] for k in ("nq", "nv", "nu", "na", "njnt", "ntendon", "neq")},
                                        "muscles": len(info["muscles"])} for version, info in counts.items()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-approved", action="store_true")
    args = parser.parse_args()
    try:
        stage(storage_approved=args.storage_approved)
    except (OSError, ValueError, ET.ParseError) as error:
        parser.exit(1, f"MS-Human staging failed: {error}\n")
