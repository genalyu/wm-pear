"""Stage official X5 scene and simulator animation dependencies before starting either policy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from urllib.parse import quote, urlencode
from urllib.request import urlopen

HUB = "https://modelscope.cn"
DATASET = "RoboDojo-Benchmark/RoboDojo"


def dependencies(root, tasks, ids):
    if len(tasks) != 54 or min(tasks.values()) < 4:
        raise ValueError("Expected all 54 X5 tasks")
    # These are external actors in the simulator. They are never supplied to the policy.
    folders = {"Traj/RoboDojo/" + task for task in (
        "imitate_sorting_sequence", "make_kong", "play_tic_tac_toe"
    ) if task in tasks}
    if folders:
        # The scripted second robot loads its own model and configuration
        # even when the policy only controls the two X5 arms.
        folders.add("Robots/franka")
    for task in sorted(tasks):
        if not re.fullmatch(r"\w+", task):
            raise ValueError("Invalid task name")
        for i in ids:
            path = root / "Eval_Layout/RoboDojo/arx_x5/0" / f"{task}_{i}.json"
            text = path.read_text()
            room = json.loads(text)["Room"]["default"]
            if not re.fullmatch(r"Simple_Room(?:_[a-z_]+)?", room):
                raise ValueError(f"Invalid room in {path}")
            folders.add(f"Room/{room}")
            folders.update("Material/" + k for k in re.findall(r'"(material_\d{4})"', text))
    return sorted(folders)


def retry(fn, url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as response:
                return fn(response)
        except (OSError, ValueError, EOFError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def listing(folder):
    files = {}
    count = 0
    for page in range(1, 101):
        query = urlencode(dict(Revision="master", Root="Assets/" + folder, Recursive="True",
                               PageNumber=page, PageSize=100))
        result = retry(json.load, f"{HUB}/api/v1/datasets/{DATASET}/repo/tree?{query}")
        batch = result["Data"]["Files"]
        count += len(batch)
        for entry in batch:
            if entry["Type"] != "blob":
                continue
            key = entry["Path"]
            sha = entry["Sha256"]
            if (not key.startswith(f"Assets/{folder}/") or ".." in PurePosixPath(key).parts
                    or key in files or not re.fullmatch("[0-9a-f]{64}", sha)):
                raise ValueError(f"Invalid asset metadata for {key}")
            files[key] = (entry["Size"], sha)
        if count == result["TotalCount"] and files:
            return files
        if not batch:
            break
    raise ValueError(f"Incomplete manifest for {folder}")


def stage(root, files):
    def fetch(keys):
        key = keys[0]
        size, digest = files[key]
        path = root / PurePosixPath(key).relative_to("Assets")
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid asset destination {path}")

        path.parent.mkdir(exist_ok=True, parents=True)

        def valid(p):
            if not p.is_file() or p.stat().st_size != size:
                return False
            with p.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == digest

        tmp = path.with_name(path.name + ".part")

        def download(response):
            with tmp.open("wb") as output:
                shutil.copyfileobj(response, output, length=1 << 20)
            if not valid(tmp):
                raise ValueError(f"Checksum mismatch for {key}")
            tmp.replace(path)
            return size

        amount = 0 if valid(path) else retry(download, f"{HUB}/datasets/{DATASET}/resolve/master/" + quote(key))
        for other in keys[1:]:
            target = root / PurePosixPath(other).relative_to("Assets")
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Invalid asset destination {target}")
            if not valid(target):
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, target)
                if not valid(target):
                    raise ValueError(f"Invalid copy of {other}")
        return amount

    groups = {}
    for key in sorted(files):
        groups.setdefault(files[key], []).append(key)
    with ThreadPoolExecutor(10) as pool:
        return sum(pool.map(fetch, groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "tasks", "manifest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--split", choices=("test", "validation"), required=True)
    parser.add_argument("--expected", help="Require the same source file hashes across paired evaluations")
    args = parser.parse_args()
    ids = (0, 1) if args.split == "test" else (2, 3)
    folders = dependencies(args.root, json.loads(args.tasks.read_text()), ids)
    with ThreadPoolExecutor(6) as pool:
        files = {k: v for chunk in pool.map(listing, folders) for k, v in chunk.items()}
    manifest = json.dumps(files, sort_keys=True).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    if args.expected and digest != args.expected:
        raise ValueError("Official scene manifest changed")
    print("layout assets", len(folders), len(files), digest, flush=True)
    downloaded = stage(args.root, files)
    args.manifest.write_bytes(manifest)
    print("downloaded bytes", downloaded, flush=True)


if __name__ == "__main__":
    main()
