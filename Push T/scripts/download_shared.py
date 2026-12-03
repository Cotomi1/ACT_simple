"""Download verified Push-T data through GitHub when the LFS transfer stalls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

from environment import ROOT


REPOSITORY = ROOT.parent
GITHUB_MEDIA = "https://media.githubusercontent.com/media/Cotomi1/ACT_simple"
QUICK_START = ("Push T/data/training/all_sources_yueduduo/", "Push T/Panda-MuJoCo-PushT/examples/")


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPOSITORY), *args], encoding="utf-8")


def download(entry, revision):
    path = REPOSITORY / entry["name"]
    expected = entry["oid"]
    if path.is_file():
        current = path.read_bytes()
        if hashlib.sha256(current).hexdigest() == expected:
            return False
        if not current.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            raise ValueError(f"Existing file differs from Git LFS: {path}")

    url = f"{GITHUB_MEDIA}/{revision}/{quote(entry['name'], safe='/')}"
    with urlopen(url, timeout=90) as response:
        payload = response.read()
    if len(payload) != entry["size"] or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Downloaded file does not match Git LFS: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage) / path.name
        temp.write_bytes(payload)
        temp.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Get all shared Push-T data, including HDF5 and baseline data")
    args = parser.parse_args()
    revision = git("rev-parse", "HEAD").strip()
    items = json.loads(git("lfs", "ls-files", "--json", "--include=Push T/**"))["files"]
    files = [entry for entry in items if args.all or entry["name"].startswith(QUICK_START)]
    if not files:
        parser.error("No Push-T data pointers found. Update the Git checkout first.")
    downloaded = 0
    with ThreadPoolExecutor(max_workers=8) as workers:
        for i, changed in enumerate(workers.map(lambda entry: download(entry, revision), files), 1):
            downloaded += changed
            if i % 25 == 0 or i == len(files):
                print(f"Verified {i}/{len(files)} files, downloaded {downloaded}", flush=True)


if __name__ == "__main__":
    main()
