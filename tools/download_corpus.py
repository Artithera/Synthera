#!/usr/bin/env python3
"""Download public text corpora into Synthera's separate train/validation/test folders.

Python 3.9+ standard library only. No downloaded corpus is committed to Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 1024 * 1024
WIKI = {
    "wikitext2": {
        "version": "2",
        "archive": "wikitext-2-raw-v1.zip",
        "size": 4_721_645,
        "sha256": "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11",
    },
    "wikitext103": {
        "version": "103",
        "archive": "wikitext-103-raw-v1.zip",
        "size": 191_984_949,
        "sha256": "91c00ae287f0d699e18605c84afc9e45c192bc6b7797ff8837e5474655a33794",
    },
}
TINY_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TINY_BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{TINY_REV}/"
TINY = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "validation": "TinyStoriesV2-GPT4-valid.txt",
}
SPLITS = {"train": "train", "validation": "valid", "test": "test"}
USER_AGENT = "Synthera-dataset-preparation/1.0 (research corpus downloader)"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * BLOCK), b""):
            sha.update(chunk)
    return sha.hexdigest()


def download(url: str, destination: Path, *, sha256: str | None = None,
             size: int | None = None, cap: int | None = None, retries: int = 4) -> Path:
    """Resume HTTP ranges if possible; atomically publish complete validated files."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        # The caller verifies text files against the manifest before invoking this.
        if (sha256 is not None and size is not None
                and destination.stat().st_size == size and digest(destination) == sha256):
            return destination
        destination.unlink()
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        if cap is not None and offset >= cap:
            with partial.open("r+b") as output:
                output.truncate(cap)
            os.replace(partial, destination)
            return destination
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                status = getattr(response, "status", None) or 200
                if offset and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise IOError(f"invalid resume range: {content_range!r}")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
                    if not match:
                        raise IOError(f"invalid Content-Range: {content_range!r}")
                    expected_total = None if match[3] == "*" else int(match[3])
                    mode = "ab"
                elif status == 200:
                    # CDN ignores Range: restart rather than appending duplicate bytes.
                    offset = 0
                    length = response.headers.get("Content-Length")
                    expected_total = int(length) if length else None
                    mode = "wb"
                else:
                    raise IOError(f"unexpected HTTP status {status}")
                written = offset
                with partial.open(mode) as output:
                    while True:
                        remaining = None if cap is None else cap - written
                        if remaining is not None and remaining <= 0:
                            break
                        chunk = response.read(min(BLOCK, remaining) if remaining is not None else BLOCK)
                        if not chunk:
                            break
                        output.write(chunk)
                        written += len(chunk)
                if written == 0:
                    raise IOError("source returned no data")
                required = min(expected_total, cap) if expected_total is not None and cap is not None else (expected_total or cap)
                if required is not None and written < required:
                    raise IOError(f"incomplete download ({written:,} of {required:,} bytes)")
                if size is not None and written != size:
                    raise IOError(f"incorrect download size ({written:,}, expected {size:,})")
                if sha256 is not None and digest(partial) != sha256:
                    partial.unlink(missing_ok=True)
                    raise IOError("SHA256 mismatch; rejected downloaded archive")
                os.replace(partial, destination)
                return destination
        except (OSError, urllib.error.URLError, ValueError) as error:
            if attempt + 1 == retries:
                raise RuntimeError(f"unable to download {url}: {error}") from error
            print(f"Retry {attempt + 1}/{retries} for {destination.name}: {error}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 8))
    raise AssertionError("unreachable")


def copy_stream(source, destination: Path, cap: int | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with temporary.open("wb") as output:
            remaining = cap
            while True:
                chunk = source.read(BLOCK if remaining is None else min(BLOCK, remaining))
                if not chunk:
                    break
                output.write(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
                    if remaining == 0:
                        break
        if temporary.stat().st_size == 0:
            raise ValueError(f"empty corpus split: {destination}")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def entry(dest: Path, source: str, license_id: str, cap: int | None, root: Path) -> dict:
    return {
        "path": dest.relative_to(root).as_posix(),
        "source": source,
        "license": license_id,
        "limit_bytes": cap,
        "size_bytes": dest.stat().st_size,
        "sha256": digest(dest),
    }


def usable(dest: Path, manifest: dict, source: str, cap: int | None, root: Path, force: bool) -> bool:
    key = dest.relative_to(root).as_posix()
    old = manifest.get("files", {}).get(key, {})
    return (not force and dest.is_file() and old.get("source") == source
            and old.get("limit_bytes") == cap and old.get("size_bytes") == dest.stat().st_size
            and old.get("sha256") == digest(dest))


def write_manifest(root: Path, manifest: dict) -> None:
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    partial = root / "manifest.json.tmp"
    partial.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(partial, root / "manifest.json")


def wikitext(name: str, root: Path, manifest: dict, train_cap: int | None,
             *, force: bool, keep_cache: bool) -> None:
    spec = WIKI[name]
    url = "https://s3.amazonaws.com/research.metamind.io/wikitext/" + spec["archive"]
    version = spec["version"]
    targets = {split: root / split / f"wikitext{version}.txt" for split in SPLITS}
    pending = {
        split: path for split, path in targets.items()
        if not usable(path, manifest, url, train_cap if split == "train" else None, root, force)
    }
    if not pending:
        print(f"{name}: already present and verified")
        return
    archive = root / ".cache" / spec["archive"]
    print(f"{name}: downloading archive ({spec['size'] / 1e6:.1f} MB) from {url}", flush=True)
    download(url, archive, sha256=spec["sha256"], size=spec["size"])
    try:
        with zipfile.ZipFile(archive) as zipped:
            for split, target in pending.items():
                member = f"wikitext-{version}-raw/wiki.{SPLITS[split]}.raw"
                if member not in zipped.namelist():
                    raise ValueError(f"missing expected archive member {member}")
                with zipped.open(member) as source:
                    copy_stream(source, target, train_cap if split == "train" else None)
                manifest["files"][target.relative_to(root).as_posix()] = entry(
                    target, url, "CC-BY-SA-4.0", train_cap if split == "train" else None, root)
                write_manifest(root, manifest)
                print(f"  {target}: {target.stat().st_size:,} bytes", flush=True)
    finally:
        if not keep_cache:
            archive.unlink(missing_ok=True)


def tinystories(root: Path, manifest: dict, train_cap: int | None, *, force: bool) -> None:
    for split, filename in TINY.items():
        url = TINY_BASE + filename
        target = root / split / "tinystories-v2.txt"
        limit = train_cap if split == "train" else None
        if usable(target, manifest, url, limit, root, force):
            print(f"tinystories {split}: already present and verified")
            continue
        if force:
            target.unlink(missing_ok=True)
        print(f"tinystories {split}: downloading from {url}", flush=True)
        download(url, target, cap=limit)
        manifest["files"][target.relative_to(root).as_posix()] = entry(
            target, url, "CDLA-Sharing-1.0", limit, root)
        write_manifest(root, manifest)
        print(f"  {target}: {target.stat().st_size:,} bytes", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["wikitext2", "wikitext103", "tinystories", "all"],
                        default=["wikitext103"], help="defaults to WikiText-103; all = WikiText-103 + TinyStories")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--max-train-mib", type=int, metavar="MIB", help="cap each training split to the first N MiB")
    parser.add_argument("--force", action="store_true", help="replace existing downloaded splits")
    parser.add_argument("--keep-cache", action="store_true", help="retain original WikiText archives")
    args = parser.parse_args(argv)
    if args.max_train_mib is not None and not (1 <= args.max_train_mib <= 65536):
        parser.error("--max-train-mib must be between 1 and 65536")
    datasets = ["wikitext103", "tinystories"] if "all" in args.datasets else list(dict.fromkeys(args.datasets))
    root = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema": 1, "files": {}}
    if manifest.get("schema") != 1 or not isinstance(manifest.get("files"), dict):
        parser.error("unsupported or invalid dataset manifest schema")
    cap = None if args.max_train_mib is None else args.max_train_mib * BLOCK
    for name in datasets:
        if name in WIKI:
            wikitext(name, root, manifest, cap, force=args.force, keep_cache=args.keep_cache)
        else:
            tinystories(root, manifest, cap, force=args.force)
    print(f"\nCompleted. Train: {root / 'train'} | Validate: {root / 'validation'} | Test: {root / 'test'}")
    print("Use data/train for --data and data/validation for --eval.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
