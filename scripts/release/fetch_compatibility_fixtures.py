#!/usr/bin/env python3
"""Download, verify and log-check the pinned compatibility fixtures."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "ci"))

from verify_compatibility_cache import verify  # noqa: E402

REPOSITORY = "antgroup/vsag"
TAG = "compatibility-indexes"
MANIFEST_FIELDS = {"schema_version", "repository", "release_tag", "release_id", "assets"}
ASSET_FIELDS = {"name", "id", "size", "sha256"}
CHECKED_PREFIX = "Checking compatibility for: "
PASSED_LINE = "All compatibility checks passed"


def load_manifest(path):
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict) or set(document) != MANIFEST_FIELDS:
        raise ValueError("Invalid pinned manifest fields")
    if document["schema_version"] != 1:
        raise ValueError("Unsupported pinned manifest schema_version")
    if document["repository"] != REPOSITORY or document["release_tag"] != TAG:
        raise ValueError("Wrong pinned manifest release identity")
    if type(document["release_id"]) is not int or document["release_id"] <= 0:
        raise ValueError("Invalid pinned manifest release_id")
    if not isinstance(document["assets"], list) or not document["assets"]:
        raise ValueError("Pinned manifest asset inventory must be nonempty")
    for asset in document["assets"]:
        if not isinstance(asset, dict) or set(asset) != ASSET_FIELDS:
            raise ValueError("Invalid pinned manifest asset fields")
    return document


def hgraph_identifiers(document):
    identifiers = sorted(asset["name"][: -len(".index")] for asset in document["assets"]
                         if asset["name"].endswith("_hgraph.index"))
    if not identifiers:
        raise ValueError("Pinned manifest has no hgraph compatibility index")
    return identifiers


def download_asset(asset, destination):
    try:
        with destination.open("wb") as stream:
            try:
                completed = subprocess.run(
                    ["gh", "api", "-H", "Accept: application/octet-stream",
                     f"repos/{REPOSITORY}/releases/assets/{asset['id']}"],
                    stdout=stream, check=False)
            except FileNotFoundError:
                raise SystemExit("GitHub CLI (gh) is required to fetch compatibility fixtures")
    except OSError:
        destination.unlink(missing_ok=True)
        raise
    if completed.returncode != 0:
        destination.unlink(missing_ok=True)
        raise SystemExit(f"Failed to download pinned fixture: {asset['name']}")


def download(manifest_path, directory, identifiers_path=None):
    manifest_path, directory = Path(manifest_path), Path(directory)
    if directory.exists():
        raise SystemExit(f"Directory already exists: {directory}")
    document = load_manifest(manifest_path)
    identifiers = hgraph_identifiers(document)
    directory.mkdir(parents=True, exist_ok=False)
    for asset in document["assets"]:
        download_asset(asset, directory / asset["name"])
    shutil.copyfile(manifest_path, directory / "manifest.json")
    result = verify(directory, directory / "manifest.json")
    if identifiers_path is not None:
        Path(identifiers_path).write_text("".join(name + "\n" for name in identifiers))
    return {"ok": True, "release_id": document["release_id"], "assets": result["assets"],
            "bytes": result["bytes"], "hgraph_identifiers": identifiers}


def check_log(text, identifiers):
    lines = [line.strip() for line in text.splitlines()]
    missing = [name for name in identifiers if CHECKED_PREFIX + name not in lines]
    if missing:
        raise ValueError("Compatibility log is missing checks for: " + ", ".join(missing))
    if PASSED_LINE not in lines:
        raise ValueError(f"Compatibility log is missing the final '{PASSED_LINE}' line")
    for line in lines:
        if line.startswith("Error:") or "Compatibility check failed" in line:
            raise ValueError(f"Compatibility log reports a failure: {line}")
    return {"ok": True, "checked": len(identifiers)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--check-log", type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--identifiers", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.manifest is not None:
            if args.directory is None:
                parser.error("--directory is required with --manifest")
            summary = download(args.manifest, args.directory, args.identifiers)
        else:
            if args.identifiers is None:
                parser.error("--identifiers is required with --check-log")
            identifiers = [line.strip()
                           for line in args.identifiers.read_text().splitlines() if line.strip()]
            summary = check_log(args.check_log.read_text(), identifiers)
    except (OSError, ValueError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
