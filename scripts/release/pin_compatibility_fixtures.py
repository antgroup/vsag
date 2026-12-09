#!/usr/bin/env python3
"""Pin the reviewed compatibility fixture inventory used by release gates."""
import argparse
import json
from pathlib import Path
import re
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "ci"))

from download_compatibility_inputs import REPOSITORY, TAG, api  # noqa: E402

FIXTURE_NAME = "random_512d_10K.bin"
HGRAPH_INDEX = re.compile(r"^v[0-9][0-9A-Za-z.]*_hgraph\.index$")
PLAIN_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
DIGEST = re.compile(r"^sha256:[0-9a-fA-F]{64}$")


def release_assets():
    release = api(f"releases/tags/{TAG}")
    release_id = release.get("id")
    if type(release_id) is not int or release_id <= 0 or release.get("tag_name") != TAG:
        raise ValueError("Invalid compatibility release identity")
    assets = {}
    for page in api(f"releases/{release_id}/assets?per_page=100", paginated=True):
        for asset in page:
            name = asset.get("name")
            if not isinstance(name, str) or not PLAIN_NAME.fullmatch(name):
                raise ValueError(f"Invalid compatibility asset name: {name!r}")
            if name in assets:
                raise ValueError(f"Duplicate compatibility asset: {name}")
            assets[name] = asset
    return release_id, assets


def build_manifest(release_id, assets):
    indexes = sorted(name for name in assets if HGRAPH_INDEX.fullmatch(name))
    if not indexes:
        raise ValueError("No published hgraph compatibility index found")
    if FIXTURE_NAME not in assets:
        raise ValueError(f"Missing compatibility fixture: {FIXTURE_NAME}")
    selected = [FIXTURE_NAME]
    for index in indexes:
        stem = index[: -len(".index")]
        for suffix in (".index", "_build.json", "_search.json"):
            name = stem + suffix
            if name not in assets:
                raise ValueError(f"Missing compatibility fixture: {name}")
            selected.append(name)
    document_assets = []
    for name in sorted(set(selected)):
        asset = assets[name]
        if asset.get("state") != "uploaded":
            raise ValueError(f"Compatibility asset is not uploaded: {name}")
        identifier, size = asset.get("id"), asset.get("size")
        if type(identifier) is not int or identifier <= 0:
            raise ValueError(f"Invalid compatibility asset id: {name}")
        if type(size) is not int or size <= 0:
            raise ValueError(f"Invalid compatibility asset size: {name}")
        digest = asset.get("digest")
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError(f"Missing or invalid sha256 digest: {name}")
        document_assets.append({"name": name, "id": identifier, "size": size,
                                "sha256": digest.split(":", 1)[1].lower()})
    return {"schema_version": 1, "repository": REPOSITORY, "release_tag": TAG,
            "release_id": release_id, "assets": document_assets}, len(indexes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    release_id, assets = release_assets()
    document, indexes = build_manifest(release_id, assets)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"ok": True, "release_id": release_id,
                      "assets": len(document["assets"]), "hgraph_indexes": indexes},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
