#!/usr/bin/env python3
"""Download the versioned CommNav checkpoints and verify their SHA-256 hashes."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/s4b3/commnav/releases/download/v1.0.0"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    artifacts = []
    filenames = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative_path = line.split(maxsplit=1)
        destination = Path(relative_path)
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or destination.is_absolute()
            or ".." in destination.parts
            or destination.suffix != ".pth"
            or destination.name in filenames
        ):
            raise ValueError(f"Invalid artifact manifest entry: {relative_path}")
        filenames.add(destination.name)
        artifacts.append((digest, destination))
    if not artifacts:
        raise ValueError("The artifact manifest is empty.")
    return artifacts


def download_artifact(base_url, relative_path, expected_hash, root):
    root = root.resolve()
    destination = (root / relative_path).resolve()
    destination.relative_to(root)
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise ValueError(
                f"Existing file has a different checksum: {destination}. "
                "Move it aside before downloading the release checkpoint."
            )
        print(f"Verified existing {relative_path}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        url = f"{base_url.rstrip('/')}/{relative_path.name}"
        request = Request(url, headers={"User-Agent": "CommNav-checkpoints/1.0"})
        digest = hashlib.sha256()
        print(f"Downloading {relative_path.name}", flush=True)
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.",
                suffix=".part", delete=False,
            ) as output:
                temporary = Path(output.name)
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"Checksum mismatch for {relative_path.name}.")
        os.replace(temporary, destination)
        print(f"Installed and verified {relative_path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default=RELEASE_URL,
        help="Release asset directory URL (override for a mirror).",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Destination checkout (default: this repository).")
    args = parser.parse_args()
    try:
        for digest, relative_path in read_manifest(REPO_ROOT / "ARTIFACTS.sha256"):
            download_artifact(args.base_url, relative_path, digest, args.root)
    except (OSError, URLError, ValueError) as error:
        parser.exit(1, f"Checkpoint download failed: {error}\n"
                       "Check that the v1.0.0 release assets are published and reachable.\n")


if __name__ == "__main__":
    main()
