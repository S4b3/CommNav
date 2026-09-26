"""Offline tests for verified checkpoint downloads; no model dependencies."""

import hashlib
import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_checkpoints.py"
spec = importlib.util.spec_from_file_location("checkpoint_downloads", SCRIPT)
downloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloads)


def test_verified_download_and_existing_file_reuse(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    content = b"checkpoint fixture"
    (assets / "model.pth").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    root = tmp_path / "checkout"
    relative = Path("checkpoints/model.pth")

    downloads.download_artifact(assets.as_uri(), relative, digest, root)
    assert (root / relative).read_bytes() == content

    # Verified local files do not require the host to be reachable.
    downloads.download_artifact("https://unreachable.invalid", relative, digest, root)
    assert not list(root.rglob("*.part"))


def test_bad_download_does_not_install_a_partial_checkpoint(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "model.pth").write_bytes(b"corrupt checkpoint")
    root = tmp_path / "checkout"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        downloads.download_artifact(assets.as_uri(), Path("model.pth"), "0" * 64, root)
    assert not (root / "model.pth").exists()
    assert not list(root.rglob("*.part"))


def test_existing_different_checkpoint_is_preserved(tmp_path):
    destination = tmp_path / "model.pth"
    destination.write_bytes(b"my training weights")
    with pytest.raises(ValueError, match="Existing file"):
        downloads.download_artifact("https://unreachable.invalid", Path("model.pth"), "0" * 64, tmp_path)
    assert destination.read_bytes() == b"my training weights"


@pytest.mark.parametrize("entry", [
    "../model.pth", "/tmp/model.pth", "model.zip", "checkpoints/../../model.pth",
])
def test_manifest_rejects_invalid_destinations(tmp_path, entry):
    manifest = tmp_path / "manifest"
    manifest.write_text(f"{'0' * 64}  {entry}\n")
    with pytest.raises(ValueError, match="Invalid artifact"):
        downloads.read_manifest(manifest)


def test_manifest_rejects_duplicate_asset_names(tmp_path):
    manifest = tmp_path / "manifest"
    manifest.write_text(f"{'0' * 64}  one/model.pth\n{'0' * 64}  two/model.pth\n")
    with pytest.raises(ValueError, match="Invalid artifact"):
        downloads.read_manifest(manifest)
