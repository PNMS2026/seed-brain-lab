"""Tests verifying Kaggle runner bundle staging stays clean and excludes secrets/outputs."""

from __future__ import annotations

import base64
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))

import sync  # noqa: E402


def test_stage_kernel_bundle_extracts_cleanly_and_excludes_secrets() -> None:
    staging_dir, slug = sync.stage_kernel_bundle("configs/kaggle_smoke.yaml")
    assert slug == "your-kaggle-username/seed-brain-stage0-smoke"
    assert (staging_dir / "kernel-metadata.json").is_file()
    bundle_text = (staging_dir / "runner_bundle.py").read_text(encoding="utf-8")
    assert "tempfile.gettempdir()" in bundle_text

    meta = json.loads((staging_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "runner_bundle.py"
    assert meta["enable_gpu"] is True

    marker = 'ARCHIVE_B64 = "'
    start = bundle_text.index(marker) + len(marker)
    end = bundle_text.index('"', start)
    raw_tar = base64.b64decode(bundle_text[start:end])
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tar:
        names = tar.getnames()

    assert "configs/kaggle_smoke.yaml" in names
    assert "kaggle/train_entry.py" in names
    assert "src/seed_brain/brain/snapshot.py" in names
    assert all("kaggle.json" not in n for n in names)
    assert all(not n.startswith("experiments/") for n in names)


def test_stage_kernel_bundle_supports_stage4_custom_slug() -> None:
    staging_dir, slug = sync.stage_kernel_bundle(
        "configs/stage4_kaggle.yaml",
        stage="stage4",
        slug="your-kaggle-username/seed-brain-stage4",
        title="Seed Brain Stage 4",
    )
    assert slug == "your-kaggle-username/seed-brain-stage4"
    meta = json.loads((staging_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "your-kaggle-username/seed-brain-stage4"
    assert meta["title"] == "Seed Brain Stage 4"
    bundle_text = (staging_dir / "runner_bundle.py").read_text(encoding="utf-8")
    assert "configs/stage4_kaggle.yaml" in bundle_text
    assert '"--stage", \'stage4\'' in bundle_text or "'--stage', 'stage4'" in bundle_text
