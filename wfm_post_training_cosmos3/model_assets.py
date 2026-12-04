# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Training model assets for Cosmos 3 Transfer-Auto post-training.

Training cannot load the Hugging Face snapshot that inference uses. It needs:

- ``dcp/``: the released model converted with NVIDIA's ``convert_model_to_dcp``
  (``dcp/model/.metadata`` and shards). It is the ``checkpoint.load_path`` of a
  direct fine-tune. It holds the regular weights only, no EMA and no optimizer.
- ``lidar_vae/``: ``config.json`` and ``diffusion_pytorch_model.safetensors``
  from the same snapshot (``COSMOS_TRANSFER_AUTO_LIDAR_VAE``).
- ``text_tokenizer/``: the snapshot's text tokenizer; ``auto_bundle`` copies it
  into the bundle.
- ``wan2.2_vae/Wan2.2_VAE.pth``: the video VAE from ``Wan-AI/Wan2.2-TI2V-5B``
  (``COSMOS_TRANSFER_AUTO_VIDEO_VAE``).
- ``assets.json``: where each part came from.

``prepare`` builds this folder once per checkpoint revision and uploads it to
``checkpoints/cosmos3-transfer-auto-dcp/<revision>/``. That prefix is the
``checkpoint_key`` of the applied3 workload config
``cosmos3_transfer_auto_post_training.yaml``. The training entrypoint downloads
it with ``download_assets`` and reads the paths from ``ModelAssets``.

Run (CPU only; about 70 GB of RAM for the 15.75B-parameter model):

    python -m wfm_post_training_cosmos3.model_assets \\
        --hf-snapshot <.../models--nvidia--Cosmos3-Nano-Transfer-Auto/snapshots/<revision>> \\
        --wan-vae <.../Wan2.2_VAE.pth> \\
        --work-dir <local folder> \\
        --bucket sensor-sim-wfm
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ASSETS_PREFIX = "checkpoints/cosmos3-transfer-auto-dcp"
DCP_DIR = "dcp"
LIDAR_VAE_DIR = "lidar_vae"
LIDAR_VAE_FILE = "diffusion_pytorch_model.safetensors"
TEXT_TOKENIZER_DIR = "text_tokenizer"
WAN_VAE_DIR = "wan2.2_vae"
WAN_VAE_FILE = "Wan2.2_VAE.pth"
ASSETS_FILE = "assets.json"
CONVERT_MODULE = "cosmos_framework.scripts.convert_model_to_dcp"


@dataclass(frozen=True)
class ModelAssets:
    """Local paths of the training model assets under one root folder."""

    root: Path

    @property
    def dcp(self) -> Path:
        return self.root / DCP_DIR

    @property
    def lidar_vae(self) -> Path:
        return self.root / LIDAR_VAE_DIR / LIDAR_VAE_FILE

    @property
    def text_tokenizer(self) -> Path:
        return self.root / TEXT_TOKENIZER_DIR

    @property
    def video_vae(self) -> Path:
        return self.root / WAN_VAE_DIR / WAN_VAE_FILE

    @property
    def assets_file(self) -> Path:
        return self.root / ASSETS_FILE

    def missing(self) -> list[str]:
        """Return the required paths that do not exist; empty when complete."""
        required = [
            self.dcp / "model" / ".metadata",
            self.lidar_vae,
            self.root / LIDAR_VAE_DIR / "config.json",
            self.text_tokenizer / "tokenizer_config.json",
            self.video_vae,
            self.assets_file,
        ]
        return [str(p.relative_to(self.root)) for p in required if not p.exists()]


def assets_prefix(revision: str) -> str:
    return f"{ASSETS_PREFIX}/{revision}"


def _snapshot_identity(hf_snapshot: Path) -> tuple[str, str]:
    """Return (repo, revision) from an HF cache path ``models--<org>--<name>/snapshots/<rev>``."""
    if hf_snapshot.parent.name != "snapshots" or not hf_snapshot.parent.parent.name.startswith("models--"):
        raise ValueError(f"{hf_snapshot} is not an HF cache snapshot folder (models--<org>--<name>/snapshots/<rev>)")
    repo = hf_snapshot.parent.parent.name[len("models--") :].replace("--", "/")
    return repo, hf_snapshot.name


def run_convert(hf_snapshot: Path, output: Path) -> None:
    """Run NVIDIA's HF -> DCP conversion in a subprocess."""
    cmd = [sys.executable, "-m", CONVERT_MODULE, "--checkpoint-path", str(hf_snapshot), "-o", str(output)]
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def prepare(
    hf_snapshot: Path,
    wan_vae: Path,
    work_dir: Path,
    *,
    convert: Callable[[Path, Path], None] = run_convert,
) -> tuple[ModelAssets, str]:
    """Build the assets folder under ``work_dir/<revision>``. Returns it and the revision.

    The conversion is skipped when ``dcp/model/.metadata`` already exists, so a
    second call after an interrupted copy or upload does not convert again.
    """
    repo, revision = _snapshot_identity(hf_snapshot)
    assets = ModelAssets(work_dir / revision)
    assets.root.mkdir(parents=True, exist_ok=True)

    if (assets.dcp / "model" / ".metadata").exists():
        logger.info("DCP already converted at %s", assets.dcp)
    else:
        convert(hf_snapshot, assets.dcp)

    for name in (LIDAR_VAE_DIR, TEXT_TOKENIZER_DIR):
        src = hf_snapshot / name
        if not src.is_dir():
            raise FileNotFoundError(f"{src} is missing from the snapshot")
        shutil.copytree(src, assets.root / name, dirs_exist_ok=True)
    assets.video_vae.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(wan_vae, assets.video_vae)

    info: dict[str, Any] = {
        "repo": repo,
        "revision": revision,
        "dcp": {"converter": CONVERT_MODULE, "contents": "regular weights only (no EMA, no optimizer)"},
        "lidar_vae": f"{repo}@{revision}/{LIDAR_VAE_DIR}",
        "text_tokenizer": f"{repo}@{revision}/{TEXT_TOKENIZER_DIR}",
        "video_vae": _wan_source(wan_vae),
    }
    assets.assets_file.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    missing = assets.missing()
    if missing:
        raise RuntimeError(f"assets folder {assets.root} is incomplete: {missing}")
    return assets, revision


def _wan_source(wan_vae: Path) -> str:
    """Return ``<repo>@<revision>`` when the VAE sits in an HF cache snapshot, else its path."""
    try:
        repo, revision = _snapshot_identity(wan_vae.parent)
    except ValueError:
        return str(wan_vae)
    return f"{repo}@{revision}"


def upload(client: Any, assets: ModelAssets, bucket: str, prefix: str) -> int:
    """Upload every file of the assets folder. ``assets.json`` goes last.

    A prefix that has ``assets.json`` is complete; ``download_assets`` checks it.
    """
    files = sorted(p for p in assets.root.rglob("*") if p.is_file() and p != assets.assets_file)
    for path in [*files, assets.assets_file]:
        key = f"{prefix.rstrip('/')}/{path.relative_to(assets.root).as_posix()}"
        client.upload_file(str(path), bucket, key)
    return len(files) + 1


def download_assets(client: Any, bucket: str, prefix: str, dest: Path) -> ModelAssets:
    """Download the assets prefix to ``dest``; reuse it when it is already complete.

    The worker keeps ``dest`` across runs, so the ~30 GB download happens once
    per worker and revision.
    """
    assets = ModelAssets(dest)
    if not assets.missing():
        logger.info("Model assets already at %s", dest)
        return assets
    prefix = prefix.rstrip("/") + "/"
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(obj["Key"] for obj in page.get("Contents", []) if not obj["Key"].endswith("/"))
    if f"{prefix}{ASSETS_FILE}" not in keys:
        raise FileNotFoundError(f"s3://{bucket}/{prefix}{ASSETS_FILE} not found; run model_assets prepare first")
    logger.info("Downloading %d model asset files from s3://%s/%s", len(keys), bucket, prefix)
    # assets.json last, so an interrupted download is detected as incomplete.
    keys.sort(key=lambda k: k.endswith(f"/{ASSETS_FILE}"))
    for key in keys:
        target = dest / key[len(prefix) :]
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))
    missing = assets.missing()
    if missing:
        raise RuntimeError(f"model assets at s3://{bucket}/{prefix} are incomplete: {missing}")
    return assets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-snapshot", type=Path, required=True, help="HF cache snapshot folder of the model")
    parser.add_argument("--wan-vae", type=Path, required=True, help="Wan2.2_VAE.pth from Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--work-dir", type=Path, required=True, help="local folder for the converted assets")
    parser.add_argument("--bucket", help="OCI bucket to upload to; omit to build locally only")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assets, revision = prepare(args.hf_snapshot, args.wan_vae, args.work_dir)
    logger.info("Assets ready at %s", assets.root)
    if args.bucket:
        from wfm_post_training_cosmos3.oci_helpers import make_plain_client

        prefix = assets_prefix(revision)
        count = upload(make_plain_client(), assets, args.bucket, prefix)
        logger.info("Uploaded %d files to s3://%s/%s/", count, args.bucket, prefix)


if __name__ == "__main__":
    main()
