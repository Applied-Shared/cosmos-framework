# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from pathlib import Path

import pytest

from wfm_post_training_cosmos3 import model_assets
from wfm_post_training_cosmos3.model_assets import ModelAssets, download_assets, prepare, upload

REVISION = "ac871d0981046cfd3e7bf99e57c449520b1f28c3"


def _snapshot(root: Path) -> Path:
    snap = root / "hf" / "models--nvidia--Cosmos3-Nano-Transfer-Auto" / "snapshots" / REVISION
    (snap / "lidar_vae").mkdir(parents=True)
    (snap / "lidar_vae" / "config.json").write_text("{}")
    (snap / "lidar_vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"vae")
    (snap / "text_tokenizer").mkdir()
    (snap / "text_tokenizer" / "tokenizer_config.json").write_text("{}")
    return snap


def _wan(root: Path) -> Path:
    wan = root / "hf" / "models--Wan-AI--Wan2.2-TI2V-5B" / "snapshots" / "921dbaf" / "Wan2.2_VAE.pth"
    wan.parent.mkdir(parents=True)
    wan.write_bytes(b"wan")
    return wan


def _fake_convert(calls: list):
    def convert(snapshot: Path, output: Path) -> None:
        calls.append((snapshot, output))
        (output / "model").mkdir(parents=True)
        (output / "model" / ".metadata").write_bytes(b"meta")
        (output / "model" / "__0_0.distcp").write_bytes(b"shard")

    return convert


def test_prepare_builds_complete_folder_and_skips_second_convert(tmp_path):
    calls: list = []
    snap, wan = _snapshot(tmp_path), _wan(tmp_path)
    assets, revision = prepare(snap, wan, tmp_path / "out", convert=_fake_convert(calls))
    assert revision == REVISION
    assert assets.root == tmp_path / "out" / REVISION
    assert assets.missing() == []
    info = json.loads(assets.assets_file.read_text())
    assert info["repo"] == "nvidia/Cosmos3-Nano-Transfer-Auto"
    assert info["revision"] == REVISION
    assert info["video_vae"] == "Wan-AI/Wan2.2-TI2V-5B@921dbaf"
    prepare(snap, wan, tmp_path / "out", convert=_fake_convert(calls))
    assert len(calls) == 1


def test_prepare_rejects_non_snapshot_folder(tmp_path):
    with pytest.raises(ValueError, match="not an HF cache snapshot"):
        prepare(tmp_path, _wan(tmp_path), tmp_path / "out", convert=_fake_convert([]))


class _FakeBucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.order: list[str] = []

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        self.objects[key] = Path(path).read_bytes()
        self.order.append(key)

    def download_file(self, bucket: str, key: str, dest: str) -> None:
        Path(dest).write_bytes(self.objects[key])
        self.order.append(key)

    def get_paginator(self, name: str):
        bucket = self

        class _P:
            def paginate(self, Bucket: str, Prefix: str):
                yield {"Contents": [{"Key": k} for k in sorted(bucket.objects) if k.startswith(Prefix)]}

        return _P()


def test_upload_then_download_round_trip_assets_json_last(tmp_path):
    assets, revision = prepare(_snapshot(tmp_path), _wan(tmp_path), tmp_path / "out", convert=_fake_convert([]))
    bucket = _FakeBucket()
    prefix = model_assets.assets_prefix(revision)
    upload(bucket, assets, "b", prefix)
    assert bucket.order[-1] == f"{prefix}/assets.json"

    bucket.order.clear()
    got = download_assets(bucket, "b", prefix, tmp_path / "worker")
    assert got.missing() == []
    assert bucket.order[-1] == f"{prefix}/assets.json"
    assert got.lidar_vae.read_bytes() == b"vae"

    bucket.order.clear()
    download_assets(bucket, "b", prefix, tmp_path / "worker")
    assert bucket.order == []


def test_download_without_assets_json_fails(tmp_path):
    bucket = _FakeBucket()
    bucket.objects["p/dcp/model/.metadata"] = b"meta"
    with pytest.raises(FileNotFoundError, match="assets.json"):
        download_assets(bucket, "b", "p", tmp_path / "worker")


def test_missing_lists_required_paths(tmp_path):
    assert "dcp/model/.metadata" in ModelAssets(tmp_path).missing()
