# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from pathlib import Path

import pytest

from wfm_post_training_cosmos3 import lilypad_post_training_entrypoint as ep
from wfm_post_training_cosmos3.model_assets import ModelAssets

CONFIG = {
    "training_run_id": "run-1",
    "output_bucket": "b",
    "output_prefix": "finetuning_jobs/run-1",
    "num_gpus": 8,
    "max_iter": 2000,
    "save_iter": 250,
    "grad_accum_iter": 4,
    "warmup_steps": 500,
    "learning_rate": 3e-05,
    "clip_norm": 1.0,
    "sample_every_n": 1000,
}


def test_stream_overrides():
    assert ep.stream_overrides({"480", "720"}) == []
    assert ep.stream_overrides({"720"}) == [
        "~dataloader_train.dataloaders.joint_480",
        "dataloader_train.dataloaders.joint_720.ratio=1.0",
    ]
    assert ep.stream_overrides({"480"}) == [
        "~dataloader_train.dataloaders.joint_720",
        "dataloader_train.dataloaders.joint_480.ratio=1.0",
    ]
    with pytest.raises(ValueError):
        ep.stream_overrides({"1080"})
    with pytest.raises(ValueError):
        ep.stream_overrides(set())


def test_bundle_strata(tmp_path):
    (tmp_path / "samples.json").write_text(json.dumps([{"stratum": "720"}, {"stratum": "720"}]))
    assert ep.bundle_strata(tmp_path) == {"720"}


def test_build_train_cmd_direct_fine_tune(tmp_path):
    assets = ModelAssets(tmp_path)
    cmd = ep.build_train_cmd(CONFIG, assets, {"720"}, "online")
    assert cmd[:2] == ["torchrun", "--nproc-per-node=8"]
    opts = cmd[cmd.index("--") + 1 :]
    for expected in (
        "experiment=transfer_auto_phase4",
        "job.name=run-1",
        "job.wandb_mode=online",
        f"checkpoint.load_path={tmp_path / 'dcp'}",
        "checkpoint.load_training_state=False",
        "checkpoint.keys_not_to_resume=[]",
        "checkpoint.keys_to_skip_loading=[net_ema.]",
        "model.config.ema.iteration_shift=0",
        "trainer.max_iter=2000",
        "checkpoint.save_iter=250",
        "checkpoint.dcp_async_mode_enabled=False",
        "model_parallel.context_parallel_size=8",
        "model.config.parallelism.context_parallel_shard_degree=8",
        "model.config.parallelism.data_parallel_shard_degree=8",
        "~dataloader_train.dataloaders.joint_480",
        "dataloader_train.dataloaders.joint_720.ratio=1.0",
        "trainer.grad_accum_iter=4",
        "scheduler.warm_up_steps=[500]",
        "optimizer.lr=3e-05",
        "trainer.callbacks.grad_clip.clip_norm=1.0",
    ):
        assert expected in opts, expected
    assert not any("sample" in o and "every" in o for o in opts)


def test_build_train_cmd_leaves_unset_hyperparameters_to_the_recipe(tmp_path):
    config = {"training_run_id": "r", "num_gpus": 4, "context_parallel_size": 2, "fsdp_shard_size": 2}
    opts = ep.build_train_cmd(config, ModelAssets(tmp_path), {"480", "720"}, "disabled")
    assert "model_parallel.context_parallel_size=2" in opts
    assert "model.config.parallelism.data_parallel_shard_degree=2" in opts
    assert not any(
        o.startswith(("optimizer.lr", "scheduler.", "trainer.grad_accum_iter", "trainer.callbacks")) for o in opts
    )
    assert not any("dataloader_train" in o for o in opts)


def test_build_train_cmd_appends_extra_overrides(tmp_path):
    config = {
        **CONFIG,
        "extra_overrides": [
            "model.config.activation_checkpointing.mode=full",
            "model.config.parallelism.fsdp_cpu_offload=True",
        ],
    }
    cmd = ep.build_train_cmd(config, ModelAssets(tmp_path), {"720"}, "online")
    assert cmd[-2:] == [
        "model.config.activation_checkpointing.mode=full",
        "model.config.parallelism.fsdp_cpu_offload=True",
    ]


def test_build_train_cmd_rejects_invalid_extra_overrides(tmp_path):
    for bad in ("model.config.activation_checkpointing.mode=full", [""], [123]):
        with pytest.raises(ValueError, match="extra_overrides"):
            ep.build_train_cmd({**CONFIG, "extra_overrides": bad}, ModelAssets(tmp_path), {"720"}, "online")


def test_training_env(tmp_path):
    env = ep.training_env(ModelAssets(tmp_path), tmp_path / "bundle", "run-1")
    assert env["COSMOS_TRANSFER_AUTO_LOCAL_BUNDLE"] == str(tmp_path / "bundle")
    assert env["COSMOS_TRANSFER_AUTO_LIDAR_VAE"].endswith("lidar_vae/diffusion_pytorch_model.safetensors")
    assert env["COSMOS_TRANSFER_AUTO_VIDEO_VAE"].endswith("wan2.2_vae/Wan2.2_VAE.pth")
    assert env["IMAGINAIRE_OUTPUT_ROOT"].endswith("post_training/run-1/output")


def test_local_checkpoints_dir_matches_recipe_job_path():
    path = ep.local_checkpoints_dir("run-1")
    assert path.parts[-4:] == ("cosmos3", "transfer_auto", "run-1", "checkpoints")


def test_recipe_lidar_fps_reads_nvidia_recipe():
    assert ep.recipe_lidar_fps() == 10.0


class _FakeClient:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        self.objects[key] = Path(path).read_bytes()

    def download_file(self, bucket: str, key: str, dest: str) -> None:
        Path(dest).write_bytes(self.objects[key])

    def get_paginator(self, name: str):
        objects = self.objects

        class _P:
            def paginate(self, Bucket: str, Prefix: str, Delimiter: str | None = None):
                keys = [k for k in sorted(objects) if k.startswith(Prefix)]
                if Delimiter:
                    subs = sorted(
                        {
                            Prefix + k[len(Prefix) :].split(Delimiter)[0] + Delimiter
                            for k in keys
                            if Delimiter in k[len(Prefix) :]
                        }
                    )
                    yield {"CommonPrefixes": [{"Prefix": s} for s in subs]}
                else:
                    yield {"Contents": [{"Key": k} for k in keys]}

        return _P()


def _save(checkpoints: Path, name: str) -> None:
    (checkpoints / name / "model").mkdir(parents=True)
    (checkpoints / name / "model" / "__0_0.distcp").write_bytes(name.encode())
    (checkpoints / "latest_checkpoint.txt").write_text(name + "\n")


def test_uploader_uploads_latest_and_deletes_older(tmp_path, monkeypatch):
    monkeypatch.setattr("wfm_post_training_cosmos3.oci_helpers._worker_client", lambda: client)
    client = _FakeClient()
    uploader = ep.CheckpointUploader(client, tmp_path, "b", "finetuning_jobs/run-1")
    _save(tmp_path, "iter_000000250")
    uploader.upload_latest()
    assert "finetuning_jobs/run-1/checkpoints/iter_000000250/model/__0_0.distcp" in client.objects
    _save(tmp_path, "iter_000000500")
    uploader.upload_latest()
    assert "finetuning_jobs/run-1/checkpoints/iter_000000500/model/__0_0.distcp" in client.objects
    assert not (tmp_path / "iter_000000250").exists()
    assert (tmp_path / "iter_000000500").exists()
    uploader.upload_latest()
    assert uploader.uploaded == {"iter_000000250", "iter_000000500"}


def test_download_oci_resume_picks_newest(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "WORKER_CACHE_DIR", tmp_path)
    client = _FakeClient()
    for name in ("iter_000000250", "iter_000000500"):
        client.objects[f"finetuning_jobs/run-1/checkpoints/{name}/model/__0_0.distcp"] = name.encode()
    assert ep.download_oci_resume(client, CONFIG) == "iter_000000500"
    local = ep.local_checkpoints_dir("run-1")
    assert (local / "latest_checkpoint.txt").read_text().strip() == "iter_000000500"
    assert (local / "iter_000000500" / "model" / "__0_0.distcp").read_bytes() == b"iter_000000500"
    assert not (local / "iter_000000250").exists()


def test_download_oci_resume_without_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "WORKER_CACHE_DIR", tmp_path)
    assert ep.download_oci_resume(_FakeClient(), CONFIG) is None


def test_resolve_resize_mode():
    assert ep.resolve_resize_mode({}) == "center_crop"
    assert ep.resolve_resize_mode({"resize_mode": None}) == "center_crop"
    assert ep.resolve_resize_mode({"resize_mode": "center_crop"}) == "center_crop"
    assert ep.resolve_resize_mode({"resize_mode": "direct_resize"}) == "direct_resize"
    for bad in ("letterbox", "", 123):
        with pytest.raises(ValueError, match="Unsupported resize_mode"):
            ep.resolve_resize_mode({"resize_mode": bad})


def test_run_on_worker_forwards_resize_mode_to_bundle_request(tmp_path, monkeypatch):
    captured_requests = []
    assets = ModelAssets(tmp_path / "assets")

    monkeypatch.setattr(ep, "WORKER_CACHE_DIR", tmp_path)
    monkeypatch.setattr(ep, "make_plain_client", lambda: _FakeClient())
    monkeypatch.setattr(ep, "download_assets", lambda *_args, **_kwargs: assets)

    def fake_build(request):
        captured_requests.append(request)
        raise RuntimeError("stop-after-bundle-request")

    monkeypatch.setattr(ep, "build_training_bundle", fake_build)
    config = {
        **CONFIG,
        "flyte_job_id": "f1",
        "conditioning_batch_id": "b1",
        "caption_version": "v1",
        "input_bucket": "b",
        "checkpoint_bucket": "b",
        "checkpoint_key": "checkpoints/base",
        "resize_mode": "direct_resize",
    }
    with pytest.raises(RuntimeError, match="stop-after-bundle-request"):
        ep.run_on_worker(config)
    assert len(captured_requests) == 1
    assert captured_requests[0].resize_mode == "direct_resize"


def test_run_on_worker_rejects_invalid_resize_mode_before_downloading_assets(tmp_path, monkeypatch):
    called = False

    def fail_download(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("download_assets should not be called")

    monkeypatch.setattr(ep, "WORKER_CACHE_DIR", tmp_path)
    monkeypatch.setattr(ep, "make_plain_client", lambda: _FakeClient())
    monkeypatch.setattr(ep, "download_assets", fail_download)
    with pytest.raises(ValueError, match="Unsupported resize_mode"):
        ep.run_on_worker({**CONFIG, "resize_mode": "invalid"})
    assert not called
