from pathlib import Path
from unittest.mock import MagicMock

import pytest

from wfm_inference.export_transfer_auto_checkpoint import (
    EXPORT_COMPLETION_MARKER,
    TRANSFER_AUTO_PER_VIEW_CAPTION_TASK,
    build_export_cmd,
    download_dcp_model,
    upload_export_dir,
    validate_export_dir,
)


def test_build_export_cmd_defaults() -> None:
    cmd = build_export_cmd(
        Path("/tmp/iter_000000200"),
        Path("/tmp/config.yaml"),
        Path("/tmp/exported"),
    )

    assert "-m" in cmd
    assert "cosmos_framework.scripts.export_model" in cmd
    assert "--checkpoint-path" in cmd
    assert "/tmp/iter_000000200" in cmd
    assert "--config-file" in cmd
    assert "/tmp/config.yaml" in cmd
    assert "--use-ema-weights" in cmd
    assert "--no-vit" in cmd
    assert "--student-only-checkpoint-metadata" in cmd
    assert "--bundle-lidar-vae" in cmd
    assert "--per-view-captions" in cmd
    assert "on" in cmd
    assert "--per-view-caption-task" in cmd
    assert TRANSFER_AUTO_PER_VIEW_CAPTION_TASK in cmd
    assert "--verify" not in cmd


def test_build_export_cmd_regular_weights_and_verify() -> None:
    cmd = build_export_cmd(
        Path("/tmp/iter_000000200"),
        Path("/tmp/config.yaml"),
        Path("/tmp/exported"),
        use_ema_weights=False,
        bundle_lidar_vae=False,
        verify=True,
    )

    assert "--no-use-ema-weights" in cmd
    assert "--use-ema-weights" not in cmd
    assert "--bundle-lidar-vae" not in cmd
    assert "--verify" in cmd


def test_validate_export_dir_orders_completion_marker_last(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "config.json").write_text("{}")
    (export_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (export_dir / "lidar_vae").mkdir()
    (export_dir / "lidar_vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"vae")
    (export_dir / EXPORT_COMPLETION_MARKER).write_text("{}")

    files = validate_export_dir(export_dir)

    assert files[-1].name == EXPORT_COMPLETION_MARKER
    assert len(files) == 4


def test_validate_export_dir_requires_marker_config_and_safetensors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint.json"):
        validate_export_dir(tmp_path)

    (tmp_path / EXPORT_COMPLETION_MARKER).write_text("{}")
    with pytest.raises(FileNotFoundError, match="config.json"):
        validate_export_dir(tmp_path)

    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="safetensors"):
        validate_export_dir(tmp_path)


def test_download_dcp_model_reads_only_model_subtree(tmp_path: Path) -> None:
    client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "finetuning_jobs/run1/checkpoints/iter_000000200/model/.metadata"},
                {"Key": "finetuning_jobs/run1/checkpoints/iter_000000200/model/__0_0.distcp"},
            ]
        }
    ]
    client.get_paginator.return_value = paginator

    result = download_dcp_model(
        client,
        "sensor-sim-wfm",
        "finetuning_jobs/run1/checkpoints/iter_000000200",
        tmp_path,
    )

    assert result == tmp_path
    paginator.paginate.assert_called_once_with(
        Bucket="sensor-sim-wfm",
        Prefix="finetuning_jobs/run1/checkpoints/iter_000000200/model/",
    )
    assert client.download_file.call_count == 2


def test_upload_export_dir_uploads_completion_marker_last(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "config.json").write_text("{}")
    (export_dir / "model.safetensors").write_bytes(b"weights")
    (export_dir / EXPORT_COMPLETION_MARKER).write_text("{}")
    client = MagicMock()

    count = upload_export_dir(client, export_dir, "sensor-sim-wfm", "exports/run1/iter_200/")

    assert count == 3
    uploaded_keys = [call.args[2] for call in client.upload_file.call_args_list]
    assert uploaded_keys[-1] == "exports/run1/iter_200/checkpoint.json"
