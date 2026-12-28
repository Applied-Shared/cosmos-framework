# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock

import pytest

from wfm_inference import lilypad_entrypoint
from wfm_inference.lilypad_entrypoint import _apply_recipe_overrides, _parallelism_axis_flags


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://example.invalid")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,3,5,1")
    client = MagicMock()
    client.get_paginator.return_value.paginate.return_value = []
    monkeypatch.setattr(lilypad_entrypoint.boto3, "client", lambda *args, **kwargs: client)
    jobs = [
        {
            "control_bucket": "input",
            "control_prefix": f"clip-{index}",
            "output_bucket": "output",
            "output_prefix": f"clip-{index}",
            "spec_json": f"clip-{index}.json",
        }
        for index in range(3)
    ]
    return jobs, client


def test_gpu_groups_run_jobs_concurrently_with_isolated_outputs(batch, monkeypatch) -> None:
    jobs, client = batch
    first_two = Barrier(2, timeout=3)
    calls = {}

    def infer(command, *, capture_output, env=None):
        spec = Path(command[command.index("-i") + 1]).stem
        output = Path(command[command.index("-o") + 1])
        calls[spec] = (command, env, output)
        if spec in ("clip-0", "clip-1"):
            first_two.wait()
        (output / "video.mp4").write_text(spec)
        return MagicMock(returncode=0)

    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4, "gpus_per_job": 2}, jobs)

    assert set(calls) == {"clip-0", "clip-1", "clip-2"}
    assert {calls[spec][1]["CUDA_VISIBLE_DEVICES"] for spec in ("clip-0", "clip-1")} == {"7,3", "5,1"}
    assert len({output for _, _, output in calls.values()}) == 3
    for command, env, _ in calls.values():
        assert command[:4] == ["torchrun", "--nproc-per-node=2", "--standalone", "--local-addr=127.0.0.1"]
        assert env["CUDA_VISIBLE_DEVICES"] in {"7,3", "5,1"}
        assert env["HF_HUB_OFFLINE"] == "1"
    assert {call.args[2] for call in client.upload_file.call_args_list} == {
        f"clip-{index}/video.mp4" for index in range(3)
    }
    assert {call.kwargs["Key"] for call in client.put_object.call_args_list} == {
        f"clip-{index}/succeed.txt" for index in range(3)
    }


def test_no_gpu_split_keeps_serial_full_node_launch(batch, monkeypatch) -> None:
    jobs, _ = batch
    infer = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4}, jobs)

    assert [Path(call.args[0][call.args[0].index("-i") + 1]).stem for call in infer.call_args_list] == [
        "clip-0",
        "clip-1",
        "clip-2",
    ]
    for call in infer.call_args_list:
        assert call.args[0][:4] == ["torchrun", "--nproc-per-node=4", "--master-addr=127.0.0.1", "--master-port=29500"]
        assert call.kwargs.get("env") is None


def test_single_gpu_group_uses_python_and_preserves_ray_device_ids(batch, monkeypatch) -> None:
    jobs, _ = batch
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-uuid,5")
    infer = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 2, "gpus_per_job": 1}, jobs[:1])

    assert infer.call_args.args[0][:2] == ["python", "-m"]
    assert infer.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-uuid"


def test_single_gpu_float_reservation_keeps_legacy_launch(batch, monkeypatch) -> None:
    jobs, _ = batch
    infer = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 1.0}, jobs[:1])
    assert infer.call_args.args[0][:2] == ["python", "-m"]
    assert infer.call_args.kwargs.get("env") is None


@pytest.mark.parametrize("gpus_per_job", [0, 3, 8, True, "2"])
def test_invalid_gpu_group_size_does_not_submit_to_ray(batch, monkeypatch, gpus_per_job) -> None:
    jobs, _ = batch
    init = MagicMock()
    monkeypatch.setattr(lilypad_entrypoint.ray, "init", init)
    with pytest.raises(ValueError, match="gpus_per_job"):
        lilypad_entrypoint.run({"num_gpus": 4, "gpus_per_job": gpus_per_job, "jobs": jobs})
    init.assert_not_called()


@pytest.mark.parametrize("visible_devices", ["7,3", "7,3,7,1", ""])
def test_gpu_split_rejects_an_incorrect_ray_gpu_allocation(batch, monkeypatch, visible_devices) -> None:
    jobs, _ = batch
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    infer = MagicMock()
    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4, "gpus_per_job": 2}, jobs)
    infer.assert_not_called()


def test_gpu_split_rejects_overlapping_output_prefixes(batch, monkeypatch) -> None:
    jobs, _ = batch
    jobs[1]["output_prefix"] = "/clip-0/samples"
    infer = MagicMock()
    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    with pytest.raises(ValueError, match="overlapping output prefixes"):
        lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4, "gpus_per_job": 2}, jobs)
    infer.assert_not_called()


def test_gpu_split_preserves_failure_logging_and_does_not_mark_failed_job_successful(batch, monkeypatch) -> None:
    jobs, client = batch
    first_two = Barrier(2, timeout=3)

    def infer(command, *, capture_output, env=None):
        spec = Path(command[command.index("-i") + 1]).stem
        output = Path(command[command.index("-o") + 1])
        first_two.wait()
        (output / "console.log").write_text("test failure log")
        return MagicMock(returncode=7 if spec == "clip-0" else 0)

    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    with pytest.raises(RuntimeError, match=r"Job 1/2 inference exited with code 7"):
        lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4, "gpus_per_job": 2}, jobs[:2])

    assert {call.args[2] for call in client.upload_file.call_args_list} == {
        "clip-0/_debug/console.log",
        "clip-1/console.log",
    }
    assert [call.kwargs["Key"] for call in client.put_object.call_args_list] == ["clip-1/succeed.txt"]


def test_gpu_split_cancellation_does_not_start_queued_jobs(batch, monkeypatch) -> None:
    jobs, client = batch
    running = Barrier(3, timeout=3)

    def infer(command, *, capture_output, env=None):
        running.wait()
        return MagicMock(returncode=0)

    def cancel_when_jobs_start(*args, **kwargs):
        running.wait()
        raise KeyboardInterrupt

    monkeypatch.setattr(lilypad_entrypoint.subprocess, "run", infer)
    monkeypatch.setattr(lilypad_entrypoint, "wait", cancel_when_jobs_start)
    with pytest.raises(KeyboardInterrupt):
        lilypad_entrypoint._run_batch_on_gpu._function({"num_gpus": 4, "gpus_per_job": 2}, jobs)

    assert {call.kwargs["Key"] for call in client.put_object.call_args_list} == {
        "clip-0/succeed.txt",
        "clip-1/succeed.txt",
    }


def test_parallelism_axis_flags_omitted_when_unconfigured() -> None:
    """An unpinned axis must stay on the preset's own default."""
    assert _parallelism_axis_flags({"parallelism_preset": "latency", "num_gpus": 8}) == []


def test_parallelism_axis_flags_emits_configured_axes() -> None:
    flags = _parallelism_axis_flags(
        {"parallelism_preset": "latency", "num_gpus": 8, "dp_shard_size": 1, "cp_size": 4}
    )

    assert flags == ["--dp-shard-size=1", "--cp-size=4"]


def test_parallelism_axis_flags_emits_all_four_in_stable_order() -> None:
    flags = _parallelism_axis_flags(
        {
            "cfgp_size": 2,
            "cp_size": 4,
            "dp_replicate_size": 1,
            "dp_shard_size": 1,
        }
    )

    assert flags == [
        "--dp-shard-size=1",
        "--dp-replicate-size=1",
        "--cp-size=4",
        "--cfgp-size=2",
    ]


def test_parallelism_axis_flags_keeps_explicit_zero() -> None:
    """0 means "auto" to the inference CLI, and is distinct from unset."""
    assert _parallelism_axis_flags({"dp_shard_size": 0}) == ["--dp-shard-size=0"]


def test_apply_recipe_overrides_defaults_max_frames_to_num_frames() -> None:
    """A caller who set num_frames almost always meant to bound the output too.

    Transfer inference reads output length off the control video and clamps it
    only with max_frames, so num_frames alone leaves a 350-frame control bundle
    generating in full.
    """
    spec: dict = {}

    _apply_recipe_overrides(spec, {"num_frames": 121})

    assert spec == {"num_frames": 121, "max_frames": 121}


def test_apply_recipe_overrides_respects_explicit_max_frames() -> None:
    """Explicit max_frames wins over the num_frames-derived default."""
    spec: dict = {}

    _apply_recipe_overrides(spec, {"num_frames": 121, "max_frames": 200})

    assert spec["max_frames"] == 200


def test_apply_recipe_overrides_leaves_max_frames_unset_without_num_frames() -> None:
    spec: dict = {}

    _apply_recipe_overrides(spec, {"resolution": "720"})

    assert "max_frames" not in spec


def test_apply_recipe_overrides_defaults_from_spec_json_num_frames() -> None:
    """num_frames may come from the spec.json base, not the overrides dict."""
    spec: dict = {"num_frames": 93}

    _apply_recipe_overrides(spec, {"resolution": "720"})

    assert spec["max_frames"] == 93


def test_apply_recipe_overrides_preserves_existing_max_frames_from_spec_json() -> None:
    spec: dict = {"num_frames": 121, "max_frames": 200}

    _apply_recipe_overrides(spec, {})

    assert spec["max_frames"] == 200


def test_apply_recipe_overrides_merges_multiview_dict_preserving_views() -> None:
    spec: dict = {
        "multiview": {
            "views": [{"camera_key": "camera_rear_tele_30fov", "control_path": "controls/rear.mp4"}],
            "load_caption_from_data": True,
        }
    }

    _apply_recipe_overrides(spec, {"multiview": {"resize_mode": "direct_resize", "output_size": "aspect"}})

    assert spec["multiview"] == {
        "views": [{"camera_key": "camera_rear_tele_30fov", "control_path": "controls/rear.mp4"}],
        "load_caption_from_data": True,
        "resize_mode": "direct_resize",
        "output_size": "aspect",
    }


def test_resolve_hf_cache_config_explicit_hf_keys() -> None:
    from wfm_inference.lilypad_entrypoint import _resolve_hf_cache_config

    snapshots = [{"repo": "nvidia/Cosmos3-Nano", "revision": "abc123"}]
    result = _resolve_hf_cache_config(
        {
            "hf_cache_bucket": "sensor-sim-wfm",
            "hf_cache_prefix": "checkpoints/hf-cache-cosmos3",
            "hf_snapshots": snapshots,
        }
    )

    assert result == ("sensor-sim-wfm", "checkpoints/hf-cache-cosmos3", snapshots, None)


def test_resolve_hf_cache_config_transfer_auto_yaml_keys() -> None:
    from wfm_inference.lilypad_entrypoint import _resolve_hf_cache_config

    result = _resolve_hf_cache_config(
        {
            "checkpoint_bucket": "sensor-sim-wfm",
            "checkpoint_prefix": "checkpoints/hf-cache-cosmos3",
            "checkpoint_repository": "nvidia/Cosmos3-Nano-Transfer-Auto",
            "checkpoint_revision": "ac871d0981046cfd3e7bf99e57c449520b1f28c3",
            "checkpoint_region": "us-chicago-1",
        }
    )

    assert result == (
        "sensor-sim-wfm",
        "checkpoints/hf-cache-cosmos3",
        [
            {
                "repo": "nvidia/Cosmos3-Nano-Transfer-Auto",
                "revision": "ac871d0981046cfd3e7bf99e57c449520b1f28c3",
            }
        ],
        "us-chicago-1",
    )


def test_resolve_hf_cache_config_returns_none_when_omitted() -> None:
    from wfm_inference.lilypad_entrypoint import _resolve_hf_cache_config

    assert _resolve_hf_cache_config({"checkpoint_bucket": "b", "checkpoint_key": "k"}) is None


def test_default_checkpoint_path_precedence(tmp_path) -> None:
    from wfm_inference.lilypad_entrypoint import _default_checkpoint_path

    assert _default_checkpoint_path({"checkpoint_path": "Cosmos3-Super"}, tmp_path) == "Cosmos3-Super"
    assert _default_checkpoint_path(
        {
            "checkpoint_repository": "nvidia/Cosmos3-Nano-Transfer-Auto",
            "checkpoint_revision": "ac871d09",
        },
        tmp_path,
    ) == str(tmp_path / "models--nvidia--Cosmos3-Nano-Transfer-Auto" / "snapshots" / "ac871d09")
    assert _default_checkpoint_path({}, tmp_path) == "Cosmos3-Nano"



def _make_head_metadata(etag: str = '"etag-v1"', last_modified: str = "2026-12-14T10:00:00+00:00") -> dict:
    from datetime import datetime

    return {"ETag": etag, "LastModified": datetime.fromisoformat(last_modified)}


def test_setup_custom_checkpoint_downloads_and_caches(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.return_value = _make_head_metadata()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model.safetensors"},
                {"Key": "exports/run1/iter_200/checkpoint.json"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator

    def fake_download(bucket: str, key: str, dest: str) -> None:
        Path(dest).write_text("{}")

    cached_client.download_file.side_effect = fake_download

    dest = _setup_custom_checkpoint(
        plain_client,
        cached_client,
        "sensor-sim-wfm",
        "exports/run1/iter_200/",
        cache_root,
        logging.getLogger(__name__),
    )

    assert dest.parent == cache_root / "sensor-sim-wfm" / "exports/run1/iter_200"
    assert cached_client.download_file.call_count == 3

    plain_client.get_paginator.reset_mock()
    cached_client.download_file.reset_mock()
    dest_cached = _setup_custom_checkpoint(
        plain_client,
        cached_client,
        "sensor-sim-wfm",
        "exports/run1/iter_200",
        cache_root,
        logging.getLogger(__name__),
    )
    assert dest_cached == dest
    plain_client.get_paginator.assert_not_called()
    cached_client.download_file.assert_not_called()


def test_setup_custom_checkpoint_invalidates_warm_cache_on_reexport(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model.safetensors"},
                {"Key": "exports/run1/iter_200/checkpoint.json"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator

    payload = {"weights": "v1"}
    cached_client.download_file.side_effect = lambda bucket, key, dest: Path(dest).write_text(payload["weights"])

    plain_client.head_object.return_value = _make_head_metadata(
        etag='"same-etag"', last_modified="2026-12-14T10:00:00+00:00"
    )
    first_dest = _setup_custom_checkpoint(
        plain_client,
        cached_client,
        "sensor-sim-wfm",
        "exports/run1/iter_200",
        cache_root,
        logging.getLogger(__name__),
    )
    assert (first_dest / "model.safetensors").read_text() == "v1"

    payload["weights"] = "v2"
    plain_client.head_object.return_value = _make_head_metadata(
        etag='"same-etag"', last_modified="2026-12-14T11:00:00+00:00"
    )
    second_dest = _setup_custom_checkpoint(
        plain_client,
        cached_client,
        "sensor-sim-wfm",
        "exports/run1/iter_200",
        cache_root,
        logging.getLogger(__name__),
    )

    assert second_dest != first_dest
    assert not first_dest.exists()
    assert (second_dest / "model.safetensors").read_text() == "v2"


def test_setup_custom_checkpoint_fails_closed_without_marker(tmp_path) -> None:
    import logging
    from unittest.mock import MagicMock

    import botocore.exceptions
    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
        "HeadObject",
    )

    with pytest.raises(FileNotFoundError, match="checkpoint.json"):
        _setup_custom_checkpoint(
            plain_client,
            cached_client,
            "sensor-sim-wfm",
            "exports/run1/iter_200",
            cache_root,
            logging.getLogger(__name__),
        )


def test_setup_custom_checkpoint_rejects_marker_only_download(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.return_value = _make_head_metadata()
    paginator = MagicMock()
    paginator.paginate.return_value = [{"Contents": [{"Key": "exports/run1/iter_200/checkpoint.json"}]}]
    plain_client.get_paginator.return_value = paginator
    cached_client.download_file.side_effect = lambda bucket, key, dest: Path(dest).write_text("{}")

    with pytest.raises(FileNotFoundError, match="config.json"):
        _setup_custom_checkpoint(
            plain_client,
            cached_client,
            "sensor-sim-wfm",
            "exports/run1/iter_200",
            cache_root,
            logging.getLogger(__name__),
        )

    prefix_dir = cache_root / "sensor-sim-wfm" / "exports/run1/iter_200"
    assert not any(prefix_dir.iterdir())


def test_setup_custom_checkpoint_redownloads_incomplete_cached_entry(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    from wfm_inference.lilypad_entrypoint import _checkpoint_generation_id, _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.return_value = _make_head_metadata()
    gen_id = _checkpoint_generation_id(plain_client, "sensor-sim-wfm", "exports/run1/iter_200")

    broken_cache = cache_root / "sensor-sim-wfm" / "exports/run1/iter_200" / gen_id
    broken_cache.mkdir(parents=True)
    (broken_cache / "checkpoint.json").write_text("{}")
    (broken_cache / "config.json").write_text("{}")

    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model.safetensors"},
                {"Key": "exports/run1/iter_200/checkpoint.json"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator
    cached_client.download_file.side_effect = lambda bucket, key, dest: Path(dest).write_text("repaired")

    dest = _setup_custom_checkpoint(
        plain_client,
        cached_client,
        "sensor-sim-wfm",
        "exports/run1/iter_200",
        cache_root,
        logging.getLogger(__name__),
    )

    assert dest == broken_cache
    assert (dest / "model.safetensors").read_text() == "repaired"


def test_setup_custom_checkpoint_rejects_missing_indexed_shard(tmp_path) -> None:
    import json
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.return_value = _make_head_metadata()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model-00001-of-00002.safetensors"},
                {"Key": "exports/run1/iter_200/model.safetensors.index.json"},
                {"Key": "exports/run1/iter_200/checkpoint.json"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator

    def fake_download(bucket: str, key: str, dest: str) -> None:
        if key.endswith("model.safetensors.index.json"):
            Path(dest).write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors",
                        }
                    }
                )
            )
            return
        Path(dest).write_text("{}")

    cached_client.download_file.side_effect = fake_download

    with pytest.raises(FileNotFoundError, match="model-00002-of-00002.safetensors"):
        _setup_custom_checkpoint(
            plain_client,
            cached_client,
            "sensor-sim-wfm",
            "exports/run1/iter_200",
            cache_root,
            logging.getLogger(__name__),
        )


def test_setup_custom_checkpoint_cleans_up_interrupted_download(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.return_value = _make_head_metadata()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/checkpoint.json"},
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model.safetensors"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator

    def fail_on_weights(bucket: str, key: str, dest: str) -> None:
        if key.endswith("checkpoint.json"):
            Path(dest).write_text("{}")
            return
        raise RuntimeError("network interrupted")

    cached_client.download_file.side_effect = fail_on_weights

    with pytest.raises(RuntimeError, match="network interrupted"):
        _setup_custom_checkpoint(
            plain_client,
            cached_client,
            "sensor-sim-wfm",
            "exports/run1/iter_200",
            cache_root,
            logging.getLogger(__name__),
        )

    prefix_dir = cache_root / "sensor-sim-wfm" / "exports/run1/iter_200"
    assert not any(prefix_dir.iterdir())


def test_setup_custom_checkpoint_fails_when_remote_changes_mid_download(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    plain_client.head_object.side_effect = [
        _make_head_metadata(etag='"v1"', last_modified="2026-12-14T10:00:00+00:00"),
        _make_head_metadata(etag='"v2"', last_modified="2026-12-14T10:05:00+00:00"),
    ]
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/config.json"},
                {"Key": "exports/run1/iter_200/model.safetensors"},
                {"Key": "exports/run1/iter_200/checkpoint.json"},
            ]
        }
    ]
    plain_client.get_paginator.return_value = paginator
    cached_client.download_file.side_effect = lambda bucket, key, dest: Path(dest).write_text("{}")

    with pytest.raises(RuntimeError, match="changed during download"):
        _setup_custom_checkpoint(
            plain_client,
            cached_client,
            "sensor-sim-wfm",
            "exports/run1/iter_200",
            cache_root,
            logging.getLogger(__name__),
        )

    prefix_dir = cache_root / "sensor-sim-wfm" / "exports/run1/iter_200"
    assert not any(prefix_dir.iterdir())
