# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from wfm_inference.lilypad_entrypoint import _apply_recipe_overrides, _parallelism_axis_flags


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


def test_setup_custom_checkpoint_downloads_and_caches(tmp_path) -> None:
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

    assert dest == cache_root / "sensor-sim-wfm" / "exports/run1/iter_200"
    assert cached_client.download_file.call_count == 2

    # Second call hits worker cache and skips S3 pagination.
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


def test_setup_custom_checkpoint_fails_closed_without_marker(tmp_path) -> None:
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from wfm_inference.lilypad_entrypoint import _setup_custom_checkpoint

    cache_root = tmp_path / "cache"
    plain_client = MagicMock()
    cached_client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [{"Contents": [{"Key": "exports/run1/iter_200/config.json"}]}]
    plain_client.get_paginator.return_value = paginator
    cached_client.download_file.side_effect = lambda bucket, key, dest: Path(dest).write_text("{}")

    with pytest.raises(FileNotFoundError, match="checkpoint.json"):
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
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": "exports/run1/iter_200/checkpoint.json"},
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

    assert not (cache_root / "sensor-sim-wfm" / "exports/run1/iter_200").exists()
