# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from wfm_post_training_cosmos3.build_bundle import (
    BuildRequest,
    BundleCheckError,
    FinetuningMappingEntry,
    VideoInfo,
    _ClientPool,
    build_training_bundle,
    check_recipe_lidar_fps,
    finetuning_mapping_key,
    group_segments,
    load_finetuning_mapping,
    run_auto_bundle,
)
from wfm_post_training_cosmos3.camera_names import CAMERA_KEYS, CAMERAS
from wfm_post_training_cosmos3.oci_helpers import OCI_BOTO_CONFIG, make_plain_client

BUCKET = "sensor-sim-wfm"
RUN_ID = "run-1"
FLYTE = "flyte-1"
BATCH = "batch-1"
CAPTION_VERSION = "cosmos-reason2-2b_view-scene-v1"
SEGMENTS = ("seg-a", "seg-b")


class FakeClient:
    """In-memory OCI bucket."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.downloads: list[str] = []
        self.uploads: dict[str, bytes] = {}

    def download_file(self, bucket: str, key: str, dest: str) -> None:
        assert bucket == BUCKET
        if key not in self.objects:
            raise FileNotFoundError(key)
        self.downloads.append(key)
        Path(dest).write_bytes(self.objects[key])

    def upload_file(self, local_path: str, bucket: str, key: str) -> None:
        assert bucket == BUCKET
        self.uploads[key] = Path(local_path).read_bytes()


class FakeAutoBundle:
    """Does what auto_bundle does to the file system, with hard links."""

    def __init__(
        self,
        lidar_fps: float = 10.0,
        transforms: dict | None = None,
        include_transforms: bool = True,
        resize_mode_override: str | None = None,
    ) -> None:
        self.calls = 0
        self.resize_modes: list[str] = []
        self.lidar_fps = lidar_fps
        self.transforms = transforms
        self.include_transforms = include_transforms
        self.resize_mode_override = resize_mode_override

    def __call__(
        self, index: Path, tokenizer: Path, output: Path, cameras: list[str], resize_mode: str = "center_crop"
    ) -> None:
        self.calls += 1
        self.resize_modes.append(resize_mode)
        assert cameras == list(CAMERA_KEYS)
        records = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
        output.mkdir(parents=True, exist_ok=False)
        (output / "assets").mkdir()
        samples = []
        for sample_index, record in enumerate(records):
            members = {}
            for asset_index, (key, relative) in enumerate(sorted(record["assets"].items())):
                source = index.parent / relative
                target = output / "assets" / f"{sample_index:06d}_{asset_index:03d}{source.suffix}"
                os.link(source, target)
                members[key] = {"path": str(target.relative_to(output)), "name": source.name}
            samples.append({"identity": record["id"], "stratum": record["stratum"], "assets": members})
        (output / "samples.json").write_text(json.dumps(samples))
        manifest: dict = {"complete": True, "sample_count": len(records)}
        if self.include_transforms:
            if self.transforms is not None:
                manifest["transforms"] = self.transforms
            else:
                effective_resize = self.resize_mode_override if self.resize_mode_override is not None else resize_mode
                per_stratum: dict = {"lidar_fps": self.lidar_fps}
                if effective_resize != "center_crop":
                    per_stratum["resize_mode"] = effective_resize
                manifest["transforms"] = {height: dict(per_stratum) for height in ("480", "720")}
        (output / "manifest.json").write_text(json.dumps(manifest))


def _wsm_manifest(bundle_id: str) -> dict:
    cameras = {
        f"short_{index}": {"sensor_name": camera_key, "wsm": f"controls/short_{index}.mp4"}
        for index, (camera_key, _) in enumerate(CAMERAS)
    }
    return {
        "control_bundle_id": bundle_id,
        "source_workflow": "SDS_COSMOS3",
        "fps": 10,
        "frame_count": 297,
        "files": {"cameras": cameras},
    }


def _inputs_manifest(bundle_id: str, fps: int = 10, lidar_fps: int = 10) -> dict:
    return {
        "control_bundle_id": bundle_id,
        "source_workflow": "SDS_COSMOS3_TRAINING_INPUTS",
        "fps": fps,
        "frame_count": 297,
        "lidar": {
            "fps": lidar_fps,
            "files": {"lidar_rangemap": "lidar/lidar_rangemap.tar", "hdmap_rangemap": "lidar/hdmap_rangemap.tar"},
        },
    }


def _bucket(caption_text: str = "A car drives \u2014 slowly.") -> dict[str, bytes]:
    objects: dict[str, bytes] = {}
    mapping_lines = []
    for seg in SEGMENTS:
        wsm_id, inputs_id = f"{seg}-wsm", f"{seg}-inputs"
        mapping_lines += [f"{seg} hash {wsm_id}", f"{seg} hash {inputs_id}"]
        objects[f"control_bundles/{wsm_id}/manifest.json"] = json.dumps(_wsm_manifest(wsm_id)).encode()
        objects[f"control_bundles/{inputs_id}/manifest.json"] = json.dumps(_inputs_manifest(inputs_id)).encode()
        for index, (_, sds_camera) in enumerate(CAMERAS):
            objects[f"rgb/sds/{seg}/{sds_camera}.mp4"] = f"rgb {seg} {sds_camera}".encode()
            objects[f"control_bundles/{wsm_id}/controls/short_{index}.mp4"] = f"wsm {seg} {index}".encode()
            caption = {"caption": caption_text, "caption_spec": "x", "camera": sds_camera, "env_camera": "FRONT_CENTER"}
            objects[f"captions/sds/{seg}/{sds_camera}/{CAPTION_VERSION}.json"] = json.dumps(
                caption, ensure_ascii=False
            ).encode("utf-8")
        objects[f"control_bundles/{inputs_id}/lidar/lidar_rangemap.tar"] = b"lidar"
        objects[f"control_bundles/{inputs_id}/lidar/hdmap_rangemap.tar"] = b"hdmap"
    objects[finetuning_mapping_key(FLYTE, BATCH)] = ("\n".join(mapping_lines) + "\n").encode()
    return objects


def _request(tmp_path: Path, *, resize_mode: str = "center_crop") -> BuildRequest:
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    return BuildRequest(
        training_run_id=RUN_ID,
        flyte_job_id=FLYTE,
        conditioning_batch_id=BATCH,
        caption_version=CAPTION_VERSION,
        input_bucket=BUCKET,
        output_bucket=BUCKET,
        output_prefix=f"finetuning_jobs/{RUN_ID}",
        tokenizer_dir=tokenizer,
        work_dir=tmp_path / "dataset",
        resize_mode=resize_mode,
    )


def _video_info(fps: float = 10.0, height: int = 720, only: str | None = None):
    def read(path: Path) -> VideoInfo:
        if only is None or only in str(path):
            return VideoInfo(fps=fps, height=height)
        return VideoInfo(fps=10.0, height=720)

    return read


def _build(
    tmp_path: Path,
    client: FakeClient,
    auto_bundle: FakeAutoBundle | None = None,
    video_info=None,
    resize_mode: str = "center_crop",
):
    return build_training_bundle(
        _request(tmp_path, resize_mode=resize_mode),
        client_factory=lambda: client,
        auto_bundle=auto_bundle or FakeAutoBundle(),
        video_info=video_info or _video_info(),
        max_workers=4,
    )


def test_mapping_helpers() -> None:
    assert finetuning_mapping_key("f", "b") == "finetuning_datasets/f/b.txt"
    entries = load_finetuning_mapping("# comment\n\nseg h b1\nseg h b2\n")
    assert entries == [FinetuningMappingEntry("seg", "h", "b1"), FinetuningMappingEntry("seg", "h", "b2")]
    with pytest.raises(ValueError, match="expected 3 fields"):
        load_finetuning_mapping("seg h\n")


def test_group_segments_needs_two_bundles_per_segment() -> None:
    entries = load_finetuning_mapping("a h 1\na h 2\nb h 3\n")
    with pytest.raises(ValueError, match="1 bundles for segment b"):
        group_segments(entries)
    assert group_segments(entries[:2]) == [("a", ["1", "2"])]


def test_build_writes_index_captions_contract_and_uploads(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    auto_bundle = FakeAutoBundle()
    result = _build(tmp_path, client, auto_bundle)

    assert not result.reused
    assert auto_bundle.calls == 1
    inputs = tmp_path / "dataset" / "inputs"
    rows = [json.loads(line) for line in (inputs / "index.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == list(SEGMENTS)
    assert rows[0]["stratum"] == "720"
    assert rows[0]["assets"]["video_camera_rear_tele_30fov"] == "segments/seg-a/rgb/camera_rear_tele_30fov.mp4"
    assert rows[0]["assets"]["wsm_camera_front_tele_30fov"] == "segments/seg-a/wsm/camera_front_tele_30fov.mp4"
    assert rows[0]["assets"]["lidar/hdmap_rangemap"] == "segments/seg-a/lidar/hdmap_rangemap.tar"
    assert len(rows[0]["assets"]) == 7 * 3 + 2

    # RGB is the stored file for that SDS camera; the WSM is matched by sensor_name.
    assert (inputs / "segments/seg-a/rgb/camera_rear_tele_30fov.mp4").read_bytes() == b"rgb seg-a REAR_CENTER"
    assert (inputs / "segments/seg-b/wsm/camera_front_tele_30fov.mp4").read_bytes() == b"wsm seg-b 6"

    caption_bytes = (inputs / "segments/seg-a/captions/camera_cross_left_120fov.json").read_bytes()
    caption_bytes.decode("ascii")  # ensure_ascii: no non-ASCII bytes
    caption = json.loads(caption_bytes)
    assert caption == {
        "caption_structured": {
            "chunk_0_297": {"caption": "A car drives \u2014 slowly.", "start_frame": 0, "end_frame": 297}
        }
    }

    contract = json.loads((result.bundle_dir / "contract.json").read_text())
    assert contract == {
        "finetuning_run_id": RUN_ID,
        "flyte_job_id": FLYTE,
        "conditioning_batch_id": BATCH,
        "caption_version": CAPTION_VERSION,
        "camera_fps": 10,
        "lidar_fps": 10,
        "frames_per_clip": 297,
        "source": "sds",
        "camera_keys": list(CAMERA_KEYS),
        "sample_count": 2,
        "resize_mode": "center_crop",
    }
    assert sorted(client.uploads) == [
        f"finetuning_jobs/{RUN_ID}/bundle/{name}"
        for name in ("contract.json", "index.jsonl", "manifest.json", "samples.json")
    ]

    linked = (
        result.bundle_dir
        / json.loads((result.bundle_dir / "samples.json").read_text())[0]["assets"]["lidar/lidar_rangemap"]["path"]
    )
    assert linked.stat().st_ino == (inputs / "segments/seg-a/lidar/lidar_rangemap.tar").stat().st_ino


def test_second_run_reuses_bundle(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    _build(tmp_path, client)
    first_downloads = len(client.downloads)

    auto_bundle = FakeAutoBundle()
    result = _build(tmp_path, client, auto_bundle)

    assert result.reused
    assert auto_bundle.calls == 0
    # Only the mapping file and the 4 manifests are read again.
    assert len(client.downloads) - first_downloads == 1 + 2 * len(SEGMENTS)


def test_incomplete_bundle_is_deleted_and_rebuilt(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    result = _build(tmp_path, client)
    (result.bundle_dir / "contract.json").unlink()
    (tmp_path / "dataset" / "inputs" / "stale.txt").write_text("x")

    auto_bundle = FakeAutoBundle()
    result = _build(tmp_path, client, auto_bundle)

    assert not result.reused
    assert auto_bundle.calls == 1
    assert not (tmp_path / "dataset" / "inputs" / "stale.txt").exists()


def test_changed_contract_rebuilds(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    result = _build(tmp_path, client)
    contract = json.loads((result.bundle_dir / "contract.json").read_text())
    contract["caption_version"] = "older"
    (result.bundle_dir / "contract.json").write_text(json.dumps(contract))

    auto_bundle = FakeAutoBundle()
    assert not _build(tmp_path, client, auto_bundle).reused
    assert auto_bundle.calls == 1


def _expect_check(check: str, segment_id: str, tmp_path: Path, client: FakeClient, **kwargs) -> None:
    with pytest.raises(BundleCheckError) as info:
        _build(tmp_path, client, **kwargs)
    assert info.value.check == check
    assert info.value.segment_id == segment_id


def test_missing_file_stops_the_build(tmp_path: Path) -> None:
    objects = _bucket()
    del objects[f"captions/sds/seg-b/REAR_LEFT/{CAPTION_VERSION}.json"]
    _expect_check("files_present", "seg-b", tmp_path, FakeClient(objects))


def test_missing_tar_in_manifest_stops_the_build(tmp_path: Path) -> None:
    objects = _bucket()
    manifest = _inputs_manifest("seg-a-inputs")
    del manifest["lidar"]["files"]["hdmap_rangemap"]
    objects["control_bundles/seg-a-inputs/manifest.json"] = json.dumps(manifest).encode()
    _expect_check("files_present", "seg-a", tmp_path, FakeClient(objects))


def test_empty_caption_stops_the_build(tmp_path: Path) -> None:
    _expect_check("captions_present", "seg-a", tmp_path, FakeClient(_bucket(caption_text="  ")))


def test_caption_camera_must_match_folder(tmp_path: Path) -> None:
    objects = _bucket()
    key = f"captions/sds/seg-b/FRONT_RIGHT/{CAPTION_VERSION}.json"
    caption = json.loads(objects[key])
    caption["camera"] = "FRONT_CENTER"
    objects[key] = json.dumps(caption).encode()
    _expect_check("caption_camera_matches", "seg-b", tmp_path, FakeClient(objects))


def test_mp4_rate_must_match_contract(tmp_path: Path) -> None:
    _expect_check(
        "mp4_rate", "seg-a", tmp_path, FakeClient(_bucket()), video_info=_video_info(fps=30.0, only="seg-a/wsm")
    )


def test_rgb_height_must_be_a_stratum(tmp_path: Path) -> None:
    _expect_check(
        "stratum", "seg-b", tmp_path, FakeClient(_bucket()), video_info=_video_info(height=1080, only="seg-b/rgb")
    )


def test_rates_must_match_across_segments(tmp_path: Path) -> None:
    objects = _bucket()
    objects["control_bundles/seg-b-inputs/manifest.json"] = json.dumps(
        _inputs_manifest("seg-b-inputs", fps=30)
    ).encode()
    _expect_check("same_rates_in_dataset", "seg-b", tmp_path, FakeClient(objects))


def test_mixed_frame_counts_keep_each_caption_on_its_clip(tmp_path: Path) -> None:
    objects = _bucket()
    short_manifest_keys = [f"control_bundles/seg-b-{bundle_type}/manifest.json" for bundle_type in ("wsm", "inputs")]
    for manifest_key in short_manifest_keys:
        manifest = json.loads(objects[manifest_key])
        manifest["frame_count"] = 77
        objects[manifest_key] = json.dumps(manifest).encode()
    client = FakeClient(objects)
    auto_bundle = FakeAutoBundle()

    result = _build(tmp_path, client, auto_bundle)

    assert result.contract["frames_per_clip"] is None
    assert result.contract["frames_by_segment"] == {"seg-a": 297, "seg-b": 77}
    inputs = tmp_path / "dataset" / "inputs"
    for segment_id, frames in result.contract["frames_by_segment"].items():
        captions = list((inputs / "segments" / segment_id / "captions").glob("*.json"))
        assert len(captions) == len(CAMERAS)
        for caption in captions:
            chunks = json.loads(caption.read_bytes())["caption_structured"]
            assert list(chunks) == [f"chunk_0_{frames}"]
            assert chunks[f"chunk_0_{frames}"]["end_frame"] == frames
    assert _build(tmp_path, client, auto_bundle).reused

    for manifest_key in short_manifest_keys:
        manifest = json.loads(objects[manifest_key])
        manifest["frame_count"] = 73
        objects[manifest_key] = json.dumps(manifest).encode()
    assert not _build(tmp_path, client, auto_bundle).reused


@pytest.mark.parametrize("frame_count", [None, 0, True, 77.5])
def test_manifest_frame_count_must_be_a_positive_integer(tmp_path: Path, frame_count: object) -> None:
    objects = _bucket()
    manifest = _inputs_manifest("seg-b-inputs")
    manifest["frame_count"] = frame_count
    objects["control_bundles/seg-b-inputs/manifest.json"] = json.dumps(manifest).encode()
    _expect_check("frame_count", "seg-b", tmp_path, FakeClient(objects))


def test_bundle_manifest_lidar_fps_must_match_contract(tmp_path: Path) -> None:
    _expect_check("manifest_lidar_fps", "", tmp_path, FakeClient(_bucket()), auto_bundle=FakeAutoBundle(lidar_fps=30.0))
    # Nothing is uploaded and no contract is written, so a retry rebuilds.
    assert not (tmp_path / "dataset" / "bundle" / "contract.json").exists()


def test_bundles_must_be_one_wsm_and_one_training_inputs(tmp_path: Path) -> None:
    objects = _bucket()
    objects["control_bundles/seg-a-inputs/manifest.json"] = json.dumps(_wsm_manifest("seg-a-inputs")).encode()
    with pytest.raises(ValueError, match="want one SDS_COSMOS3 and one SDS_COSMOS3_TRAINING_INPUTS"):
        _build(tmp_path, FakeClient(objects))


def test_recipe_lidar_fps() -> None:
    check_recipe_lidar_fps(10.0, {"lidar_fps": 10})
    with pytest.raises(BundleCheckError, match="check recipe_lidar_fps failed"):
        check_recipe_lidar_fps(30.0, {"lidar_fps": 10})


def test_reuse_does_not_modify_linked_inputs(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    result = _build(tmp_path, client)
    caption = tmp_path / "dataset/inputs/segments/seg-a/captions/camera_front_wide_120fov.json"
    before = caption.stat().st_mtime_ns
    assert _build(tmp_path, client).reused
    assert caption.stat().st_mtime_ns == before
    shutil.rmtree(result.bundle_dir)


@pytest.mark.parametrize(
    ("include_transforms", "transforms"),
    [
        (False, None),
        (True, {}),
        (True, {"480": {"lidar_fps": 10.0}}),
        (True, {"480": {"lidar_fps": 10.0}, "720": "invalid"}),
    ],
)
def test_bundle_manifest_missing_or_invalid_transforms_stops_the_build(
    tmp_path: Path, include_transforms: bool, transforms: dict | None
) -> None:
    _expect_check(
        "manifest_lidar_fps",
        "",
        tmp_path,
        FakeClient(_bucket()),
        auto_bundle=FakeAutoBundle(transforms=transforms, include_transforms=include_transforms),
    )
    assert not (tmp_path / "dataset" / "bundle" / "contract.json").exists()


@pytest.mark.parametrize("payload", ["{truncated", "[]"])
def test_corrupt_contract_triggers_rebuild(tmp_path: Path, payload: str) -> None:
    client = FakeClient(_bucket())
    result = _build(tmp_path, client)
    (result.bundle_dir / "contract.json").write_text(payload, encoding="utf-8")
    (tmp_path / "dataset" / "inputs" / "stale.txt").write_text("x", encoding="utf-8")

    auto_bundle = FakeAutoBundle()
    rebuilt = _build(tmp_path, client, auto_bundle)

    assert not rebuilt.reused
    assert auto_bundle.calls == 1
    assert not (tmp_path / "dataset" / "inputs" / "stale.txt").exists()
    assert json.loads((rebuilt.bundle_dir / "contract.json").read_text(encoding="utf-8")) == rebuilt.contract


def test_make_plain_client_uses_dedicated_session(monkeypatch: pytest.MonkeyPatch) -> None:
    import boto3

    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://oci.example")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-phoenix-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-key")

    sessions_created = 0
    client_calls: list[tuple[tuple, dict]] = []

    class FakeSession:
        def __init__(self) -> None:
            nonlocal sessions_created
            sessions_created += 1

        def client(self, *args, **kwargs):
            client_calls.append((args, kwargs))
            return object()

    def fail_default_client(*args, **kwargs):
        raise AssertionError("make_plain_client must not use the shared default boto3 session")

    monkeypatch.setattr(boto3, "client", fail_default_client)
    monkeypatch.setattr(boto3.session, "Session", FakeSession)

    first = make_plain_client()
    second = make_plain_client()

    assert first is not second
    assert sessions_created == 2
    assert len(client_calls) == 2
    assert client_calls[0] == (
        ("s3",),
        {
            "endpoint_url": "https://oci.example",
            "region_name": "us-phoenix-1",
            "aws_access_key_id": "access-key",
            "aws_secret_access_key": "secret-key",
            "config": OCI_BOTO_CONFIG,
        },
    )


def test_client_pool_serializes_factory_calls() -> None:
    active = 0
    max_active = 0
    created = 0
    counter_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def factory():
        nonlocal active, max_active, created
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
            created += 1
        time.sleep(0.02)
        with counter_lock:
            active -= 1
        return object()

    pool = _ClientPool(factory)

    def worker(_index: int) -> tuple[object, object]:
        barrier.wait()
        first = pool.get()
        second = pool.get()
        return first, second

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(worker, range(4)))

    assert max_active == 1
    assert created == 4
    for first, second in results:
        assert first is second


def test_bundle_manifest_allows_single_stratum_matching_samples(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    result = _build(tmp_path, client, auto_bundle=FakeAutoBundle(transforms={"720": {"lidar_fps": 10.0}}))
    assert not result.reused
    assert _build(tmp_path, client, auto_bundle=FakeAutoBundle(transforms={"720": {"lidar_fps": 10.0}})).reused


def test_direct_resize_mode_propagates_and_invalidates_cached_center_crop_bundle(tmp_path: Path) -> None:
    client = FakeClient(_bucket())
    first = _build(tmp_path, client, resize_mode="center_crop")
    assert first.contract["resize_mode"] == "center_crop"

    auto_bundle = FakeAutoBundle()
    rebuilt = _build(tmp_path, client, auto_bundle=auto_bundle, resize_mode="direct_resize")
    assert not rebuilt.reused
    assert auto_bundle.resize_modes == ["direct_resize"]
    assert rebuilt.contract["resize_mode"] == "direct_resize"
    manifest = json.loads((rebuilt.bundle_dir / "manifest.json").read_text())
    assert manifest["transforms"]["720"]["resize_mode"] == "direct_resize"

    reused = _build(tmp_path, client, auto_bundle=FakeAutoBundle(), resize_mode="direct_resize")
    assert reused.reused


def test_bundle_manifest_resize_mode_must_match_contract(tmp_path: Path) -> None:
    _expect_check(
        "manifest_resize_mode",
        "",
        tmp_path,
        FakeClient(_bucket()),
        auto_bundle=FakeAutoBundle(resize_mode_override="center_crop"),
        resize_mode="direct_resize",
    )
    assert not (tmp_path / "dataset" / "bundle" / "contract.json").exists()


def test_invalid_resize_mode_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported resize_mode"):
        _build(tmp_path, FakeClient(_bucket()), resize_mode="letterbox")


def test_run_auto_bundle_passes_resize_mode_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []

    def fake_run(cmd: list[str], *, check: bool) -> None:
        assert check is True
        captured.append(cmd)

    monkeypatch.setattr("wfm_post_training_cosmos3.build_bundle.subprocess.run", fake_run)
    run_auto_bundle(tmp_path / "index.jsonl", tmp_path / "tok", tmp_path / "bundle", ["cam_a"], "direct_resize")
    assert len(captured) == 1
    assert "--hardlink" in captured[0]
    assert captured[0][-2:] == ["--resize-mode", "direct_resize"]
