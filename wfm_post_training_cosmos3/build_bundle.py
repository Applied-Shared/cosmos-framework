# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Build the Cosmos 3 Transfer-Auto training bundle for one post-training run.

Runs on the training worker before training starts. Inputs are the WFM
conditioning batch's mapping file and the per-segment artifacts it names:

- ``finetuning_datasets/<flyte_job_id>/<conditioning_batch_id>.txt``: two lines
  per segment, the WSM bundle (``SDS_COSMOS3``) and then the training-inputs
  bundle (``SDS_COSMOS3_TRAINING_INPUTS``).
- ``control_bundles/<id>/manifest.json`` of both bundles, the 7 WSM control mp4
  and the 2 LiDAR range-map tars they list.
- ``rgb/sds/<segment_id>/<SDS camera>.mp4``: RGB, used as stored (not cut, not
  re-encoded).
- ``captions/sds/<segment_id>/<SDS camera>/<caption_version>.json``.

The builder downloads them into ``<work_dir>/inputs/``, writes the per-camera
caption files and ``index.jsonl``, runs NVIDIA's ``auto_bundle`` with
``--hardlink`` into ``<work_dir>/bundle/``, checks the result, writes
``contract.json`` and uploads the small metadata files to
``<output_prefix>/bundle/``.

Any missing file or failed check stops the build. The builder never skips a
segment, so the run's ``control_bundle_ids`` is exactly the data it trains on.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wfm_post_training_cosmos3.camera_names import CAMERA_KEYS, CAMERAS
from wfm_post_training_cosmos3.oci_helpers import download_file, make_plain_client, upload_file

logger = logging.getLogger(__name__)

FINETUNING_DATASETS_PREFIX = "finetuning_datasets"
CONTROL_BUNDLE_PREFIX = "control_bundles"
RGB_PREFIX = "rgb/sds"
CAPTIONS_PREFIX = "captions/sds"

WSM_SOURCE_WORKFLOW = "SDS_COSMOS3"
TRAINING_INPUTS_SOURCE_WORKFLOW = "SDS_COSMOS3_TRAINING_INPUTS"
SOURCE = "sds"

AUTO_BUNDLE_MODULE = "cosmos_framework.data.generator.local_simulation.auto_bundle"
# auto_bundle accepts these resolution groups only.
STRATA = ("480", "720")
RESIZE_MODES = ("center_crop", "direct_resize")
DEFAULT_RESIZE_MODE = "center_crop"
# Relative tolerance for the frame rate stored in an mp4.
MP4_RATE_TOLERANCE = 0.01

INDEX_FILE = "index.jsonl"
CONTRACT_FILE = "contract.json"
BUNDLE_METADATA_FILES = ("manifest.json", "samples.json")


class BundleCheckError(RuntimeError):
    """A check failed. The message names the check and the segment."""

    def __init__(self, check: str, segment_id: str, reason: str) -> None:
        self.check = check
        self.segment_id = segment_id
        where = f" for segment {segment_id}" if segment_id else ""
        super().__init__(f"check {check} failed{where}: {reason}")


# --- Mapping file (ported from Cosmos 2.5 wfm_post_training/dataset_materializer.py) ---


@dataclass(frozen=True)
class FinetuningMappingEntry:
    segment_id: str
    annotation_hash: str
    control_bundle_id: str


def parse_finetuning_mapping_line(line: str, line_num: int) -> FinetuningMappingEntry | None:
    """Parse one mapping file line; return None for blank lines and comments."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split()
    if len(parts) != 3:
        raise ValueError(
            f"mapping line {line_num}: expected 3 fields "
            f"(segment_id annotation_hash control_bundle_id), got {len(parts)}"
        )
    return FinetuningMappingEntry(segment_id=parts[0], annotation_hash=parts[1], control_bundle_id=parts[2])


def load_finetuning_mapping(mapping_text: str) -> list[FinetuningMappingEntry]:
    """Parse a full mapping file into entries."""
    entries: list[FinetuningMappingEntry] = []
    for line_num, line in enumerate(mapping_text.splitlines(), start=1):
        entry = parse_finetuning_mapping_line(line, line_num)
        if entry is not None:
            entries.append(entry)
    return entries


def finetuning_mapping_key(flyte_job_id: str, conditioning_batch_id: str) -> str:
    """Return the OCI key of a conditioning batch's mapping file."""
    return f"{FINETUNING_DATASETS_PREFIX}/{flyte_job_id}/{conditioning_batch_id}.txt"


# --- Inputs ---


@dataclass(frozen=True)
class BuildRequest:
    """One run's bundle build. The fields are the 2.5 workload config keys."""

    training_run_id: str
    flyte_job_id: str
    conditioning_batch_id: str
    caption_version: str
    input_bucket: str
    output_bucket: str
    output_prefix: str
    # Local text-tokenizer folder; auto_bundle copies it into the bundle.
    tokenizer_dir: Path
    # Holds inputs/ and bundle/. Both must be on one filesystem (hard links).
    work_dir: Path
    # Spatial resize rule passed to auto_bundle (--resize-mode).
    resize_mode: str = DEFAULT_RESIZE_MODE


def validate_resize_mode(resize_mode: Any) -> str:
    """Validate a multiview spatial resize mode name."""
    if not isinstance(resize_mode, str) or resize_mode not in RESIZE_MODES:
        raise ValueError(f"Unsupported resize_mode={resize_mode!r}; expected one of {list(RESIZE_MODES)}")
    return resize_mode


@dataclass(frozen=True)
class SegmentBundles:
    segment_id: str
    wsm_bundle_id: str
    wsm_manifest: dict[str, Any]
    training_inputs_bundle_id: str
    training_inputs_manifest: dict[str, Any]


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    height: int


@dataclass(frozen=True)
class BuildResult:
    bundle_dir: Path
    contract: dict[str, Any]
    reused: bool


def read_video_info(path: Path) -> VideoInfo:
    """Return the frame rate and height stored in an mp4.

    Reads the container's average frame rate, the value the training loader
    gets from torchcodec ``metadata.average_fps``.
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate is None:
            raise ValueError(f"{path} has no average frame rate")
        return VideoInfo(fps=float(stream.average_rate), height=int(stream.height))


def run_auto_bundle(
    index: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    camera_keys: list[str],
    resize_mode: str = DEFAULT_RESIZE_MODE,
) -> None:
    """Run NVIDIA's auto_bundle with --hardlink."""
    resize_mode = validate_resize_mode(resize_mode)
    cmd = [
        sys.executable,
        "-m",
        AUTO_BUNDLE_MODULE,
        "--index",
        str(index),
        "--tokenizer",
        str(tokenizer_dir),
        "--output",
        str(output_dir),
        "--camera-keys",
        *camera_keys,
        "--hardlink",
        "--resize-mode",
        resize_mode,
    ]
    logger.info("Running %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def group_segments(entries: list[FinetuningMappingEntry]) -> list[tuple[str, list[str]]]:
    """Group mapping lines by segment, in file order. Each segment needs exactly two bundles."""
    order: list[str] = []
    bundles: dict[str, list[str]] = {}
    for entry in entries:
        if entry.segment_id not in bundles:
            order.append(entry.segment_id)
            bundles[entry.segment_id] = []
        bundles[entry.segment_id].append(entry.control_bundle_id)
    if not order:
        raise ValueError("mapping file lists no segments")
    for segment_id in order:
        if len(bundles[segment_id]) != 2:
            raise ValueError(
                f"mapping file has {len(bundles[segment_id])} bundles for segment {segment_id}; "
                "a Transfer-Auto batch has exactly two (WSM, training inputs)"
            )
    return [(segment_id, bundles[segment_id]) for segment_id in order]


def classify_bundles(segment_id: str, bundle_ids: list[str], manifests: dict[str, dict[str, Any]]) -> SegmentBundles:
    """Tell the WSM bundle from the training-inputs bundle by source_workflow."""
    by_workflow: dict[str, str] = {}
    for bundle_id in bundle_ids:
        by_workflow[manifests[bundle_id].get("source_workflow", "")] = bundle_id
    if set(by_workflow) != {WSM_SOURCE_WORKFLOW, TRAINING_INPUTS_SOURCE_WORKFLOW}:
        raise ValueError(
            f"segment {segment_id}: bundles {bundle_ids} have source_workflow "
            f"{sorted(by_workflow)}; want one {WSM_SOURCE_WORKFLOW} and one {TRAINING_INPUTS_SOURCE_WORKFLOW}"
        )
    wsm_id = by_workflow[WSM_SOURCE_WORKFLOW]
    inputs_id = by_workflow[TRAINING_INPUTS_SOURCE_WORKFLOW]
    return SegmentBundles(
        segment_id=segment_id,
        wsm_bundle_id=wsm_id,
        wsm_manifest=manifests[wsm_id],
        training_inputs_bundle_id=inputs_id,
        training_inputs_manifest=manifests[inputs_id],
    )


def build_contract(request: BuildRequest, segments: list[SegmentBundles]) -> dict[str, Any]:
    """Build contract.json from the training-inputs manifests.

    Finalize already checked that every segment has the same rates; a
    difference here means the mapping file was changed after finalize.
    """
    resize_mode = validate_resize_mode(request.resize_mode)
    rates = None
    frames_by_segment: dict[str, int] = {}
    for segment in segments:
        manifest = segment.training_inputs_manifest
        lidar = manifest.get("lidar") or {}
        segment_rates = (manifest.get("fps"), lidar.get("fps"))
        if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in segment_rates):
            raise BundleCheckError(
                "same_rates_in_dataset",
                segment.segment_id,
                f"training-inputs manifest has fps, lidar.fps = {segment_rates}",
            )
        if rates is None:
            rates = segment_rates
        elif segment_rates != rates:
            raise BundleCheckError(
                "same_rates_in_dataset",
                segment.segment_id,
                f"fps, lidar.fps = {segment_rates}; first segment has {rates}",
            )
        frames = manifest.get("frame_count")
        if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
            raise BundleCheckError("frame_count", segment.segment_id, f"expected a positive integer, got {frames!r}")
        frames_by_segment[segment.segment_id] = frames
    assert rates is not None
    camera_fps, lidar_fps = rates
    frame_counts = set(frames_by_segment.values())
    contract = {
        "finetuning_run_id": request.training_run_id,
        "flyte_job_id": request.flyte_job_id,
        "conditioning_batch_id": request.conditioning_batch_id,
        "caption_version": request.caption_version,
        "camera_fps": camera_fps,
        "lidar_fps": lidar_fps,
        "frames_per_clip": next(iter(frame_counts)) if len(frame_counts) == 1 else None,
        "source": SOURCE,
        "camera_keys": list(CAMERA_KEYS),
        "sample_count": len(segments),
        "resize_mode": resize_mode,
    }
    if len(frame_counts) > 1:
        contract["frames_by_segment"] = frames_by_segment
    return contract


# --- Local layout (paths relative to inputs/, as written in index.jsonl) ---


def _segment_dir(segment_id: str) -> str:
    return f"segments/{segment_id}"


def rgb_path(segment_id: str, camera_key: str) -> str:
    return f"{_segment_dir(segment_id)}/rgb/{camera_key}.mp4"


def wsm_path(segment_id: str, camera_key: str) -> str:
    return f"{_segment_dir(segment_id)}/wsm/{camera_key}.mp4"


def caption_path(segment_id: str, camera_key: str) -> str:
    return f"{_segment_dir(segment_id)}/captions/{camera_key}.json"


def raw_caption_path(segment_id: str, sds_camera: str) -> str:
    return f"{_segment_dir(segment_id)}/captions_raw/{sds_camera}.json"


def lidar_path(segment_id: str, name: str) -> str:
    return f"{_segment_dir(segment_id)}/lidar/{name}.tar"


def wsm_keys_by_camera(segment: SegmentBundles) -> dict[str, str]:
    """Return Cosmos camera key -> OCI key of the WSM control mp4."""
    cameras = (segment.wsm_manifest.get("files") or {}).get("cameras") or {}
    result: dict[str, str] = {}
    for entry in cameras.values():
        sensor_name = entry.get("sensor_name")
        wsm = entry.get("wsm")
        if sensor_name and wsm:
            result[sensor_name] = f"{CONTROL_BUNDLE_PREFIX}/{segment.wsm_bundle_id}/{wsm}"
    return result


def download_plan(segment: SegmentBundles, caption_version: str) -> list[tuple[str, str]]:
    """Return (OCI key, path relative to inputs/) for every file of one segment."""
    seg = segment.segment_id
    wsm_keys = wsm_keys_by_camera(segment)
    plan: list[tuple[str, str]] = []
    for camera_key, sds_camera in CAMERAS:
        plan.append((f"{RGB_PREFIX}/{seg}/{sds_camera}.mp4", rgb_path(seg, camera_key)))
        wsm_key = wsm_keys.get(camera_key)
        if wsm_key is None:
            raise BundleCheckError(
                "files_present", seg, f"WSM bundle {segment.wsm_bundle_id} manifest lists no control for {camera_key}"
            )
        plan.append((wsm_key, wsm_path(seg, camera_key)))
        plan.append((f"{CAPTIONS_PREFIX}/{seg}/{sds_camera}/{caption_version}.json", raw_caption_path(seg, sds_camera)))
    lidar_files = (segment.training_inputs_manifest.get("lidar") or {}).get("files") or {}
    for name in ("lidar_rangemap", "hdmap_rangemap"):
        relative = lidar_files.get(name)
        if not relative:
            raise BundleCheckError(
                "files_present",
                seg,
                f"training-inputs bundle {segment.training_inputs_bundle_id} manifest lists no {name}",
            )
        plan.append((f"{CONTROL_BUNDLE_PREFIX}/{segment.training_inputs_bundle_id}/{relative}", lidar_path(seg, name)))
    return plan


def wrap_caption(raw_path: Path, segment_id: str, sds_camera: str, frames: int) -> str:
    """Return one SDS caption wrapped in NVIDIA's caption_structured form.

    The ``caption`` string is copied as is. ``json.dumps`` keeps
    ``ensure_ascii=True``, so the file is ASCII and no reader depends on the
    locale.
    """
    try:
        data = json.loads(raw_path.read_bytes())
    except json.JSONDecodeError as exc:
        raise BundleCheckError("captions_present", segment_id, f"{sds_camera} caption is not JSON: {exc}") from exc
    caption = data.get("caption") if isinstance(data, dict) else None
    if not isinstance(caption, str) or not caption.strip():
        raise BundleCheckError("captions_present", segment_id, f"{sds_camera} caption is empty")
    if data.get("camera") != sds_camera:
        raise BundleCheckError(
            "caption_camera_matches",
            segment_id,
            f"caption in folder {sds_camera} has camera {data.get('camera')!r}",
        )
    wrapped = {
        "caption_structured": {
            f"chunk_0_{frames}": {"caption": caption, "start_frame": 0, "end_frame": frames},
        }
    }
    return json.dumps(wrapped)


def check_videos(
    inputs_dir: Path,
    segment_id: str,
    camera_fps: int,
    video_info: Callable[[Path], VideoInfo],
) -> str:
    """Check the stored rate of every RGB and WSM mp4; return the segment's stratum.

    The stratum (resolution group) is the RGB height, which must be the same
    for all cameras and one of the groups auto_bundle accepts.
    """
    heights = set()
    for camera_key, _ in CAMERAS:
        for kind, relative in (("RGB", rgb_path(segment_id, camera_key)), ("WSM", wsm_path(segment_id, camera_key))):
            info = video_info(inputs_dir / relative)
            if abs(info.fps - camera_fps) > MP4_RATE_TOLERANCE * camera_fps:
                raise BundleCheckError(
                    "mp4_rate",
                    segment_id,
                    f"{kind} {camera_key} stores {info.fps} fps; contract camera_fps is {camera_fps}",
                )
            if kind == "RGB":
                heights.add(info.height)
    if len(heights) != 1 or str(next(iter(heights))) not in STRATA:
        raise BundleCheckError(
            "stratum", segment_id, f"RGB heights {sorted(heights)}; want one height in {list(STRATA)}"
        )
    return str(heights.pop())


def index_row(segment_id: str, stratum: str) -> dict[str, Any]:
    assets: dict[str, str] = {}
    for camera_key, _ in CAMERAS:
        assets[f"video_{camera_key}"] = rgb_path(segment_id, camera_key)
        assets[f"wsm_{camera_key}"] = wsm_path(segment_id, camera_key)
        assets[f"caption_{camera_key}"] = caption_path(segment_id, camera_key)
    assets["lidar/lidar_rangemap"] = lidar_path(segment_id, "lidar_rangemap")
    assets["lidar/hdmap_rangemap"] = lidar_path(segment_id, "hdmap_rangemap")
    return {"id": segment_id, "stratum": stratum, "assets": assets}


def prepare_inputs(
    inputs_dir: Path,
    segments: list[SegmentBundles],
    contract: dict[str, Any],
    video_info: Callable[[Path], VideoInfo],
    *,
    write: bool,
) -> set[str]:
    """Check the downloaded files, then write the caption files and index.jsonl.

    With ``write=False`` (reusing a bundle) nothing is written: the files in
    inputs/ are hard-linked into the bundle and must not change. The existing
    caption files and index.jsonl must equal what this run would write.
    """
    outputs: dict[Path, str] = {}
    rows = []
    for segment in segments:
        seg = segment.segment_id
        frames = segment.training_inputs_manifest["frame_count"]
        for camera_key, sds_camera in CAMERAS:
            outputs[inputs_dir / caption_path(seg, camera_key)] = wrap_caption(
                inputs_dir / raw_caption_path(seg, sds_camera), seg, sds_camera, frames
            )
        stratum = check_videos(inputs_dir, seg, contract["camera_fps"], video_info)
        rows.append(index_row(seg, stratum))
    outputs[inputs_dir / INDEX_FILE] = "".join(json.dumps(row) + "\n" for row in rows)
    for path, text in outputs.items():
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="ascii")
        elif not path.is_file() or path.read_text(encoding="ascii") != text:
            raise BundleCheckError("bundle_reuse", "", f"{path} differs from what this run would write")
    return {row["stratum"] for row in rows}


def check_bundle_manifest(bundle_dir: Path, contract: dict[str, Any], expected_strata: set[str] | None = None) -> None:
    """Check the manifest.json that auto_bundle wrote."""
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("sample_count") != contract["sample_count"]:
        raise BundleCheckError(
            "bundle_complete",
            "",
            f"manifest complete={manifest.get('complete')} sample_count={manifest.get('sample_count')}; "
            f"want complete=true sample_count={contract['sample_count']}",
        )
    transforms_by_stratum = manifest.get("transforms")
    if not isinstance(transforms_by_stratum, dict) or not transforms_by_stratum:
        raise BundleCheckError(
            "manifest_lidar_fps",
            "",
            f"bundle manifest has missing or empty transforms ({transforms_by_stratum!r}); "
            f"contract lidar_fps is {contract['lidar_fps']}",
        )
    if expected_strata:
        missing_strata = sorted(expected_strata - set(transforms_by_stratum))
        if missing_strata:
            raise BundleCheckError(
                "manifest_lidar_fps",
                "",
                f"bundle manifest transforms is missing strata {missing_strata}; "
                f"want {sorted(expected_strata)} with lidar_fps={contract['lidar_fps']}",
            )
    for stratum, transforms in transforms_by_stratum.items():
        if not isinstance(transforms, dict):
            raise BundleCheckError(
                "manifest_lidar_fps",
                "",
                f"bundle manifest transforms[{stratum}] is {type(transforms).__name__}; expected dict",
            )
        lidar_fps = transforms.get("lidar_fps")
        if isinstance(lidar_fps, bool) or lidar_fps != contract["lidar_fps"]:
            raise BundleCheckError(
                "manifest_lidar_fps",
                "",
                f"bundle manifest transforms[{stratum}].lidar_fps is {lidar_fps}; contract lidar_fps is "
                f"{contract['lidar_fps']}",
            )
        expected_resize_mode = contract.get("resize_mode", DEFAULT_RESIZE_MODE)
        actual_resize_mode = transforms.get("resize_mode", DEFAULT_RESIZE_MODE)
        if actual_resize_mode != expected_resize_mode:
            raise BundleCheckError(
                "manifest_resize_mode",
                "",
                f"bundle manifest transforms[{stratum}].resize_mode is {actual_resize_mode!r}; "
                f"contract resize_mode is {expected_resize_mode!r}",
            )


def check_recipe_lidar_fps(recipe_lidar_fps: float, contract: dict[str, Any]) -> None:
    """Check the training recipe's lidar_fps. The training entrypoint calls this."""
    if recipe_lidar_fps != contract["lidar_fps"]:
        raise BundleCheckError(
            "recipe_lidar_fps",
            "",
            f"recipe lidar_fps is {recipe_lidar_fps}; contract lidar_fps is {contract['lidar_fps']}",
        )


def read_contract(bundle_dir: Path) -> dict[str, Any] | None:
    path = bundle_dir / CONTRACT_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable contract at %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("Ignoring non-object contract at %s", path)
        return None
    return data


def write_contract(bundle_dir: Path, contract: dict[str, Any]) -> None:
    payload = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    target = bundle_dir / CONTRACT_FILE
    fd, tmp_name = tempfile.mkstemp(dir=bundle_dir, prefix=f".{CONTRACT_FILE}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Build ---


class _ClientPool:
    """One OCI client per thread; boto3 clients are not thread-safe."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._local = threading.local()
        self._lock = threading.Lock()

    def get(self) -> Any:
        client = getattr(self._local, "client", None)
        if client is None:
            with self._lock:
                client = self._factory()
            self._local.client = client
        return client


def _download_all(clients: _ClientPool, bucket: str, jobs: list[tuple[str, str, Path]], max_workers: int) -> None:
    """Download (segment_id, key, dest) jobs. A missing object fails files_present."""

    def _one(job: tuple[str, str, Path]) -> None:
        segment_id, key, dest = job
        try:
            download_file(clients.get(), bucket, key, dest)
        except Exception as exc:
            raise BundleCheckError("files_present", segment_id, f"s3://{bucket}/{key}: {exc}") from exc

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(_one, jobs))


def _read_manifests(
    clients: _ClientPool, bucket: str, bundle_ids: list[str], manifest_dir: Path, max_workers: int
) -> dict[str, dict[str, Any]]:
    manifest_dir.mkdir(parents=True, exist_ok=True)

    def _one(bundle_id: str) -> tuple[str, dict[str, Any]]:
        dest = manifest_dir / f"{bundle_id}.json"
        download_file(clients.get(), bucket, f"{CONTROL_BUNDLE_PREFIX}/{bundle_id}/manifest.json", dest)
        return bundle_id, json.loads(dest.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return dict(executor.map(_one, bundle_ids))


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def upload_bundle_metadata(client: Any, request: BuildRequest, inputs_dir: Path, bundle_dir: Path) -> None:
    """Upload index.jsonl, contract.json, manifest.json and samples.json to <output_prefix>/bundle/."""
    prefix = f"{request.output_prefix.rstrip('/')}/bundle"
    files = [
        inputs_dir / INDEX_FILE,
        bundle_dir / CONTRACT_FILE,
        *(bundle_dir / name for name in BUNDLE_METADATA_FILES),
    ]
    for path in files:
        key = f"{prefix}/{path.name}"
        logger.info("Uploading %s -> s3://%s/%s", path, request.output_bucket, key)
        upload_file(client, path, request.output_bucket, key)


def build_training_bundle(
    request: BuildRequest,
    *,
    client_factory: Callable[[], Any] = make_plain_client,
    auto_bundle: Callable[[Path, Path, Path, list[str], str], None] = run_auto_bundle,
    video_info: Callable[[Path], VideoInfo] = read_video_info,
    max_workers: int = 16,
    upload_metadata: bool = True,
) -> BuildResult:
    """Build (or reuse) the training bundle and upload its metadata.

    Returns the bundle folder to pass to the training loader.
    """
    clients = _ClientPool(client_factory)
    client = clients.get()
    inputs_dir = request.work_dir / "inputs"
    bundle_dir = request.work_dir / "bundle"
    manifest_dir = request.work_dir / "bundle_manifests"

    mapping_key = finetuning_mapping_key(request.flyte_job_id, request.conditioning_batch_id)
    mapping_path = manifest_dir / "mapping.txt"
    download_file(client, request.input_bucket, mapping_key, mapping_path)
    grouped = group_segments(load_finetuning_mapping(mapping_path.read_text(encoding="utf-8")))
    manifests = _read_manifests(
        clients,
        request.input_bucket,
        [bundle_id for _, bundle_ids in grouped for bundle_id in bundle_ids],
        manifest_dir,
        max_workers,
    )
    segments = [classify_bundles(segment_id, bundle_ids, manifests) for segment_id, bundle_ids in grouped]
    contract = build_contract(request, segments)
    logger.info(
        "Bundle for run %s: %d segments, camera %d fps, LiDAR %d Hz, frame counts=%s, resize_mode=%s",
        request.training_run_id,
        len(segments),
        contract["camera_fps"],
        contract["lidar_fps"],
        sorted({segment.training_inputs_manifest["frame_count"] for segment in segments}),
        contract["resize_mode"],
    )

    # contract.json is written last, so a bundle that has it is complete.
    reused = read_contract(bundle_dir) == contract and (inputs_dir / INDEX_FILE).is_file()
    if reused:
        logger.info("Reusing the bundle at %s from an earlier attempt", bundle_dir)
        strata = prepare_inputs(inputs_dir, segments, contract, video_info, write=False)
    else:
        _remove(inputs_dir)
        _remove(bundle_dir)
        jobs = [
            (segment.segment_id, key, inputs_dir / relative)
            for segment in segments
            for key, relative in download_plan(segment, request.caption_version)
        ]
        logger.info("Downloading %d files into %s", len(jobs), inputs_dir)
        _download_all(clients, request.input_bucket, jobs, max_workers)
        strata = prepare_inputs(inputs_dir, segments, contract, video_info, write=True)
        auto_bundle(
            inputs_dir / INDEX_FILE, request.tokenizer_dir, bundle_dir, list(CAMERA_KEYS), contract["resize_mode"]
        )

    check_bundle_manifest(bundle_dir, contract, expected_strata=strata)
    if not reused:
        write_contract(bundle_dir, contract)
    if upload_metadata:
        upload_bundle_metadata(client, request, inputs_dir, bundle_dir)
    return BuildResult(bundle_dir=bundle_dir, contract=contract, reused=reused)
