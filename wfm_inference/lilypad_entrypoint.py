"""Lilypad entrypoint for Cosmos 3 Transfer WFM inference.

Ported from cosmos-transfer2.5. Key differences from 2.5:

- Inference command is ``python -m cosmos_framework.scripts.inference`` (Nano,
  single GPU) or ``torchrun --nproc-per-node=N -m cosmos_framework.scripts.inference``
  (Super, multi-GPU). Framework is installed from this repo's pyproject.toml.
- ``--checkpoint-path`` is a HuggingFace model ID (``Cosmos3-Nano`` /
  ``Cosmos3-Super``), not a local file path. Weights are resolved through the
  offline HF cache pre-staged in OCI.
- ``--experiment`` no longer exists; ``--parallelism-preset=latency`` and
  ``--no-guardrails`` replace 2.5's ``--disable-guardrails``.
- Recipe overrides are a plain top-level dict merge; the ``camera_conditional_frames``
  key was multiview-specific and is dropped.
"""

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import pairwise
from pathlib import Path

import boto3
import botocore.config
import botocore.exceptions
import ray

logger = logging.getLogger(__name__)

# Lilypad SDK provides an AIStore-cached read-only boto client that
# accelerates cross-region GETs (e.g. Phoenix → Chicago cache). If the SDK
# isn't available (no cp313 wheel published as of 2026-07-20), fall back to
# plain boto3 — correct but slower on the HF-cache preload path.
try:
    from lilypad.public.sdk_py.cached_file_access.boto import (
        get_readonly_boto_client as _cached_client_factory,
    )
except ImportError:
    _cached_client_factory = None

# OCI S3-compat requires payload signing and disables the default AWS SDK v4
# checksum headers that OCI doesn't support.
_OCI_BOTO_CONFIG = botocore.config.Config(
    s3={"payload_signing_enabled": True},
    request_checksum_calculation="when_required",
    response_checksum_validation="when_required",
)

# Persistent directory on the worker node for shared resources that survive
# across jobs in a batch (HF cache). Lives outside tempdir so it is not cleaned
# up between jobs.
_WORKER_CACHE_DIR = Path("/tmp/wfm_worker_cache")

# Config keys that pin a parallelism axis explicitly, mapped to the inference
# CLI flag each one drives.
_PARALLELISM_AXES = {
    "dp_shard_size": "--dp-shard-size",
    "dp_replicate_size": "--dp-replicate-size",
    "cp_size": "--cp-size",
    "cfgp_size": "--cfgp-size",
}


def _parallelism_axis_flags(base_config: dict) -> list[str]:
    """Build the explicit ``--{dp,cp,cfgp}-*-size`` flags, if any are configured.

    The preset alone does not decide the whole topology. ``dp_shard_size``
    defaults to the full world size regardless of preset, so a ``latency`` run
    still shards weights across every rank and pays an FSDP all-gather per
    layer. Pinning ``dp_shard_size: 1`` frees the ranks for the context- and
    CFG-parallel axes that actually cut per-sample wall clock, and is what makes
    ``latency`` behave as documented on multiple GPUs. It requires the model to
    fit on one device.

    Axes left unset stay on the preset's own defaults.
    """
    return [
        f"{flag}={base_config[key]}"
        for key, flag in _PARALLELISM_AXES.items()
        if base_config.get(key) is not None
    ]


def _apply_recipe_overrides(spec: dict, recipe_overrides: dict) -> None:
    """Apply recipe overrides from the WFM InferenceRecipe onto a spec.json dict in-place.

    An inline ``prompt`` key replaces ``prompt_path``; every other key is applied
    at the top level. ``max_frames`` defaults to ``num_frames`` when the latter
    is set and the former is not, because transfer inference reads its output
    length off the control video and clamps it only with ``max_frames`` -- a
    caller who set ``num_frames`` almost always meant that to bound the output
    too. Explicit ``max_frames`` still wins.
    """
    for key, value in recipe_overrides.items():
        if key == "prompt":
            spec["prompt"] = value
            spec.pop("prompt_path", None)
        elif key == "multiview" and isinstance(spec.get("multiview"), dict) and isinstance(value, dict):
            spec["multiview"] = {**spec["multiview"], **value}
        else:
            spec[key] = value
    if "num_frames" in spec and "max_frames" not in spec:
        spec["max_frames"] = spec["num_frames"]


def _remap_hf_snapshot(
    hf_cache_dir: Path,
    repo: str,
    expected_revision: str,
    logger: "logging.Logger",
) -> None:
    """Copy ``snapshots/<actual_rev>/`` to ``snapshots/<expected_rev>/`` when they differ.

    The OCI cache may have been staged at a different commit than what the
    framework requests. Since file content is identical, we alias the snapshot
    directory. HF hub with ``HF_HUB_OFFLINE=1`` looks up files by snapshot path,
    not by blob hash, so this is sufficient.
    """
    import shutil

    model_dir = hf_cache_dir / ("models--" + repo.replace("/", "--"))
    refs_main = model_dir / "refs" / "main"
    if not refs_main.exists():
        logger.warning("_remap_hf_snapshot: refs/main not found for %s, skipping", repo)
        return

    actual_revision = refs_main.read_text().strip()
    if actual_revision == expected_revision:
        return

    actual_snapshot = model_dir / "snapshots" / actual_revision
    expected_snapshot = model_dir / "snapshots" / expected_revision

    if not actual_snapshot.exists():
        logger.warning("_remap_hf_snapshot: snapshot %s not found for %s, skipping", actual_revision[:8], repo)
        return

    if not expected_snapshot.exists():
        shutil.copytree(str(actual_snapshot), str(expected_snapshot), symlinks=True)
        logger.info("Remapped %s: %s -> %s", repo, actual_revision[:8], expected_revision[:8])


_EXPORT_COMPLETION_MARKER = "checkpoint.json"


def _resolve_hf_cache_config(base_config: dict) -> tuple[str, str, list[dict], str | None] | None:
    """Extract ``(bucket, prefix, snapshots, region)`` for the HF hub cache, if configured.

    Supports both the explicit ``hf_cache_bucket``/``hf_cache_prefix``/``hf_snapshots``
    schema and the ``cosmos3_transfer_auto_multiview_inference.yaml`` schema
    (``checkpoint_bucket``/``checkpoint_prefix``/``checkpoint_repository``/``checkpoint_revision``).
    """
    if base_config.get("hf_cache_bucket") and base_config.get("hf_cache_prefix"):
        return (
            base_config["hf_cache_bucket"],
            base_config["hf_cache_prefix"],
            base_config.get("hf_snapshots", []),
            base_config.get("hf_cache_region"),
        )
    if (
        base_config.get("checkpoint_bucket")
        and base_config.get("checkpoint_prefix")
        and base_config.get("checkpoint_repository")
        and base_config.get("checkpoint_revision")
    ):
        return (
            base_config["checkpoint_bucket"],
            base_config["checkpoint_prefix"],
            [
                {
                    "repo": base_config["checkpoint_repository"],
                    "revision": base_config["checkpoint_revision"],
                }
            ],
            base_config.get("hf_cache_region") or base_config.get("checkpoint_region"),
        )
    return None


def _checkpoint_generation_id(
    plain_client: "boto3.client",
    checkpoint_bucket: str,
    normalized_key: str,
) -> str:
    """Return a stable cache generation token from the remote ``checkpoint.json`` metadata."""
    marker_key = f"{normalized_key}/{_EXPORT_COMPLETION_MARKER}"
    try:
        head = plain_client.head_object(Bucket=checkpoint_bucket, Key=marker_key)
    except botocore.exceptions.ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            raise FileNotFoundError(
                f"Exported checkpoint s3://{checkpoint_bucket}/{normalized_key}/ is missing {_EXPORT_COMPLETION_MARKER}"
            ) from exc
        raise

    etag = str(head.get("ETag", "")).strip('"')
    last_modified = head.get("LastModified")
    last_modified_str = last_modified.isoformat() if hasattr(last_modified, "isoformat") else str(last_modified or "")
    version_id = str(head.get("VersionId", ""))
    if not (etag or last_modified_str or version_id):
        raise RuntimeError(
            f"head_object returned no generation metadata for s3://{checkpoint_bucket}/{marker_key}"
        )
    return hashlib.sha256(f"{etag}|{last_modified_str}|{version_id}".encode("utf-8")).hexdigest()[:16]


def _validate_checkpoint_dir(checkpoint_dir: Path) -> None:
    """Verify that a downloaded or cached export directory contains required model files."""
    marker = checkpoint_dir / _EXPORT_COMPLETION_MARKER
    if not marker.is_file():
        raise FileNotFoundError(f"Exported checkpoint {checkpoint_dir} is missing {_EXPORT_COMPLETION_MARKER}")
    config_json = checkpoint_dir / "config.json"
    if not config_json.is_file():
        raise FileNotFoundError(f"Exported checkpoint {checkpoint_dir} is missing config.json")
    safetensors = list(checkpoint_dir.glob("*.safetensors"))
    if not safetensors:
        raise FileNotFoundError(f"Exported checkpoint {checkpoint_dir} contains no .safetensors files")
    index_json = checkpoint_dir / "model.safetensors.index.json"
    if index_json.is_file():
        index_data = json.loads(index_json.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_json}")
        missing_shards = sorted(
            {shard for shard in weight_map.values() if not (checkpoint_dir / shard).is_file()}
        )
        if missing_shards:
            raise FileNotFoundError(
                f"Exported checkpoint {checkpoint_dir} is missing indexed shard(s): {', '.join(missing_shards)}"
            )


def _setup_custom_checkpoint(
    plain_client: "boto3.client",
    cached_client: "boto3.client",
    checkpoint_bucket: str,
    checkpoint_key: str,
    cache_root: Path,
    logger: "logging.Logger",
) -> Path:
    """Download an exported Transfer-Auto HF checkpoint directory from OCI.

    Keys the local worker cache by the remote ``checkpoint.json`` publication
    generation (ETag + LastModified) so re-exports to the same prefix invalidate
    warm worker caches. Validates required export artifacts both before reusing
    a cached directory and before atomically promoting a fresh download.
    """
    import shutil

    normalized_key = checkpoint_key.strip("/")
    if not normalized_key:
        raise ValueError("checkpoint_key must be a non-empty OCI prefix")

    generation_id = _checkpoint_generation_id(plain_client, checkpoint_bucket, normalized_key)
    prefix_cache_dir = cache_root / checkpoint_bucket / normalized_key
    dest_dir = prefix_cache_dir / generation_id

    if dest_dir.is_dir():
        try:
            _validate_checkpoint_dir(dest_dir)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Cached custom checkpoint at %s is incomplete (%s); re-downloading", dest_dir, exc)
            shutil.rmtree(dest_dir, ignore_errors=True)
        else:
            logger.info("Custom checkpoint already cached at %s, skipping download", dest_dir)
            return dest_dir

    prefix_cache_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = prefix_cache_dir / f"{generation_id}.downloading.{os.getpid()}"
    shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        logger.info("Downloading custom checkpoint from s3://%s/%s/", checkpoint_bucket, normalized_key)
        paginator = plain_client.get_paginator("list_objects_v2")
        downloaded = 0
        for page in paginator.paginate(Bucket=checkpoint_bucket, Prefix=f"{normalized_key}/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                relative = key[len(normalized_key) :].lstrip("/")
                if not relative:
                    continue
                target = staging_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                cached_client.download_file(checkpoint_bucket, key, str(target))
                downloaded += 1

        if downloaded == 0:
            raise FileNotFoundError(
                f"No checkpoint files found under s3://{checkpoint_bucket}/{normalized_key}/"
            )
        _validate_checkpoint_dir(staging_dir)

        post_generation_id = _checkpoint_generation_id(plain_client, checkpoint_bucket, normalized_key)
        if post_generation_id != generation_id:
            raise RuntimeError(
                f"Exported checkpoint s3://{checkpoint_bucket}/{normalized_key}/ changed during download "
                f"({generation_id} -> {post_generation_id}); retry"
            )

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        staging_dir.rename(dest_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    for sibling in prefix_cache_dir.iterdir():
        if sibling == dest_dir or ".downloading." in sibling.name:
            continue
        if sibling.is_dir():
            shutil.rmtree(sibling, ignore_errors=True)

    logger.info("Downloaded %d checkpoint file(s) to %s", downloaded, dest_dir)
    return dest_dir


def _default_checkpoint_path(base_config: dict, hf_cache_dir: Path | None = None) -> str:
    """Return the stock checkpoint path or alias when no custom OCI checkpoint_key is set.

    When ``checkpoint_repository`` and ``checkpoint_revision`` are configured
    (the Transfer-Auto workload schema), resolves the local HF snapshot directory
    under ``hf_cache_dir`` because Transfer-Auto has no short registry alias.
    """
    if base_config.get("checkpoint_path"):
        return str(base_config["checkpoint_path"])
    repo = base_config.get("checkpoint_repository")
    revision = base_config.get("checkpoint_revision")
    if repo and revision and hf_cache_dir is not None:
        return str(hf_cache_dir / ("models--" + str(repo).replace("/", "--")) / "snapshots" / str(revision))
    return "Cosmos3-Nano"


_OCI_ENDPOINT_REGION_RE = re.compile(r"objectstorage\.[a-z0-9-]+\.oraclecloud\.com")


def _endpoint_for_region(base_endpoint: str, region: str | None) -> str:
    """Rewrite the OCI S3-compat endpoint FQDN to point at ``region``.

    OCI S3-compatibility endpoints are per-region: buckets live inside a single
    region's namespace and are not visible across regions. Given the base
    endpoint (from ``AWS_ENDPOINT_URL_S3``) and a target region, swap the
    ``objectstorage.<region>.oraclecloud.com`` segment. If ``region`` is None,
    return the base endpoint unchanged.
    """
    if not region:
        return base_endpoint
    return _OCI_ENDPOINT_REGION_RE.sub(
        f"objectstorage.{region}.oraclecloud.com", base_endpoint
    )


def _setup_hf_cache(
    plain_client: "boto3.client",
    cached_client: "boto3.client",
    hf_cache_bucket: str,
    hf_cache_prefix: str,
    hf_cache_dir: Path,
    hf_snapshots: list[dict],
    logger: "logging.Logger",
) -> None:
    """Download the HF model cache from OCI; skip if the expected snapshots already exist.

    ``hf_snapshots`` is a list of ``{"repo": "...", "revision": "..."}`` entries
    naming every HF model the framework needs at runtime. All must be pre-staged
    under ``s3://{hf_cache_bucket}/{hf_cache_prefix}/`` in standard HF hub layout
    (``models--<org>--<name>/snapshots/<rev>/``).
    """
    expected_snapshots = [
        hf_cache_dir
        / ("models--" + entry["repo"].replace("/", "--"))
        / "snapshots"
        / entry["revision"]
        for entry in hf_snapshots
    ]
    if all(p.exists() for p in expected_snapshots):
        logger.info("HF cache already populated, skipping download")
        return

    hf_cache_prefix = hf_cache_prefix.rstrip("/")
    logger.info("Downloading HF model cache from s3://%s/%s", hf_cache_bucket, hf_cache_prefix)
    paginator = plain_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=hf_cache_bucket, Prefix=hf_cache_prefix + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative = key[len(hf_cache_prefix):].lstrip("/")
            dest = hf_cache_dir / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            cached_client.download_file(hf_cache_bucket, key, str(dest))

    for entry in hf_snapshots:
        _remap_hf_snapshot(
            hf_cache_dir,
            repo=entry["repo"],
            expected_revision=entry["revision"],
            logger=logger,
        )


def _gpu_split_size(config: dict) -> int | None:
    if "gpus_per_job" not in config:
        return None
    num_gpus = config.get("num_gpus", 1)
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("gpus_per_job requires num_gpus to be a positive integer")
    group_size = config["gpus_per_job"]
    if type(group_size) is not int or group_size < 1 or num_gpus % group_size:
        raise ValueError(f"gpus_per_job must be a positive integer that divides num_gpus ({num_gpus})")
    return group_size


@ray.remote
def _run_batch_on_gpu(base_config: dict, jobs: list[dict]) -> None:
    """Runs on the GPU worker. Downloads shared resources once, then runs all jobs."""
    import json
    import logging
    import os
    from pathlib import Path

    import boto3
    import botocore.config

    try:
        from lilypad.public.sdk_py.cached_file_access.boto import (
            get_readonly_boto_client,
        )
    except ImportError:
        get_readonly_boto_client = None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger(__name__)

    num_gpus = base_config.get("num_gpus", 1)
    group_size = _gpu_split_size(base_config)
    gpus_per_job = num_gpus if group_size is None else group_size
    gpu_groups: list[str] = []
    if group_size is not None and group_size < num_gpus:
        devices = [device.strip() for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        if len(devices) != num_gpus or len(set(devices)) != num_gpus or any(not device for device in devices):
            raise RuntimeError(f"Expected {num_gpus} distinct GPU IDs in Ray's CUDA_VISIBLE_DEVICES")
        gpu_groups = [",".join(devices[start : start + group_size]) for start in range(0, num_gpus, group_size)]

    _oci_config = botocore.config.Config(
        s3={"payload_signing_enabled": True},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    _base_endpoint = os.environ["AWS_ENDPOINT_URL_S3"]
    _default_region = os.environ["AWS_DEFAULT_REGION"]

    if gpu_groups:
        destinations = []
        for job in jobs:
            prefix = job["output_prefix"].strip("/")
            region = job.get("output_region") or _default_region
            destinations.append((region, job["output_bucket"], f"{prefix}/" if prefix else ""))
        for previous, current in pairwise(sorted(destinations)):
            if previous[:2] == current[:2] and current[2].startswith(previous[2]):
                raise ValueError(f"Parallel jobs have overlapping output prefixes in bucket {current[1]!r}")

    _plain_clients: dict[str | None, "boto3.client"] = {}

    def plain_client_for(region: str | None) -> "boto3.client":
        """Return a cached boto3 S3 client whose endpoint targets ``region``.

        ``region=None`` falls back to ``AWS_DEFAULT_REGION`` / ``AWS_ENDPOINT_URL_S3``
        verbatim, preserving today's single-region behavior when nothing is set.
        """
        key = region or None
        if key not in _plain_clients:
            _plain_clients[key] = boto3.client(
                "s3",
                endpoint_url=_endpoint_for_region(_base_endpoint, region),
                region_name=region or _default_region,
                aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                config=_oci_config,
            )
        return _plain_clients[key]

    def cached_client_for(region: str | None, fallback_client: "boto3.client") -> "boto3.client":
        if get_readonly_boto_client is not None:
            try:
                return get_readonly_boto_client(region_name=region) if region else get_readonly_boto_client()
            except TypeError:
                return get_readonly_boto_client()
        logger.warning(
            "lilypad SDK not installed; falling back to plain boto3 client for cached downloads"
        )
        return fallback_client

    hf_cache_dir = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))

    hf_cache_cfg = _resolve_hf_cache_config(base_config)
    if hf_cache_cfg is not None:
        hf_bucket, hf_prefix, hf_snapshots, hf_region = hf_cache_cfg
        hf_plain = plain_client_for(hf_region)
        hf_cached = cached_client_for(hf_region, hf_plain)
        _setup_hf_cache(
            hf_plain,
            hf_cached,
            hf_bucket,
            hf_prefix,
            hf_cache_dir,
            hf_snapshots,
            logger,
        )
    os.environ["HF_HUB_OFFLINE"] = "1"

    if base_config.get("checkpoint_key"):
        checkpoint_bucket = base_config.get("checkpoint_bucket")
        if not checkpoint_bucket:
            raise ValueError("checkpoint_bucket is required when checkpoint_key is set")
        checkpoint_region = base_config.get("checkpoint_region") or base_config.get("hf_cache_region")
        checkpoint_plain = plain_client_for(checkpoint_region)
        checkpoint_cached = cached_client_for(checkpoint_region, checkpoint_plain)
        custom_dir = _setup_custom_checkpoint(
            checkpoint_plain,
            checkpoint_cached,
            checkpoint_bucket,
            base_config["checkpoint_key"],
            _WORKER_CACHE_DIR / "custom_checkpoints",
            logger,
        )
        checkpoint_path = str(custom_dir)
    else:
        checkpoint_path = _default_checkpoint_path(base_config, hf_cache_dir)
    parallelism_preset = base_config.get("parallelism_preset", "latency")
    parallelism_axes = _parallelism_axis_flags(base_config)
    seed = base_config.get("seed", 2026)
    logger.info(
        "Shared resources ready; running %d job(s) with %s on %d GPU(s), %d GPU(s) per job",
        len(jobs),
        checkpoint_path,
        num_gpus,
        gpus_per_job,
    )

    def run_job(index: int, job: dict, visible_devices: str | None = None) -> None:
        control_bucket = job["control_bucket"]
        control_prefix = job["control_prefix"]
        output_bucket = job["output_bucket"]
        output_prefix = job["output_prefix"]
        spec_json = job.get("spec_json", "spec.json")
        recipe_overrides = job.get("recipe_overrides", {})
        control_client = plain_client_for(job.get("control_region"))
        output_client = plain_client_for(job.get("output_region"))

        logger.info(
            "Job %d/%d: s3://%s/%s -> s3://%s/%s",
            index + 1,
            len(jobs),
            control_bucket,
            control_prefix,
            output_bucket,
            output_prefix,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            assets_dir = work / "assets"
            output_dir = work / "outputs"
            output_dir.mkdir(parents=True)

            paginator = control_client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=control_bucket, Prefix=control_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    relative = key[len(control_prefix) :].lstrip("/")
                    dest = assets_dir / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    control_client.download_file(control_bucket, key, str(dest))

            if recipe_overrides:
                spec_path = assets_dir / spec_json
                with open(spec_path) as f:
                    spec_data = json.load(f)
                _apply_recipe_overrides(spec_data, recipe_overrides)
                with open(spec_path, "w") as f:
                    json.dump(spec_data, f, indent=2)
                logger.info("Applied recipe overrides to %s", spec_json)

            cmd = ["python"]
            if gpus_per_job > 1:
                cmd = ["torchrun", f"--nproc-per-node={gpus_per_job}"]
                if visible_devices is None:
                    cmd += ["--master-addr=127.0.0.1", "--master-port=29500"]
                else:
                    cmd += ["--standalone", "--local-addr=127.0.0.1"]

            cmd += [
                "-m",
                "cosmos_framework.scripts.inference",
                f"--parallelism-preset={parallelism_preset}",
                *parallelism_axes,
                "-i",
                str(assets_dir / spec_json),
                "-o",
                str(output_dir),
                "--checkpoint-path",
                checkpoint_path,
                "--seed",
                str(seed),
                # Guardrail (nvidia/Cosmos-1.0-Guardrail) is not staged in OCI;
                # not needed for internal inference on controlled robotics data.
                "--no-guardrails",
            ]
            logger.info("Job %d/%d on GPUs %s: %s", index + 1, len(jobs), visible_devices or "all", " ".join(cmd))
            env = None if visible_devices is None else dict(os.environ, CUDA_VISIBLE_DEVICES=visible_devices)
            result = subprocess.run(cmd, capture_output=False, env=env)

            if result.returncode != 0:
                console_log = output_dir / "console.log"
                if console_log.exists():
                    debug_key = f"{output_prefix}/_debug/console.log"
                    try:
                        output_client.upload_file(str(console_log), output_bucket, debug_key)
                        logger.info("Uploaded console.log to s3://%s/%s", output_bucket, debug_key)
                    except Exception as upload_err:
                        logger.warning("Could not upload console.log: %s", upload_err)
                raise RuntimeError(f"Job {index + 1}/{len(jobs)} inference exited with code {result.returncode}")

            logger.info("Job %d/%d inference finished successfully", index + 1, len(jobs))

            output_files = [p for p in sorted(output_dir.rglob("*")) if p.is_file()]
            logger.info("Uploading %d file(s) to s3://%s/%s", len(output_files), output_bucket, output_prefix)
            for path in output_files:
                key = f"{output_prefix}/{path.relative_to(output_dir)}".lstrip("/")
                output_client.upload_file(str(path), output_bucket, key)

            output_client.put_object(
                Body=b"",
                Bucket=output_bucket,
                Key=f"{output_prefix}/succeed.txt",
            )
            logger.info("Job %d/%d upload complete", index + 1, len(jobs))

    if not gpu_groups:
        for index, job in enumerate(jobs):
            run_job(index, job)
        return

    groups = gpu_groups[: len(jobs)]
    if not groups:
        return
    for job in jobs:
        plain_client_for(job.get("control_region"))
        plain_client_for(job.get("output_region"))

    queued_jobs = enumerate(jobs)
    with ThreadPoolExecutor(max_workers=len(groups)) as executor:
        active = {}
        for group in groups:
            index, job = next(queued_jobs)
            active[executor.submit(run_job, index, job, group)] = group
        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
            for future in completed:
                group = active.pop(future)
                next_job = next(queued_jobs, None)
                if next_job is not None:
                    index, job = next_job
                    active[executor.submit(run_job, index, job, group)] = group


def run(config: dict) -> None:
    """Lilypad entrypoint for Cosmos 3 Transfer inference.

    Accepts either a single job (flat config) or a batch (jobs list). Shared
    resources (HF model cache) are downloaded once per batch and reused across
    all jobs.

    Base config keys (shared across all jobs):
        hf_cache_bucket:    OCI bucket containing the pre-staged HF model cache
        hf_cache_prefix:    prefix under which the HF cache tree is stored
        hf_snapshots:       list of {"repo": "nvidia/Cosmos3-Nano", "revision": "..."}
                            entries naming every HF snapshot the framework loads.
                            All must be pre-staged under hf_cache_prefix.
        checkpoint_path:    HF model ID passed to --checkpoint-path
                            (default: "Cosmos3-Nano")
        parallelism_preset: --parallelism-preset value (default: "latency")
        dp_shard_size:      optional --dp-shard-size. Ranks the model is
                            FSDP-sharded over. Defaults to the world size, so on
                            a single-sample job every rank all-gathers weights
                            for a forward only one rank's sample needs. Set to 1
                            (model permitting) so `latency` can spend the ranks
                            on context/CFG parallelism instead.
        dp_replicate_size:  optional --dp-replicate-size
        cp_size:            optional --cp-size, context-parallel degree
        cfgp_size:          optional --cfgp-size, CFG-parallel degree
        seed:               --seed value (default: 2026)
        num_gpus:           GPUs to reserve on one Ray worker (default: 1)
        gpus_per_job:       GPUs per clip; must divide num_gpus (default: num_gpus).
                            Smaller groups process independent clips concurrently.

    Per-job keys (under the jobs list, or at top level for a single job):
        control_bucket:    OCI bucket containing the control-video bundle
                           (Dana episode: edges/depth/segmentation mp4s + spec.json)
        control_prefix:    prefix under which the control bundle is stored
        control_region:    optional OCI region for control_bucket; when set,
                           the boto3 client for input LIST/GET uses a region-
                           swapped endpoint. Omit to reuse AWS_ENDPOINT_URL_S3.
        output_bucket:     OCI bucket to upload inference outputs to
        output_prefix:     prefix under which outputs will be written
        output_region:     optional OCI region for output_bucket; see control_region.
        spec_json:         spec file path relative to assets root
                           (default: spec.json)
        recipe_overrides:  optional top-level merge into spec_json before inference
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    _gpu_split_size(config)
    num_gpus = config.get("num_gpus", 1)

    if "jobs" in config:
        jobs = config["jobs"]
        base_config = {k: v for k, v in config.items() if k != "jobs"}
    else:
        # Single-job flat format for hand-authored launches.
        job = {
            "control_bucket": config["control_bucket"],
            "control_prefix": config["control_prefix"],
            "output_bucket": config["output_bucket"],
            "output_prefix": config["output_prefix"],
            "spec_json": config.get("spec_json", "spec.json"),
        }
        for optional_key in ("control_region", "output_region", "recipe_overrides"):
            if optional_key in config:
                job[optional_key] = config[optional_key]
        jobs = [job]
        base_config = config

    ray.init(address="auto")
    logger.info("Dispatching batch of %d job(s) to GPU worker (num_gpus=%d)", len(jobs), num_gpus)
    ref = _run_batch_on_gpu.options(num_gpus=num_gpus).remote(base_config, jobs)
    ray.get(ref)
    logger.info("Batch complete.")
