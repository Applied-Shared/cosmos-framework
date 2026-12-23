# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Lilypad entrypoint for Cosmos 3 Transfer-Auto post-training.

The applied3 workload config is
``adp/services/wfm/lilypad_workload_configs/cosmos3_transfer_auto_post_training.yaml``.
It has the same config keys as the Cosmos 2.5 workload
(``cosmos-transfer2.5/wfm_post_training/lilypad_post_training_entrypoint.py``),
and this file follows the 2.5 entrypoint's steps:

1. Download the training model assets (``checkpoint_bucket``/``checkpoint_key``,
   built by ``model_assets``) into the worker cache. They are kept across runs.
2. Build the training bundle with ``build_training_bundle`` (data from the
   conditioning batch; T8).
3. Check that the recipe's LiDAR rate equals the bundle contract's.
4. Run NVIDIA's ``transfer_auto_phase4`` recipe as a direct fine-tune from the
   released weights, with ``torchrun``.
5. Upload each saved checkpoint to ``<output_prefix>/checkpoints/iter_*/`` and
   delete older local ones, then write ``succeed.txt`` (or ``failed.txt`` and
   ``_debug/console.log``).

Export to Hugging Face format and model registration are not done here
(pipeline work B4).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from wfm_post_training_cosmos3.build_bundle import (
    DEFAULT_RESIZE_MODE,
    BuildRequest,
    build_training_bundle,
    check_recipe_lidar_fps,
    validate_resize_mode,
)
from wfm_post_training_cosmos3.model_assets import ModelAssets, download_assets
from wfm_post_training_cosmos3.oci_helpers import WORKER_CACHE_DIR, make_plain_client, upload_directory, upload_file

logger = logging.getLogger(__name__)

TRAIN_CONFIG = "cosmos_framework/configs/simulation/config.py"
EXPERIMENT_MODULE = "cosmos_framework.configs.simulation.experiment.auto.transfer_auto"
EXPERIMENT = "transfer_auto_phase4"
PHASE = 4
# job.project and job.group of the recipe; the local checkpoint folder is
# $IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<job.name>/checkpoints.
JOB_PROJECT = "cosmos3"
JOB_GROUP = "transfer_auto"
# The recipe's training streams, one per resolution group (stratum).
STREAM_PREFIX = "joint_"
STRATA = ("480", "720")

# Keys the Go helper always sends that this recipe does not use. The recipe
# has no validation sampling (trainer.run_validation=False).
UNUSED_KEYS = ("sample_every_n",)


def worker_dir(training_run_id: str) -> Path:
    return WORKER_CACHE_DIR / "post_training" / training_run_id


def imaginaire_output_root(training_run_id: str) -> Path:
    return worker_dir(training_run_id) / "output"


def local_checkpoints_dir(training_run_id: str) -> Path:
    return imaginaire_output_root(training_run_id) / JOB_PROJECT / JOB_GROUP / training_run_id / "checkpoints"


def model_assets_dir(bucket: str, key: str) -> Path:
    """Worker-cache folder of one assets prefix; shared by all runs on the worker."""
    return WORKER_CACHE_DIR / "checkpoints" / bucket / key.strip("/")


def read_latest_checkpoint_iter(checkpoints_dir: Path) -> str | None:
    latest = checkpoints_dir / "latest_checkpoint.txt"
    if not latest.exists():
        return None
    return latest.read_text(encoding="utf-8").strip() or None


def bundle_strata(bundle_dir: Path) -> set[str]:
    """Resolution groups present in the bundle (``stratum`` of each sample in samples.json)."""
    samples = json.loads((bundle_dir / "samples.json").read_text(encoding="utf-8"))
    return {str(sample["stratum"]) for sample in samples}


def stream_overrides(strata: set[str]) -> list[str]:
    """Drop the recipe's streams that have no data.

    Phase 4 mixes ``joint_480`` (ratio 0.6) and ``joint_720`` (ratio 0.4). A
    stream with no samples cannot be loaded, so it is removed and the remaining
    stream gets ratio 1.0 (NVIDIA's reference-scene short check does the same
    for a 720p-only bundle). With both groups present the recipe is unchanged.
    """
    unknown = strata - set(STRATA)
    if unknown or not strata:
        raise ValueError(f"bundle resolution groups {sorted(strata)}; expected a non-empty subset of {STRATA}")
    if strata == set(STRATA):
        return []
    (kept,) = strata
    overrides = [f"~dataloader_train.dataloaders.{STREAM_PREFIX}{s}" for s in STRATA if s not in strata]
    overrides.append(f"dataloader_train.dataloaders.{STREAM_PREFIX}{kept}.ratio=1.0")
    return overrides


def recipe_lidar_fps() -> float:
    """The LiDAR rate in NVIDIA's phase-4 model config (``model.config.lidar_fps``)."""
    from cosmos_framework.configs.simulation.common.transfer_auto_recipes import make_transfer_auto_experiment

    return float(make_transfer_auto_experiment(PHASE)["model"]["config"]["lidar_fps"])


def resolve_resize_mode(config: dict[str, Any]) -> str:
    """Return the validated multiview spatial resize mode from workload config."""
    raw = config.get("resize_mode")
    return validate_resize_mode(DEFAULT_RESIZE_MODE if raw is None else raw)


def build_train_cmd(config: dict[str, Any], assets: ModelAssets, strata: set[str], wandb_mode: str) -> list[str]:
    """Build the torchrun command for a direct fine-tune from the released weights.

    Follows NVIDIA's "fresh direct fine-tune from released Transfer-Auto"
    settings (docs/training_transfer_auto.md): phase 4, the converted weights
    as ``checkpoint.load_path``, no training state, a fresh EMA. The DCP has
    regular weights only, so ``net_ema.`` is skipped on load.
    """
    num_gpus = int(config.get("num_gpus", 8))
    cp = int(config.get("context_parallel_size") or num_gpus)
    fsdp = int(config.get("fsdp_shard_size") or num_gpus)
    cmd = [
        "torchrun",
        f"--nproc-per-node={num_gpus}",
        "--master-port=12341",
        "-m",
        "cosmos_framework.scripts.train_experiment",
        f"--config={TRAIN_CONFIG}",
        f"--experiment-module={EXPERIMENT_MODULE}",
        "--",
        f"experiment={EXPERIMENT}",
        f"job.name={config['training_run_id']}",
        f"job.wandb_mode={wandb_mode}",
        f"checkpoint.load_path={assets.dcp}",
        "checkpoint.load_training_state=False",
        "checkpoint.keys_not_to_resume=[]",
        "checkpoint.keys_to_skip_loading=[net_ema.]",
        "model.config.ema.iteration_shift=0",
        f"trainer.max_iter={config.get('max_iter', 10000)}",
        f"checkpoint.save_iter={config.get('save_iter', 500)}",
        # Synchronous saves; async saves need extra host RAM and /dev/shm.
        f"checkpoint.dcp_async_mode_enabled={bool(config.get('dcp_async_save', False))}",
        f"model_parallel.context_parallel_size={cp}",
        f"model.config.parallelism.context_parallel_shard_degree={cp}",
        f"model.config.parallelism.data_parallel_shard_degree={fsdp}",
        *stream_overrides(strata),
    ]
    # Optional hyperparameters: appended only when set, so the recipe value
    # applies otherwise (same rule as the 2.5 entrypoint).
    if config.get("grad_accum_iter") is not None:
        cmd.append(f"trainer.grad_accum_iter={config['grad_accum_iter']}")
    if config.get("warmup_steps") is not None:
        cmd.append(f"scheduler.warm_up_steps=[{config['warmup_steps']}]")
    if config.get("learning_rate") is not None:
        cmd.append(f"optimizer.lr={config['learning_rate']}")
    if config.get("clip_norm") is not None:
        cmd.append(f"trainer.callbacks.grad_clip.clip_norm={config['clip_norm']}")
    extra_overrides = config.get("extra_overrides")
    if extra_overrides is not None:
        if not isinstance(extra_overrides, list) or not all(
            isinstance(item, str) and item.strip() for item in extra_overrides
        ):
            raise ValueError("extra_overrides must be a list of non-empty strings")
        cmd.extend(item.strip() for item in extra_overrides)
    return cmd


def training_env(assets: ModelAssets, bundle_dir: Path, training_run_id: str) -> dict[str, str]:
    """Environment variables NVIDIA's recipe reads (transfer_auto_recipes.py)."""
    return {
        "COSMOS_TRANSFER_AUTO_LOCAL_BUNDLE": str(bundle_dir),
        "COSMOS_TRANSFER_AUTO_VIDEO_VAE": str(assets.video_vae),
        "COSMOS_TRANSFER_AUTO_LIDAR_VAE": str(assets.lidar_vae),
        # Phase 4's default load_path; build_train_cmd overrides it with the same path.
        "COSMOS_TRANSFER_AUTO_PHASE3_CHECKPOINT": str(assets.dcp),
        "IMAGINAIRE_OUTPUT_ROOT": str(imaginaire_output_root(training_run_id)),
    }


def download_oci_resume(client: Any, config: dict[str, Any]) -> str | None:
    """Download the newest ``<output_prefix>/checkpoints/iter_*`` for a same-run resume.

    The trainer resumes the full state from ``latest_checkpoint.txt`` in the
    local checkpoint folder, before ``checkpoint.load_path`` is considered.
    """
    bucket = config["output_bucket"]
    prefix = f"{config['output_prefix'].rstrip('/')}/checkpoints/"
    latest: str | None = None
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for common in page.get("CommonPrefixes", []):
            name = common["Prefix"][len(prefix) :].rstrip("/")
            if name.startswith("iter_") and (latest is None or name > latest):
                latest = name
    if latest is None:
        logger.info("No checkpoints under s3://%s/%s", bucket, prefix)
        return None
    local_dir = local_checkpoints_dir(config["training_run_id"])
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}{latest}/"):
        for obj in page.get("Contents", []):
            dest = local_dir / obj["Key"][len(prefix) :]
            dest.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, obj["Key"], str(dest))
    (local_dir / "latest_checkpoint.txt").write_text(latest + "\n", encoding="utf-8")
    logger.info("Resuming from s3://%s/%s%s", bucket, prefix, latest)
    return latest


class CheckpointUploader:
    """Upload each new checkpoint iteration, then delete the older local ones.

    One Cosmos 3 checkpoint (model, EMA and Adam state of 15.75B parameters)
    is estimated at 190-250 GB, so only the newest one stays on the worker
    disk (it is the one a same-run resume needs).
    """

    def __init__(
        self,
        client: Any,
        checkpoints_dir: Path,
        bucket: str,
        output_prefix: str,
        *,
        already_uploaded: set[str] | None = None,
        poll_s: float = 30.0,
    ):
        self._client = client
        self._dir = checkpoints_dir
        self._bucket = bucket
        self._prefix = output_prefix.rstrip("/")
        self._poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Iterations already in OCI (for example the one a resume downloaded).
        self.uploaded: set[str] = set(already_uploaded or ())
        self.error: BaseException | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.upload_latest()
            except BaseException as err:  # noqa: BLE001 - reported by the caller after training
                logger.exception("Checkpoint upload failed")
                self.error = err
                return
            self._stop.wait(self._poll_s)

    def upload_latest(self) -> None:
        latest = read_latest_checkpoint_iter(self._dir)
        if latest is None or latest in self.uploaded or not (self._dir / latest).is_dir():
            return
        key_prefix = f"{self._prefix}/checkpoints/{latest}"
        logger.info("Uploading checkpoint %s to s3://%s/%s/", latest, self._bucket, key_prefix)
        upload_directory(self._client, self._dir / latest, self._bucket, key_prefix, logger)
        self.uploaded.add(latest)
        for old in self._dir.glob("iter_*"):
            if old.is_dir() and old.name != latest and old.name in self.uploaded:
                shutil.rmtree(old)
                logger.info("Deleted local checkpoint %s (uploaded)", old.name)


def wandb_mode(work: Path) -> str:
    """Log in to W&B when WANDB_API_KEY is set (same settings as 2.5); else disable it."""
    api_key = os.environ.get("WANDB_API_KEY", "")
    if not api_key:
        logger.warning("WANDB_API_KEY is not set; W&B logging is disabled")
        return "disabled"
    os.environ.setdefault("WANDB_ENTITY", "sensor-platform")
    wandb_dir = work / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    # Ray may point WANDB_DIR under /tmp/ray, and /tmp/netrc is read-only on GPU workers.
    os.environ["WANDB_DIR"] = str(wandb_dir)
    os.environ["NETRC"] = str(wandb_dir / ".netrc")
    import wandb

    wandb.login(key=api_key, host=os.environ.get("WANDB_BASE_URL", "https://appliedintuition.wandb.io"), relogin=True)
    return "online"


def run_on_worker(config: dict[str, Any]) -> None:
    """All steps; runs on the GPU worker."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_id = config["training_run_id"]
    output_bucket = config["output_bucket"]
    output_prefix = config["output_prefix"].rstrip("/")
    resize_mode = resolve_resize_mode(config)
    for key in UNUSED_KEYS:
        if key in config:
            logger.info("Config key %s is not used by the Transfer-Auto recipe", key)

    client = make_plain_client()
    work = worker_dir(run_id)
    work.mkdir(parents=True, exist_ok=True)

    assets = download_assets(
        client,
        config["checkpoint_bucket"],
        config["checkpoint_key"],
        model_assets_dir(config["checkpoint_bucket"], config["checkpoint_key"]),
    )
    result = build_training_bundle(
        BuildRequest(
            training_run_id=run_id,
            flyte_job_id=config["flyte_job_id"],
            conditioning_batch_id=config["conditioning_batch_id"],
            caption_version=config["caption_version"],
            input_bucket=config["input_bucket"],
            output_bucket=output_bucket,
            output_prefix=output_prefix,
            tokenizer_dir=assets.text_tokenizer,
            work_dir=work / "dataset",
            resize_mode=resize_mode,
        )
    )
    check_recipe_lidar_fps(recipe_lidar_fps(), result.contract)
    strata = bundle_strata(result.bundle_dir)

    checkpoints_dir = local_checkpoints_dir(run_id)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    resumed = download_oci_resume(client, config) if config.get("resume_from_oci") else None

    cmd = build_train_cmd(config, assets, strata, wandb_mode(work))
    env = {**os.environ, **training_env(assets, result.bundle_dir, run_id)}
    uploader = CheckpointUploader(
        client, checkpoints_dir, output_bucket, output_prefix, already_uploaded={resumed} if resumed else None
    )
    uploader.start()
    log_path = work / "console.log"
    logger.info("Running: %s", " ".join(cmd))
    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            returncode = subprocess.run(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=_repo_root()
            ).returncode
    finally:
        uploader.stop()

    if returncode != 0 or uploader.error is not None:
        try:
            upload_file(client, log_path, output_bucket, f"{output_prefix}/_debug/console.log")
        except Exception:  # noqa: BLE001 - the training error below is the one to report
            logger.exception("Could not upload console.log")
        client.put_object(Body=b"", Bucket=output_bucket, Key=f"{output_prefix}/failed.txt")
        if returncode != 0:
            raise RuntimeError(f"torchrun exited with code {returncode}")
        raise RuntimeError("checkpoint upload failed") from uploader.error

    # The last save can land after the uploader's final poll.
    uploader.upload_latest()
    client.put_object(Body=b"", Bucket=output_bucket, Key=f"{output_prefix}/succeed.txt")
    logger.info("Post-training run %s complete", run_id)


def _repo_root() -> Path:
    """Folder that contains ``cosmos_framework/``; TRAIN_CONFIG is relative to it."""
    import cosmos_framework

    return Path(cosmos_framework.__file__).resolve().parent.parent


def run(config: dict[str, Any]) -> None:
    """Lilypad entrypoint.

    Required config keys (set per run by SubmitFinetuningJob):
        training_run_id, flyte_job_id, conditioning_batch_id, caption_version,
        input_bucket, output_bucket, output_prefix (finetuning_jobs/<run>),
        checkpoint_bucket, checkpoint_key (the model_assets prefix).

    Optional:
        num_gpus (8), context_parallel_size and fsdp_shard_size (default num_gpus),
        max_iter (10000), save_iter (500), grad_accum_iter, warmup_steps,
        learning_rate, clip_norm (recipe values when unset), extra_overrides
        (list of Hydra override strings), resize_mode ("center_crop" or
        "direct_resize", default "center_crop"), resume_from_oci (false),
        dcp_async_save (false).
    """
    import ray

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    num_gpus = int(config.get("num_gpus", 8))
    ray.init(address="auto")
    logger.info("Dispatching post-training run %s to a GPU worker (num_gpus=%d)", config["training_run_id"], num_gpus)
    ray.get(ray.remote(run_on_worker).options(num_gpus=num_gpus).remote(config))
    logger.info("Post-training run complete.")
