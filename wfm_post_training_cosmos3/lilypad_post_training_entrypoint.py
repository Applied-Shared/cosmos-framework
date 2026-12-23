# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Lilypad entrypoint for Cosmos 3 Transfer-Auto post-training.

The applied3 workload config is
``adp/services/wfm/lilypad_workload_configs/cosmos3_transfer_auto_post_training.yaml``
(single-node 8 GPUs) or
``adp/services/wfm/lilypad_workload_configs/cosmos3_transfer_auto_post_training_2node.yaml``
(multi-node 16 GPUs across 2x B200 nodes with RDMA).
It has the same config keys as the Cosmos 2.5 workload
(``cosmos-transfer2.5/wfm_post_training/lilypad_post_training_entrypoint.py``),
and this file follows the 2.5 entrypoint's steps:

1. Download the training model assets (``checkpoint_bucket``/``checkpoint_key``,
   built by ``model_assets``) into the worker cache. They are kept across runs.
2. Build the training bundle with ``build_training_bundle`` (data from the
   conditioning batch; T8).
3. Check that the recipe's LiDAR rate equals the bundle contract's.
4. Run NVIDIA's ``transfer_auto_phase4`` recipe as a direct fine-tune from the
   released weights, with ``torchrun`` (single-node or multi-node via Ray
   ``STRICT_SPREAD`` placement group).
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

# Written into checkpoints/<iter>/ in OCI once every node has uploaded its
# local DCP shards for that iteration.
UPLOAD_COMPLETE_FILE = "_upload_complete.json"
DEFAULT_MASTER_PORT = 12341

# Keys the Go helper always sends that this recipe does not use. The recipe
# has no validation sampling (trainer.run_validation=False).
UNUSED_KEYS = ("sample_every_n",)


def resolve_topology(config: dict[str, Any]) -> tuple[int, int]:
    """Return ``(nnodes, nproc_per_node)`` from ``num_gpus`` and ``gpus_per_node``.

    Single-node runs use ``num_gpus <= gpus_per_node`` (e.g. 8 on one b200.8).
    Multi-node runs require ``num_gpus`` to be a positive multiple of
    ``gpus_per_node`` (e.g. ``num_gpus=16, gpus_per_node=8`` -> ``(2, 8)``).
    """
    num_gpus = int(config.get("num_gpus", 8))
    gpus_per_node = int(config.get("gpus_per_node", 8))
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be positive, got {num_gpus}")
    if gpus_per_node <= 0:
        raise ValueError(f"gpus_per_node must be positive, got {gpus_per_node}")
    if num_gpus <= gpus_per_node:
        return 1, num_gpus
    if num_gpus % gpus_per_node != 0:
        raise ValueError(f"multi-node num_gpus ({num_gpus}) must be divisible by gpus_per_node ({gpus_per_node})")
    return num_gpus // gpus_per_node, gpus_per_node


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


def build_train_cmd(
    config: dict[str, Any],
    assets: ModelAssets,
    strata: set[str],
    wandb_mode: str,
    *,
    nnodes: int | None = None,
    node_rank: int = 0,
    master_addr: str | None = None,
    master_port: int = DEFAULT_MASTER_PORT,
) -> list[str]:
    """Build the torchrun command for a direct fine-tune from the released weights.

    Follows NVIDIA's "fresh direct fine-tune from released Transfer-Auto"
    settings (docs/training_transfer_auto.md): phase 4, the converted weights
    as ``checkpoint.load_path``, no training state, a fresh EMA. The DCP has
    regular weights only, so ``net_ema.`` is skipped on load.

    On multi-node runs (``nnodes > 1``), emits ``--nnodes``, ``--node-rank``,
    ``--master-addr``, and ``--master-port``. Defaults ``context_parallel_size``
    and ``fsdp_shard_size`` to ``nproc_per_node`` (keeping both intra-node
    NVLink for HSDP unless explicitly overridden, e.g. ``fsdp_shard_size=16``).
    """
    resolved_nnodes, nproc_per_node = resolve_topology(config)
    effective_nnodes = resolved_nnodes if nnodes is None else int(nnodes)
    if effective_nnodes < 1:
        raise ValueError(f"nnodes must be >= 1, got {effective_nnodes}")
    if node_rank < 0 or node_rank >= effective_nnodes:
        raise ValueError(f"node_rank ({node_rank}) must be in [0, {effective_nnodes})")

    cp = int(config.get("context_parallel_size") or nproc_per_node)
    fsdp = int(config.get("fsdp_shard_size") or nproc_per_node)
    if effective_nnodes == 1:
        launcher = [
            "torchrun",
            f"--nproc-per-node={nproc_per_node}",
            f"--master-port={master_port}",
        ]
    else:
        if not master_addr:
            raise ValueError("master_addr is required when nnodes > 1")
        launcher = [
            "torchrun",
            f"--nnodes={effective_nnodes}",
            f"--node-rank={node_rank}",
            f"--nproc-per-node={nproc_per_node}",
            f"--master-addr={master_addr}",
            f"--master-port={master_port}",
        ]

    cmd = [
        *launcher,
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


def training_env(
    assets: ModelAssets,
    bundle_dir: Path,
    training_run_id: str,
    *,
    multinode: bool = False,
) -> dict[str, str]:
    """Environment variables NVIDIA's recipe reads (transfer_auto_recipes.py)."""
    env = {
        "COSMOS_TRANSFER_AUTO_LOCAL_BUNDLE": str(bundle_dir),
        "COSMOS_TRANSFER_AUTO_VIDEO_VAE": str(assets.video_vae),
        "COSMOS_TRANSFER_AUTO_LIDAR_VAE": str(assets.lidar_vae),
        # Phase 4's default load_path; build_train_cmd overrides it with the same path.
        "COSMOS_TRANSFER_AUTO_PHASE3_CHECKPOINT": str(assets.dcp),
        "IMAGINAIRE_OUTPUT_ROOT": str(imaginaire_output_root(training_run_id)),
    }
    if multinode and not os.environ.get("GLOO_SOCKET_IFNAME"):
        # Match Lilypad's NCCL_SOCKET_IFNAME (eth0) so torchrun/Gloo rendezvous
        # does not bind one of the Multus RDMA ipvlan sub-interfaces.
        env["GLOO_SOCKET_IFNAME"] = os.environ.get("NCCL_SOCKET_IFNAME", "eth0")
    return env


def download_oci_resume(client: Any, config: dict[str, Any]) -> str | None:
    """Download the newest ``<output_prefix>/checkpoints/iter_*`` for a same-run resume.

    When multi-node ``_upload_complete.json`` markers exist, prefers the newest
    checkpoint carrying that marker so a partial upload interrupted mid-run is
    skipped. Falls back to the newest ``iter_*`` prefix when no marker exists
    (single-node checkpoints).

    The trainer resumes the full state from ``latest_checkpoint.txt`` in the
    local checkpoint folder, before ``checkpoint.load_path`` is considered.
    """
    bucket = config["output_bucket"]
    prefix = f"{config['output_prefix'].rstrip('/')}/checkpoints/"
    paginator = client.get_paginator("list_objects_v2")
    iter_names: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for common in page.get("CommonPrefixes", []):
            name = common["Prefix"][len(prefix) :].rstrip("/")
            if name.startswith("iter_"):
                iter_names.append(name)
    if not iter_names:
        logger.info("No checkpoints under s3://%s/%s", bucket, prefix)
        return None

    iter_names = sorted(set(iter_names))
    objects_by_iter: dict[str, list[str]] = {}
    completed_iters: list[str] = []
    for name in iter_names:
        keys: list[str] = []
        has_marker = False
        for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}{name}/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key == f"{prefix}{name}/{UPLOAD_COMPLETE_FILE}":
                    has_marker = True
                else:
                    keys.append(key)
        objects_by_iter[name] = keys
        if has_marker:
            completed_iters.append(name)

    if completed_iters:
        latest = completed_iters[-1]
        if latest != iter_names[-1]:
            logger.warning(
                "Skipping incomplete checkpoint(s) after %s (missing %s): %s",
                latest,
                UPLOAD_COMPLETE_FILE,
                [name for name in iter_names if name > latest],
            )
    else:
        latest = iter_names[-1]

    local_dir = local_checkpoints_dir(config["training_run_id"])
    for key in objects_by_iter[latest]:
        dest = local_dir / key[len(prefix) :]
        dest.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(dest))
    (local_dir / "latest_checkpoint.txt").write_text(latest + "\n", encoding="utf-8")
    logger.info("Resuming from s3://%s/%s%s", bucket, prefix, latest)
    return latest


class CheckpointCoordinator:
    """Tracks saved iterations across nodes and signals when all nodes finish uploading."""

    def __init__(self, nnodes: int, already_uploaded: set[str] | None = None):
        self._nnodes = nnodes
        self._ready: list[str] = []
        self._uploaded_by_iter: dict[str, set[int]] = {}
        self._already_uploaded: set[str] = set(already_uploaded or ())

    def mark_already_uploaded(self, iter_name: str) -> None:
        self._already_uploaded.add(iter_name)

    def mark_ready(self, iter_name: str) -> None:
        if iter_name in self._already_uploaded:
            return
        if iter_name not in self._ready:
            self._ready.append(iter_name)
            self._ready.sort()

    def ready_iters(self) -> list[str]:
        return list(self._ready)

    def mark_uploaded(self, iter_name: str, node_rank: int) -> bool:
        """Record that ``node_rank`` uploaded ``iter_name``; return True once all nodes have."""
        nodes = self._uploaded_by_iter.setdefault(iter_name, set())
        already_complete = len(nodes) >= self._nnodes
        nodes.add(node_rank)
        return (not already_complete) and len(nodes) >= self._nnodes


class _RayCoordinatorProxy:
    """Thin client wrapper around a Ray ``CheckpointCoordinator`` actor."""

    def __init__(self, actor: Any):
        self._actor = actor

    def mark_ready(self, iter_name: str) -> None:
        import ray

        ray.get(self._actor.mark_ready.remote(iter_name))

    def ready_iters(self) -> list[str]:
        import ray

        return ray.get(self._actor.ready_iters.remote())

    def mark_uploaded(self, iter_name: str, node_rank: int) -> bool:
        import ray

        return ray.get(self._actor.mark_uploaded.remote(iter_name, node_rank))


class CheckpointUploader:
    """Upload each new checkpoint iteration, then delete the older local ones.

    One Cosmos 3 checkpoint (model, EMA and Adam state of 15.75B parameters)
    is estimated at 190-250 GB, so only the newest one stays on the worker
    disk (it is the one a same-run resume needs).

    In multi-node runs, ``node_rank == 0`` watches ``latest_checkpoint.txt``
    (written by global rank 0 after PyTorch DCP's barrier) and announces each
    saved iteration to ``coordinator``. Every node uploads its own local shard
    files under ``checkpoints/<iter>/``; the last node to finish writes
    ``_upload_complete.json`` so ``download_oci_resume`` never loads a partial
    multi-node checkpoint.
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
        node_rank: int = 0,
        nnodes: int = 1,
        coordinator: Any = None,
    ):
        self._client = client
        self._dir = checkpoints_dir
        self._bucket = bucket
        self._prefix = output_prefix.rstrip("/")
        self._poll_s = poll_s
        self._node_rank = node_rank
        self._nnodes = nnodes
        self._coordinator = coordinator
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

    def announce_local_latest(self) -> None:
        """If node 0 sees a new ``latest_checkpoint.txt``, announce it to the coordinator."""
        if self._coordinator is None or self._node_rank != 0:
            return
        latest = read_latest_checkpoint_iter(self._dir)
        if latest is not None and latest not in self.uploaded:
            self._coordinator.mark_ready(latest)

    def _prune_old(self, keep: str) -> None:
        for old in self._dir.glob("iter_*"):
            if old.is_dir() and old.name != keep and old.name in self.uploaded:
                shutil.rmtree(old)
                logger.info("Deleted local checkpoint %s (uploaded)", old.name)

    def upload_latest(self) -> None:
        if self._coordinator is None:
            latest = read_latest_checkpoint_iter(self._dir)
            if latest is None or latest in self.uploaded or not (self._dir / latest).is_dir():
                return
            key_prefix = f"{self._prefix}/checkpoints/{latest}"
            logger.info("Uploading checkpoint %s to s3://%s/%s/", latest, self._bucket, key_prefix)
            upload_directory(self._client, self._dir / latest, self._bucket, key_prefix, logger)
            self.uploaded.add(latest)
            self._prune_old(latest)
            return

        self.announce_local_latest()
        for iter_name in self._coordinator.ready_iters():
            if iter_name in self.uploaded:
                continue
            local_iter_dir = self._dir / iter_name
            key_prefix = f"{self._prefix}/checkpoints/{iter_name}"
            if local_iter_dir.is_dir():
                logger.info(
                    "Node %d/%d uploading checkpoint %s to s3://%s/%s/",
                    self._node_rank,
                    self._nnodes,
                    iter_name,
                    self._bucket,
                    key_prefix,
                )
                upload_directory(self._client, local_iter_dir, self._bucket, key_prefix, logger)
            self.uploaded.add(iter_name)
            self._prune_old(iter_name)
            if self._coordinator.mark_uploaded(iter_name, self._node_rank):
                marker = json.dumps({"nnodes": self._nnodes, "uploaded_nodes": list(range(self._nnodes))}).encode(
                    "utf-8"
                )
                marker_key = f"{key_prefix}/{UPLOAD_COMPLETE_FILE}"
                self._client.put_object(
                    Body=marker,
                    Bucket=self._bucket,
                    Key=marker_key,
                    ContentType="application/json",
                )
                logger.info("Marked checkpoint %s complete at s3://%s/%s", iter_name, self._bucket, marker_key)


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
    """All steps for a single-node run; runs on one GPU worker."""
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


class _MultiNodeWorker:
    """Stateful per-node worker driven by ``run_multinode`` via a Ray actor."""

    def __init__(self, node_rank: int, nnodes: int, config: dict[str, Any], coordinator_actor: Any):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        self._node_rank = node_rank
        self._nnodes = nnodes
        self._config = config
        self._coordinator = _RayCoordinatorProxy(coordinator_actor)
        self._client = make_plain_client()
        self._run_id = config["training_run_id"]
        self._output_bucket = config["output_bucket"]
        self._output_prefix = config["output_prefix"].rstrip("/")
        self._work = worker_dir(self._run_id)
        self._assets: ModelAssets | None = None
        self._bundle_dir: Path | None = None
        self._strata: set[str] | None = None
        self._resumed: str | None = None
        self._uploader: CheckpointUploader | None = None
        self._log_path = self._work / f"console_node{node_rank}.log"

    def node_ip(self) -> str:
        import ray

        return str(ray.util.get_node_ip_address())

    def prepare(self) -> str | None:
        """Stage model assets, local dataset bundle, and resume checkpoint on this node."""
        resize_mode = resolve_resize_mode(self._config)
        if self._node_rank == 0:
            for key in UNUSED_KEYS:
                if key in self._config:
                    logger.info("Config key %s is not used by the Transfer-Auto recipe", key)
        self._work.mkdir(parents=True, exist_ok=True)
        self._assets = download_assets(
            self._client,
            self._config["checkpoint_bucket"],
            self._config["checkpoint_key"],
            model_assets_dir(self._config["checkpoint_bucket"], self._config["checkpoint_key"]),
        )
        result = build_training_bundle(
            BuildRequest(
                training_run_id=self._run_id,
                flyte_job_id=self._config["flyte_job_id"],
                conditioning_batch_id=self._config["conditioning_batch_id"],
                caption_version=self._config["caption_version"],
                input_bucket=self._config["input_bucket"],
                output_bucket=self._output_bucket,
                output_prefix=self._output_prefix,
                tokenizer_dir=self._assets.text_tokenizer,
                work_dir=self._work / "dataset",
                resize_mode=resize_mode,
            ),
            upload_metadata=(self._node_rank == 0),
        )
        check_recipe_lidar_fps(recipe_lidar_fps(), result.contract)
        self._bundle_dir = result.bundle_dir
        self._strata = bundle_strata(result.bundle_dir)

        checkpoints_dir = local_checkpoints_dir(self._run_id)
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self._resumed = download_oci_resume(self._client, self._config) if self._config.get("resume_from_oci") else None
        logger.info(
            "Node %d/%d prepared (resumed=%s, strata=%s)",
            self._node_rank,
            self._nnodes,
            self._resumed,
            sorted(self._strata),
        )
        return self._resumed

    def setup_wandb(self) -> str:
        """Initialize W&B credentials on node 0 only and return the mode string."""
        if self._node_rank != 0:
            return "disabled"
        return wandb_mode(self._work)

    def train(self, master_addr: str, master_port: int, mode: str) -> None:
        assert self._assets is not None and self._bundle_dir is not None and self._strata is not None
        checkpoints_dir = local_checkpoints_dir(self._run_id)
        self._uploader = CheckpointUploader(
            self._client,
            checkpoints_dir,
            self._output_bucket,
            self._output_prefix,
            already_uploaded={self._resumed} if self._resumed else None,
            node_rank=self._node_rank,
            nnodes=self._nnodes,
            coordinator=self._coordinator,
        )
        cmd = build_train_cmd(
            self._config,
            self._assets,
            self._strata,
            mode,
            nnodes=self._nnodes,
            node_rank=self._node_rank,
            master_addr=master_addr,
            master_port=master_port,
        )
        env = {**os.environ, **training_env(self._assets, self._bundle_dir, self._run_id, multinode=True)}
        self._uploader.start()
        logger.info("Node %d/%d running: %s", self._node_rank, self._nnodes, " ".join(cmd))
        try:
            with open(self._log_path, "w", encoding="utf-8") as log_file:
                returncode = subprocess.run(
                    cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=_repo_root()
                ).returncode
        finally:
            self._uploader.stop()

        if returncode != 0 or self._uploader.error is not None:
            self.upload_debug_log()
            if returncode != 0:
                raise RuntimeError(f"node {self._node_rank} torchrun exited with code {returncode}")
            raise RuntimeError(f"node {self._node_rank} checkpoint upload failed") from self._uploader.error

        # Announce any final checkpoint written right before exit so every node
        # sees it during finalize_uploads().
        self._uploader.announce_local_latest()

    def finalize_uploads(self) -> None:
        if self._uploader is None:
            return
        self._uploader.upload_latest()

    def upload_debug_log(self) -> None:
        if not self._log_path.is_file():
            return
        try:
            upload_file(
                self._client,
                self._log_path,
                self._output_bucket,
                f"{self._output_prefix}/_debug/console_node{self._node_rank}.log",
            )
            if self._node_rank == 0:
                upload_file(
                    self._client,
                    self._log_path,
                    self._output_bucket,
                    f"{self._output_prefix}/_debug/console.log",
                )
        except Exception:  # noqa: BLE001 - best-effort debug log upload
            logger.exception("Node %d could not upload debug console log", self._node_rank)


def run_multinode(config: dict[str, Any], nnodes: int, nproc_per_node: int) -> None:
    """Coordinate a multi-node ``torchrun`` job across ``nnodes`` GPU workers."""
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    run_id = config["training_run_id"]
    output_bucket = config["output_bucket"]
    output_prefix = config["output_prefix"].rstrip("/")
    master_port = int(config.get("master_port", DEFAULT_MASTER_PORT))
    worker_cpus = 1

    logger.info(
        "Reserving STRICT_SPREAD placement group for run %s: %d nodes x %d GPUs",
        run_id,
        nnodes,
        nproc_per_node,
    )
    pg = placement_group([{"CPU": worker_cpus, "GPU": nproc_per_node} for _ in range(nnodes)], strategy="STRICT_SPREAD")
    ray.get(pg.ready())

    CoordinatorActor = ray.remote(CheckpointCoordinator)
    WorkerActor = ray.remote(_MultiNodeWorker)

    coordinator = CoordinatorActor.remote(nnodes)
    workers = [
        WorkerActor.options(
            num_cpus=worker_cpus,
            num_gpus=nproc_per_node,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=rank,
            ),
        ).remote(rank, nnodes, config, coordinator)
        for rank in range(nnodes)
    ]

    try:
        # Phase 1: Stage assets, dataset bundle, and any resume checkpoint on
        # every node BEFORE torchrun starts, avoiding rendezvous timeouts.
        resumed_per_node = ray.get([w.prepare.remote() for w in workers])
        if len(set(resumed_per_node)) > 1:
            raise RuntimeError(f"nodes resolved different resume checkpoints: {resumed_per_node}")
        if resumed_per_node[0]:
            ray.get(coordinator.mark_already_uploaded.remote(resumed_per_node[0]))

        master_addr = ray.get(workers[0].node_ip.remote())
        mode = ray.get(workers[0].setup_wandb.remote())
        logger.info("Launching %d-node torchrun (master=%s:%d, wandb=%s)", nnodes, master_addr, master_port, mode)

        # Phase 2: Run torchrun on all nodes concurrently; fail fast if any node errors.
        pending = [w.train.remote(master_addr, master_port, mode) for w in workers]
        while pending:
            done, pending = ray.wait(pending, num_returns=1)
            ray.get(done)

        # Phase 3: Flush final checkpoint shards from every node before marking success.
        ray.get([w.finalize_uploads.remote() for w in workers])
    except Exception:
        for worker in workers:
            try:
                ray.get(worker.upload_debug_log.remote(), timeout=30)
            except Exception:  # noqa: BLE001 - best-effort log capture from surviving workers
                logger.exception("Failed to collect debug log from a worker")
            finally:
                ray.kill(worker, no_restart=True)
        try:
            make_plain_client().put_object(Body=b"", Bucket=output_bucket, Key=f"{output_prefix}/failed.txt")
        except Exception:  # noqa: BLE001
            logger.exception("Could not write failed.txt")
        raise
    finally:
        remove_placement_group(pg)

    make_plain_client().put_object(Body=b"", Bucket=output_bucket, Key=f"{output_prefix}/succeed.txt")
    logger.info("Multi-node post-training run %s complete (%d nodes)", run_id, nnodes)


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
        num_gpus (8), gpus_per_node (8), master_port (12341),
        context_parallel_size and fsdp_shard_size (default nproc_per_node),
        max_iter (10000), save_iter (500), grad_accum_iter, warmup_steps,
        learning_rate, clip_norm (recipe values when unset), extra_overrides
        (list of Hydra override strings), resize_mode ("center_crop" or
        "direct_resize", default "center_crop"), resume_from_oci (false),
        dcp_async_save (false).
    """
    import ray

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    nnodes, nproc_per_node = resolve_topology(config)
    ray.init(address="auto")
    if nnodes == 1:
        logger.info(
            "Dispatching post-training run %s to a GPU worker (num_gpus=%d)",
            config["training_run_id"],
            nproc_per_node,
        )
        ray.get(ray.remote(run_on_worker).options(num_gpus=nproc_per_node).remote(config))
    else:
        run_multinode(config, nnodes, nproc_per_node)
    logger.info("Post-training run complete.")
