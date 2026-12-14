"""Export a Cosmos 3 Transfer-Auto DCP training checkpoint to inference HF format.

Wraps ``python -m cosmos_framework.scripts.export_model`` with the joint
Transfer-Auto export flags and handles OCI download/upload so any saved
``checkpoints/iter_XXXXXXXXX/`` directory can be exported for serving in Dana.

Supports two invocation modes:
- Lilypad entrypoint: ``wfm_inference.export_transfer_auto_checkpoint.run(config)``
- CLI: ``python -m wfm_inference.export_transfer_auto_checkpoint ...``
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import botocore.config
import yaml

from wfm_inference.lilypad_entrypoint import _endpoint_for_region

logger = logging.getLogger(__name__)

EXPORT_COMPLETION_MARKER = "checkpoint.json"
TRANSFER_AUTO_PER_VIEW_CAPTION_TASK = "av_joint_camera_lidar_transfer"
DEFAULT_EXPERIMENT = "transfer_auto_phase4"
TRAIN_CONFIG_MODULE = "cosmos_framework/configs/simulation/config.py"

PHASE_CHECKPOINT_ENV_VARS = (
    "COSMOS_TRANSFER_AUTO_NANO_DCP",
    "COSMOS_TRANSFER_AUTO_PHASE1_CHECKPOINT",
    "COSMOS_TRANSFER_AUTO_PHASE2_CHECKPOINT",
    "COSMOS_TRANSFER_AUTO_PHASE3_CHECKPOINT",
)

_OCI_BOTO_CONFIG = botocore.config.Config(
    s3={"payload_signing_enabled": True},
    request_checksum_calculation="when_required",
    response_checksum_validation="when_required",
)


@dataclass(frozen=True)
class ExportConfig:
    """Parameters for exporting one Transfer-Auto DCP iteration to HF format."""

    dcp_bucket: str
    dcp_prefix: str
    output_bucket: str
    output_prefix: str
    config_bucket: str | None = None
    config_key: str | None = None
    assets_bucket: str | None = None
    assets_key: str | None = None
    dcp_region: str | None = None
    output_region: str | None = None
    use_ema_weights: bool = True
    bundle_lidar_vae: bool = True
    verify: bool = False
    experiment: str = DEFAULT_EXPERIMENT
    num_gpus: int = 1


@dataclass(frozen=True)
class StagedAssets:
    """Local paths to Transfer-Auto VAE and tokenizer assets downloaded from OCI."""

    video_vae_path: Path
    lidar_vae_path: Path
    bundle_dir: Path


def make_s3_client(region: str | None = None) -> Any:
    """Create a fresh OCI S3-compat boto3 client for ``region``."""
    base_endpoint = os.environ["AWS_ENDPOINT_URL_S3"]
    default_region = os.environ["AWS_DEFAULT_REGION"]
    return boto3.session.Session().client(
        "s3",
        endpoint_url=_endpoint_for_region(base_endpoint, region),
        region_name=region or default_region,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=_OCI_BOTO_CONFIG,
    )


def build_export_cmd(
    checkpoint_dir: Path,
    config_file: Path,
    output_dir: Path,
    *,
    use_ema_weights: bool = True,
    bundle_lidar_vae: bool = True,
    verify: bool = False,
) -> list[str]:
    """Build the ``cosmos_framework.scripts.export_model`` command for Transfer-Auto."""
    cmd = [
        sys.executable,
        "-m",
        "cosmos_framework.scripts.export_model",
        "--checkpoint-path",
        str(checkpoint_dir),
        "--config-file",
        str(config_file),
        "--use-ema-weights" if use_ema_weights else "--no-use-ema-weights",
        "--no-vit",
        "--student-only-checkpoint-metadata",
        "--per-view-captions",
        "on",
        "--per-view-caption-task",
        TRANSFER_AUTO_PER_VIEW_CAPTION_TASK,
        "-o",
        str(output_dir),
    ]
    if bundle_lidar_vae:
        cmd.append("--bundle-lidar-vae")
    if verify:
        cmd.append("--verify")
    return cmd


def validate_export_dir(output_dir: Path) -> list[Path]:
    """Validate that an export directory contains required artifacts and return files to upload.

    ``checkpoint.json`` is returned last so uploading in order makes it an
    atomic completion marker in OCI.
    """
    marker = output_dir / EXPORT_COMPLETION_MARKER
    config_json = output_dir / "config.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Export missing completion marker: {marker}")
    if not config_json.is_file():
        raise FileNotFoundError(f"Export missing model config: {config_json}")
    safetensors = list(output_dir.glob("*.safetensors"))
    if not safetensors:
        raise FileNotFoundError(f"Export contains no .safetensors files in {output_dir}")

    all_files = sorted(path for path in output_dir.rglob("*") if path.is_file())
    ordered = [path for path in all_files if path != marker]
    ordered.append(marker)
    return ordered


def download_dcp_model(client: Any, bucket: str, prefix: str, dest_dir: Path) -> Path:
    """Download only the ``model/`` subtree of a DCP iteration directory from OCI.

    Optimizer, scheduler, trainer, and dataloader states are skipped because
    ``export_model`` only reads ``<checkpoint_dir>/model/``.
    """
    normalized = prefix.rstrip("/")
    model_prefix = normalized if normalized.endswith("/model") else f"{normalized}/model"
    paginator = client.get_paginator("list_objects_v2")
    downloaded = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{model_prefix}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative = key[len(model_prefix) :].lstrip("/")
            if not relative:
                continue
            target = dest_dir / "model" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(target))
            downloaded += 1
    if downloaded == 0:
        raise FileNotFoundError(f"No DCP model files found under s3://{bucket}/{model_prefix}/")
    logger.info("Downloaded %d DCP model file(s) from s3://%s/%s/", downloaded, bucket, model_prefix)
    return dest_dir


def download_prefix(client: Any, bucket: str, prefix: str, dest_dir: Path) -> int:
    """Download all objects under ``s3://{bucket}/{prefix}/`` into ``dest_dir``."""
    normalized = prefix.rstrip("/")
    paginator = client.get_paginator("list_objects_v2")
    downloaded = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{normalized}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative = key[len(normalized) :].lstrip("/")
            if not relative:
                continue
            target = dest_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(target))
            downloaded += 1
    return downloaded


def stage_model_assets(client: Any, bucket: str, assets_key: str, dest_dir: Path) -> StagedAssets:
    """Download Transfer-Auto VAEs and text tokenizer into ``dest_dir`` (skipping ``dcp/``)."""
    assets_prefix = assets_key.rstrip("/")
    bundle_dir = dest_dir / "bundle"
    tokenizer_dir = bundle_dir / "resources" / "tokenizer"

    lidar_count = download_prefix(client, bucket, f"{assets_prefix}/lidar_vae", dest_dir / "lidar_vae")
    video_count = download_prefix(client, bucket, f"{assets_prefix}/wan2.2_vae", dest_dir / "wan2.2_vae")
    tokenizer_count = download_prefix(client, bucket, f"{assets_prefix}/text_tokenizer", tokenizer_dir)

    if lidar_count == 0:
        raise FileNotFoundError(f"No lidar_vae files under s3://{bucket}/{assets_prefix}/lidar_vae/")
    if video_count == 0:
        raise FileNotFoundError(f"No wan2.2_vae files under s3://{bucket}/{assets_prefix}/wan2.2_vae/")
    if tokenizer_count == 0:
        raise FileNotFoundError(f"No text_tokenizer files under s3://{bucket}/{assets_prefix}/text_tokenizer/")

    return StagedAssets(
        video_vae_path=dest_dir / "wan2.2_vae" / "Wan2.2_VAE.pth",
        lidar_vae_path=dest_dir / "lidar_vae" / "diffusion_pytorch_model.safetensors",
        bundle_dir=bundle_dir,
    )


def rebind_saved_config(config_path: Path, assets: StagedAssets) -> Path:
    """Rewrite worker-local VAE and bundle tokenizer paths in a saved ``config.yaml``."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in saved config {config_path}")

    tokenizer_dir = str(assets.bundle_dir / "resources" / "tokenizer")
    model_cfg = (data.get("model") or {}).get("config") or {}
    vlm_cfg = model_cfg.get("vlm_config") or {}
    tokenizer = vlm_cfg.get("tokenizer")
    if isinstance(tokenizer, dict):
        for field in ("directory", "pretrained_model_name"):
            if field in tokenizer:
                tokenizer[field] = tokenizer_dir
        if "bundle_dir" in tokenizer:
            tokenizer["bundle_dir"] = str(assets.bundle_dir)

    video_tokenizer = model_cfg.get("tokenizer")
    if isinstance(video_tokenizer, dict):
        for field in ("vae_path", "vae_pth"):
            if field in video_tokenizer:
                video_tokenizer[field] = str(assets.video_vae_path)

    lidar_tokenizer = model_cfg.get("lidar_tokenizer")
    if isinstance(lidar_tokenizer, dict):
        for field in ("vae_path", "vae_pth", "checkpoint_path", "pretrained_model_name"):
            if field in lidar_tokenizer:
                lidar_tokenizer[field] = str(assets.lidar_vae_path)

    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return config_path


def upload_export_dir(client: Any, output_dir: Path, bucket: str, output_prefix: str) -> int:
    """Upload a validated export directory to OCI with ``checkpoint.json`` last.

    Removes any pre-existing remote ``checkpoint.json`` first, deletes stale
    objects under ``output_prefix`` that are absent from the new export, then
    uploads all new files with ``checkpoint.json`` last.
    """
    files = validate_export_dir(output_dir)
    prefix = output_prefix.rstrip("/")
    if not prefix:
        raise ValueError("output_prefix must be non-empty")
    marker_key = f"{prefix}/{EXPORT_COMPLETION_MARKER}"
    planned_uploads = [
        (local_path, f"{prefix}/{local_path.relative_to(output_dir).as_posix()}")
        for local_path in files
    ]
    new_keys = {key for _, key in planned_uploads}

    client.delete_object(Bucket=bucket, Key=marker_key)

    stale_keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key not in new_keys:
                stale_keys.append(key)
    for stale_key in stale_keys:
        client.delete_object(Bucket=bucket, Key=stale_key)
    if stale_keys:
        logger.info("Deleted %d stale object(s) under s3://%s/%s/", len(stale_keys), bucket, prefix)

    for local_path, key in planned_uploads:
        client.upload_file(str(local_path), bucket, key)
    logger.info("Uploaded %d export file(s) to s3://%s/%s/", len(planned_uploads), bucket, prefix)
    return len(planned_uploads)


def build_render_config_env(
    dryrun_root: Path,
    assets: StagedAssets,
    checkpoint_dir: Path,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build environment variables required by ``train_experiment --dryrun`` for all phases."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        {
            "COSMOS_TRAINING": "1",
            "COSMOS_INTERNAL": "0",
            "IMAGINAIRE_OUTPUT_ROOT": str(dryrun_root),
            "COSMOS_TRANSFER_AUTO_VIDEO_VAE": str(assets.video_vae_path),
            "COSMOS_TRANSFER_AUTO_LIDAR_VAE": str(assets.lidar_vae_path),
            "COSMOS_TRANSFER_AUTO_LOCAL_BUNDLE": str(assets.bundle_dir),
        }
    )
    for env_var in PHASE_CHECKPOINT_ENV_VARS:
        env[env_var] = str(checkpoint_dir)
    return env


def render_transfer_auto_config(
    output_config_path: Path,
    *,
    assets: StagedAssets,
    checkpoint_dir: Path,
    experiment: str = DEFAULT_EXPERIMENT,
) -> Path:
    """Serialize the resolved Transfer-Auto training config to YAML for ``export_model``.

    Used when a training run uploaded ``checkpoints/iter_*`` to OCI without
    uploading the resolved ``config.yaml``.
    """
    dryrun_root = output_config_path.parent / "dryrun_out"
    env = build_render_config_env(dryrun_root, assets, checkpoint_dir)
    cmd = [
        sys.executable,
        "-m",
        "cosmos_framework.scripts.train_experiment",
        f"--config={TRAIN_CONFIG_MODULE}",
        "--dryrun",
        "--",
        f"experiment={experiment}",
        "job.name=export_config",
    ]
    subprocess.run(cmd, check=True, env=env)
    rendered = dryrun_root / "cosmos3" / "transfer_auto" / "export_config" / "config.yaml"
    if not rendered.is_file():
        raise FileNotFoundError(f"train_experiment --dryrun did not produce {rendered}")
    shutil.copy2(rendered, output_config_path)
    return output_config_path


def export_checkpoint(cfg: ExportConfig, *, work_dir: Path | None = None) -> None:
    """Download a Transfer-Auto DCP iteration, export to HF format, and upload to OCI."""
    dcp_client = make_s3_client(cfg.dcp_region)
    output_client = make_s3_client(cfg.output_region)

    with tempfile.TemporaryDirectory(dir=work_dir) as tmpdir:
        work = Path(tmpdir)
        local_iter_dir = download_dcp_model(dcp_client, cfg.dcp_bucket, cfg.dcp_prefix, work / "dcp_iter")

        if not cfg.assets_bucket or not cfg.assets_key:
            raise ValueError(
                "assets_bucket and assets_key are required to stage the local text tokenizer "
                "and video/LiDAR VAEs needed by export_model."
            )
        assets = stage_model_assets(dcp_client, cfg.assets_bucket, cfg.assets_key, work / "model_assets")

        if cfg.config_key:
            config_bucket = cfg.config_bucket or cfg.dcp_bucket
            config_file = work / "config.yaml"
            dcp_client.download_file(config_bucket, cfg.config_key, str(config_file))
            rebind_saved_config(config_file, assets)
        else:
            config_file = render_transfer_auto_config(
                work / "config.yaml",
                assets=assets,
                checkpoint_dir=local_iter_dir,
                experiment=cfg.experiment,
            )

        export_dir = work / "exported_hf"
        cmd = build_export_cmd(
            local_iter_dir,
            config_file,
            export_dir,
            use_ema_weights=cfg.use_ema_weights,
            bundle_lidar_vae=cfg.bundle_lidar_vae,
            verify=cfg.verify,
        )
        logger.info("Running export: %s", " ".join(cmd))
        env = {**os.environ, "COSMOS_TRAINING": "1", "COSMOS_INTERNAL": "0"}
        subprocess.run(cmd, check=True, env=env)
        upload_export_dir(output_client, export_dir, cfg.output_bucket, cfg.output_prefix)


def run(config: dict[str, Any]) -> None:
    """Lilypad entrypoint for exporting a Cosmos 3 Transfer-Auto DCP checkpoint."""
    import ray

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    export_cfg = ExportConfig(
        dcp_bucket=config["dcp_bucket"],
        dcp_prefix=config["dcp_prefix"],
        output_bucket=config["output_bucket"],
        output_prefix=config["output_prefix"],
        config_bucket=config.get("config_bucket"),
        config_key=config.get("config_key"),
        assets_bucket=config.get("assets_bucket"),
        assets_key=config.get("assets_key"),
        dcp_region=config.get("dcp_region"),
        output_region=config.get("output_region"),
        use_ema_weights=config.get("use_ema_weights", True),
        bundle_lidar_vae=config.get("bundle_lidar_vae", True),
        verify=config.get("verify", False),
        experiment=config.get("experiment", DEFAULT_EXPERIMENT),
        num_gpus=config.get("num_gpus", 1),
    )

    @ray.remote
    def _run_remote(remote_cfg: ExportConfig) -> None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        export_checkpoint(remote_cfg)

    ray.init(address="auto")
    ray.get(_run_remote.options(num_gpus=export_cfg.num_gpus).remote(export_cfg))


def _parse_args(argv: list[str] | None = None) -> ExportConfig:
    parser = argparse.ArgumentParser(description="Export a Cosmos 3 Transfer-Auto DCP checkpoint to HF format.")
    parser.add_argument("--dcp-bucket", required=True)
    parser.add_argument("--dcp-prefix", required=True, help="OCI prefix of iter_XXXXXXXXX (or iter_XXXXXXXXX/model)")
    parser.add_argument("--output-bucket", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--config-bucket")
    parser.add_argument("--config-key")
    parser.add_argument("--assets-bucket", required=True)
    parser.add_argument("--assets-key", required=True)
    parser.add_argument("--dcp-region")
    parser.add_argument("--output-region")
    parser.add_argument("--no-ema-weights", action="store_true")
    parser.add_argument("--no-bundle-lidar-vae", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parsed = parser.parse_args(argv)
    return ExportConfig(
        dcp_bucket=parsed.dcp_bucket,
        dcp_prefix=parsed.dcp_prefix,
        output_bucket=parsed.output_bucket,
        output_prefix=parsed.output_prefix,
        config_bucket=parsed.config_bucket,
        config_key=parsed.config_key,
        assets_bucket=parsed.assets_bucket,
        assets_key=parsed.assets_key,
        dcp_region=parsed.dcp_region,
        output_region=parsed.output_region,
        use_ema_weights=not parsed.no_ema_weights,
        bundle_lidar_vae=not parsed.no_bundle_lidar_vae,
        verify=parsed.verify,
        experiment=parsed.experiment,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    export_checkpoint(_parse_args())
