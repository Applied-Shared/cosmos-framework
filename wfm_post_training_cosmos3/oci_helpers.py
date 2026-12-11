# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""OCI S3 helpers, ported from the Cosmos 2.5 ``wfm_post_training/oci_helpers.py``.

The 2.5 package ships in the cosmos-transfer2.5 image, so it cannot be imported
here. Keep these functions the same as the 2.5 ones.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import botocore.config

if TYPE_CHECKING:
    import boto3

# OCI S3-compat requires payload signing and disables the default AWS SDK v4
# checksum headers that OCI doesn't support.
OCI_BOTO_CONFIG = botocore.config.Config(
    s3={"payload_signing_enabled": True},
    request_checksum_calculation="when_required",
    response_checksum_validation="when_required",
)

# Persistent folder on the worker node (same as Cosmos 2.5).
WORKER_CACHE_DIR = Path("/tmp/wfm_worker_cache")

_THREAD_LOCAL = threading.local()


def _worker_client() -> "boto3.client":
    """Return a thread-local OCI client; boto3 clients are not thread-safe."""
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = make_plain_client()
        _THREAD_LOCAL.client = client
    return client


def make_plain_client() -> "boto3.client":
    """Build a direct OCI S3 client from standard AWS env vars."""
    import boto3

    return boto3.session.Session().client(
        "s3",
        endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=OCI_BOTO_CONFIG,
    )


def download_file(client: "boto3.client", bucket: str, key: str, dest: Path) -> None:
    """Download a single object to dest, creating parent dirs as needed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(dest))


def upload_file(client: "boto3.client", local_path: Path, bucket: str, key: str) -> None:
    """Upload a local file to bucket/key."""
    client.upload_file(str(local_path), bucket, key)


def upload_directory(
    client: "boto3.client",
    local_dir: Path,
    bucket: str,
    prefix: str,
    logger: logging.Logger,
    *,
    max_workers: int = 10,
) -> None:
    """Recursively upload local_dir to s3://bucket/prefix/."""
    prefix = prefix.rstrip("/")
    files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
    logger.info("Uploading %d file(s) from %s to s3://%s/%s/", len(files), local_dir, bucket, prefix)

    if max_workers <= 1:
        for path in files:
            key = f"{prefix}/{path.relative_to(local_dir)}".replace("\\", "/")
            client.upload_file(str(path), bucket, key)
        return

    def _upload_one(path: Path) -> None:
        key = f"{prefix}/{path.relative_to(local_dir)}".replace("\\", "/")
        upload_file(_worker_client(), path, bucket, key)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(_upload_one, files))
