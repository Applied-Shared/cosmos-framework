# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""OCI S3 helpers, ported from the Cosmos 2.5 ``wfm_post_training/oci_helpers.py``.

The 2.5 package ships in the cosmos-transfer2.5 image, so it cannot be imported
here. Keep these functions the same as the 2.5 ones.
"""

from __future__ import annotations

import os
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
