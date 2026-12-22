# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download the tutorial's pretrained policies and reset dataset from S3."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/"
    "Isaac/IsaacLab/PretrainedCheckpoints/IsaacLabTutorial"
)

# Remote path, local repository path, and the reviewed payload's SHA-256.
ASSETS = (
    (
        "checkpoints/microduck/balance-head.pt",
        "checkpoints/microduck/balance-head.pt",
        "3816b17040934f527d07324c15f8242acad11216c98dc99e29007722f5efae27",
    ),
    (
        "checkpoints/microduck/balance.pt",
        "checkpoints/microduck/balance.pt",
        "088b05d87020399272a7673b7960b5bd8cec1a9930c769f84cf8667bc9cc25a4",
    ),
    (
        "checkpoints/microduck/comparison-baseline.pt",
        "checkpoints/microduck/comparison-baseline.pt",
        "543e5a4021bf6e1153bd694df5647b3daa4b5b6231dc90f9adef226c8d12291e",
    ),
    (
        "checkpoints/microduck/comparison-less-slip.pt",
        "checkpoints/microduck/comparison-less-slip.pt",
        "eb1542cc5e1002d92318a296eb8785cf9e4402cebd79ca4ebb42319c23b4a079",
    ),
    (
        "checkpoints/microduck/walk.pt",
        "checkpoints/microduck/walk.pt",
        "dc09d86f89e4d38bd4e1f0bd6c6dfc8676ae3ed5925173e7ed2515a15b9ba176",
    ),
    (
        "datasets/so101/reset_poses.pt",
        "src/isaaclab_tutorial/assets/reset_poses.pt",
        "388771453ab7e4128ac1bb8410583bac62119324b7290110c22501edd43bbac5",
    ),
)


def download_file(url: str, destination: Path, expected_sha256: str) -> None:
    """Reuse a verified local file or atomically install a verified download."""
    if destination.is_file():
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha256:
                print(f"Already verified: {destination}")
                return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".download", delete=False) as stream:
            temporary = Path(stream.name)
            print(f"Downloading: {url}")
            with urllib.request.urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, stream)
        with temporary.open("rb") as downloaded:
            actual = hashlib.file_digest(downloaded, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Verified: {destination}")


def main() -> None:
    """Download all training payloads, or only the selected task's payloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("checkpoints", "dataset"), help="Download only one payload group")
    parser.add_argument("--base-url", default=BASE_URL, help="Override the download prefix for a mirror")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        for remote, local, digest in ASSETS:
            if args.only == "checkpoints" and not remote.startswith("checkpoints/"):
                continue
            if args.only == "dataset" and not remote.startswith("datasets/"):
                continue
            download_file(f"{args.base_url.rstrip('/')}/{remote}", root / local, digest)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Download failed: {exc}\nCheck the asset URL and rerun this command to retry.\n")


if __name__ == "__main__":
    main()
