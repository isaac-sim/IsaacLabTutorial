# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training payload downloads verify bytes before replacing local files."""

import hashlib
import runpy
import threading
import urllib.error
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

download_file = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/download_training_assets.py"))[
    "download_file"
]


@pytest.fixture
def asset_server(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield tmp_path, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_download_and_verified_local_reuse(asset_server, tmp_path):
    source, base_url = asset_server
    content = b"reviewed training payload"
    (source / "payload.pt").write_bytes(content)
    destination = tmp_path / "downloaded" / "payload.pt"
    digest = hashlib.sha256(content).hexdigest()

    download_file(f"{base_url}/payload.pt", destination, digest)
    assert destination.read_bytes() == content

    # Reuse must work offline rather than contacting the unavailable URL.
    download_file("http://127.0.0.1:1/unavailable.pt", destination, digest)
    assert destination.read_bytes() == content


@pytest.mark.parametrize(
    ("served", "error"),
    [(b"unexpected bytes", ValueError), (None, urllib.error.HTTPError)],
    ids=["hash-mismatch", "missing-remote-file"],
)
def test_failed_download_preserves_existing_file(asset_server, tmp_path, served, error):
    source, base_url = asset_server
    if served is not None:
        (source / "payload.pt").write_bytes(served)
    destination = tmp_path / "downloaded" / "payload.pt"
    destination.parent.mkdir()
    destination.write_bytes(b"previous local file")
    digest = hashlib.sha256(b"reviewed replacement").hexdigest()

    with pytest.raises(error):
        download_file(f"{base_url}/payload.pt", destination, digest)

    assert destination.read_bytes() == b"previous local file"
    assert list(destination.parent.iterdir()) == [destination]
