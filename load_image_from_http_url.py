"""LoadImageFromHttpURL: download an image inside the graph, and never hang on it.

Drop-in replacement for the node of the same name in
jerrywap/ComfyUI_LoadImageFromHttpURL (MIT): same class name, input and output.
The original calls ``requests.get()`` without a timeout, so one dead connection
blocks the ComfyUI worker until the process is restarted, and it returns a black
image when a download fails. This one retries, then raises.
"""

from __future__ import annotations

import io
import threading
import time

import requests
from PIL import Image

CONNECT_TIMEOUT_S = 5
READ_TIMEOUT_S = 10  # longest silence between two chunks
ATTEMPT_DEADLINE_S = 30  # whole attempt, for a connection that only trickles
ATTEMPTS = 3
RETRY_PAUSE_S = 1
RETRYABLE_4XX = (408, 429)


class _PermanentError(Exception):
    pass


def _get(url: str) -> bytes:
    # A body shorter than Content-Length fails here (urllib3 2) or in Pillow.
    with requests.get(url, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S)) as response:
        status = response.status_code
        if 400 <= status < 500 and status not in RETRYABLE_4XX:
            raise _PermanentError(f"HTTP {status} fetching image")
        if status != 200:
            raise IOError(f"HTTP {status} fetching image")
        return response.content


def _download(url: str) -> bytes:
    """Run _get with a hard deadline over DNS, headers and body.

    requests can only limit the silence between two reads, so the request runs in
    a daemon thread that is abandoned once its time is up.
    """
    result = {}

    def run():
        try:
            result["body"] = _get(url)
        except Exception as e:
            result["error"] = e

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(ATTEMPT_DEADLINE_S)
    if "error" in result:
        raise result["error"]
    if "body" not in result:
        raise IOError(f"download exceeded {ATTEMPT_DEADLINE_S}s")
    return result["body"]


def fetch_image(url: str) -> Image.Image:
    last_error = "unknown error"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return Image.open(io.BytesIO(_download(url))).convert("RGB")
        except _PermanentError as e:
            raise RuntimeError(str(e)) from None
        except Exception as e:
            # Exception text can contain the URL; the node error may reach users.
            last_error = str(e) if type(e) is OSError else type(e).__name__
            print(f"[LoadImageFromHttpURL] attempt {attempt}/{ATTEMPTS} failed: {last_error}")
            if attempt < ATTEMPTS:
                time.sleep(RETRY_PAUSE_S)
    raise RuntimeError(f"image download failed after {ATTEMPTS} attempts: {last_error}")


class LoadImageFromHttpURL:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_url": ("STRING", {
                    "default": "https://placehold.co/600x400/EEE/31343C"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load_image"
    CATEGORY = "MDC/image"

    def load_image(self, image_url: str):
        import numpy as np
        import torch

        image = fetch_image(image_url)
        image_np = np.array(image).astype(np.float32) / 255.0
        return (torch.from_numpy(image_np).unsqueeze(0),)
