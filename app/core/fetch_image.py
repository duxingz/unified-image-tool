# -*- coding: utf-8 -*-
"""Import dropped/downloaded images into unique temp files (no Qt).

The main window and the mini window both accept "drag an image link /
base64 data-URI / HTML <img> here". That logic used to exist twice, with
fixed temp file names (``download.png``, ``base64.png``, ``downloaded.png``).
Two consequences, both fixed here in v1.22.3:

* dragging two links at once wrote both downloads into ONE file, and the
  working list de-duplicates by path -- so the second image was silently
  dropped while its bytes replaced the first image's file. The list showed
  image A, the export wrote image B.
* the same fixed names meant two app windows (main + mini) could overwrite
  each other's temp file mid-processing.

Every import now gets its own ``mkstemp`` path.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from .logging_setup import get_logger
from .paths import unique_temp_path

log = get_logger(__name__)

# Content-Type -> file extension. Unknown types default to .png; the image is
# re-decoded by Pillow anyway, so a wrong extension cannot corrupt anything.
_EXT_BY_TYPE = (
    ("jpeg", ".jpg"),
    ("jpg", ".jpg"),
    ("webp", ".webp"),
    ("gif", ".gif"),
    ("bmp", ".bmp"),
    ("png", ".png"),
)


def guess_ext(content_type: str) -> str:
    """Map an HTTP Content-Type to a file extension."""
    ctype = (content_type or "").lower()
    for needle, ext in _EXT_BY_TYPE:
        if needle in ctype:
            return ext
    return ".png"


def _requests():
    """Import requests lazily: a missing optional dep must not stop the app."""
    try:
        import requests
        return requests
    except ImportError as exc:          # pragma: no cover - depends on install
        raise RuntimeError(
            "缺少 requests 组件，无法下载图片链接；请从本地文件导入。"
        ) from exc


def download_image(url: str, timeout: float = 15) -> Path:
    """Download ``url`` into a fresh temp file and return its path."""
    resp = _requests().get(url, timeout=timeout)
    resp.raise_for_status()
    path = unique_temp_path("drop_", guess_ext(resp.headers.get("Content-Type", "")))
    path.write_bytes(resp.content)
    log.info("已下载图片 %s -> %s (%d 字节)", url, path.name, len(resp.content))
    return path


def decode_data_uri(data_uri: str) -> Path:
    """Save a ``data:image/...;base64,...`` URI into a fresh temp file."""
    if "," not in data_uri:
        raise ValueError("无法识别的 data URI")
    _, encoded = data_uri.split(",", 1)
    raw = base64.b64decode(encoded)
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as img:
        suffix = "." + (img.format or "PNG").lower().replace("jpeg", "jpg")
    path = unique_temp_path("datauri_", suffix)
    path.write_bytes(raw)
    return path


def html_img_src(text: str) -> str | None:
    """Extract the first <img src> from dropped HTML, or None."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:                 # pragma: no cover - depends on install
        return None
    soup = BeautifulSoup(text, "html.parser")
    img = soup.find("img")
    return img.get("src") if img else None
