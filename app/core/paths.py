# -*- coding: utf-8 -*-
"""Resource path helper for source and frozen (PyInstaller) modes."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def resource_path(relative: str) -> Path:
    """Return an absolute path to a bundled resource.

    In PyInstaller frozen mode resources are unpacked under sys._MEIPASS.
    In source mode they live under the project root.
    """
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base) / relative
    # app/core/paths.py -> project root
    return Path(__file__).resolve().parent.parent.parent / relative


def unique_temp_path(prefix: str, suffix: str,
                     subdir: str = "UnifiedImageTool_drop") -> Path:
    """A guaranteed-unique path under the temp dir, for dropped/downloaded
    images.

    v1.22.3: the drop importer used fixed names (``download.png``,
    ``base64.png``). Dropping two links in one gesture wrote BOTH downloads
    into the same file, and since the working list de-duplicates by path the
    second one was silently discarded -- the list kept showing the first
    image while the bytes on disk were the second one's, so an export wrote
    the wrong picture under the first name. ``mkstemp`` cannot collide.

    The file is created empty (mkstemp semantics); callers write it or
    ``.unlink()`` it. Suffix must include the dot (".png").
    """
    directory = Path(tempfile.gettempdir()) / subdir
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(directory))
    os.close(fd)
    return Path(name)
