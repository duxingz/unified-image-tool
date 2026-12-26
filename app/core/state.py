# -*- coding: utf-8 -*-
"""The per-image edit state: one definition, one constructor.

The state is a plain dict (kept as a dict on purpose -- ~29 places in the
test suite build or inspect it directly, and a dataclass migration would be
a much larger change than the duplication it removes). What was *not*
acceptable was building it by hand in three different places, each with a
slightly different set of keys:

* ``MainWindow._load_path``          (opening an image)
* ``BatchAutoCensorWorker.run``      (batch detect on an unopened image)
* ``export._ensure_state_loaded``    (batch pipeline / export)

Those copies had already drifted: only ``_load_path`` checked the carried
mask's shape, and ``_ensure_state_loaded`` treated a bitmap-less (LRU
evicted) state as "loaded", which made the pipeline's 自动打码 action crash
with ``KeyError: 'pil'`` on the 7th+ image.

Keys (all present after ``build_state``):

    pil           edit-size PIL image (long edge <= 2048), or absent once
                  the LRU eviction drops it
    rgb           numpy HxWx3 view of the same pixels, or absent likewise
    selections    manual censor selections (Rect/Brush/Lasso instances)
    stickers      pasted images / watermarks
    auto_mask     bool HxW, detection result
    erase_mask    bool HxW, True = restored to the original
    orig_size     (w, h) of the source at full resolution
    preview_size  (w, h) of the edit-size bitmap == the coordinate space
                  the selections above are recorded in
"""
from __future__ import annotations

import numpy as np

from .image_ops import load_resized, original_size


def _carry_mask(prev, key: str, shape) -> np.ndarray:
    """Reuse the previous mask when it matches the new bitmap, else zeroes.

    A carried mask of the wrong shape would make compose() index out of
    bounds, which is why this is checked here rather than trusted.
    """
    arr = (prev or {}).get(key)
    if isinstance(arr, np.ndarray) and arr.shape == shape:
        return arr
    return np.zeros(shape, dtype=bool)


def build_state(path: str, prev: dict | None = None) -> dict:
    """Load ``path`` into a fresh state dict, carrying over edit content.

    ``prev`` is the (possibly partial or bitmap-less) state the caller
    already has: its selections, stickers and masks are preserved, because
    batch operations legitimately append content to images that were never
    opened. Bitmaps always come from disk, so this is also the recovery path
    after the LRU eviction dropped them.
    """
    orig_pil, _, _ = load_resized(path, need_display=False)
    rgb = np.array(orig_pil if orig_pil.mode == "RGB" else orig_pil.convert("RGB"))
    shape = rgb.shape[:2]
    prev = prev or {}
    return {
        "pil": orig_pil,
        "rgb": rgb,
        "selections": list(prev.get("selections") or []),
        "stickers": list(prev.get("stickers") or []),
        "auto_mask": _carry_mask(prev, "auto_mask", shape),
        "erase_mask": _carry_mask(prev, "erase_mask", shape),
        "orig_size": prev.get("orig_size") or original_size(path),
        "preview_size": (rgb.shape[1], rgb.shape[0]),
    }


def has_bitmap(state) -> bool:
    """True when the state still carries pixels (i.e. can be composed
    without touching the disk). ``preview_size`` alone does not count: the
    LRU eviction keeps it on purpose."""
    return bool(state) and (
        state.get("rgb") is not None or state.get("pil") is not None
    )
