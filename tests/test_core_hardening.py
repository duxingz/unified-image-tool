# -*- coding: utf-8 -*-
"""v1.22.3 加固：2026-11-02 代码评审后落地的修复。

与 tests/test_v1xx_*.py 的按版本组织不同，这个文件按**领域**组织（core 层的
行为锁在这里，界面层只锁"跨模块契约"）——见评审清单 c2：旧文件保留不动，
新用例不再往版本号文件里堆。

覆盖项（对应评审编号）：
    a1  临时文件唯一化（拖多链接不再串内容）
    a3  BMP/GIF 的透明处理
    a4  未编辑图导出走字节拷贝
    a6  流水线自动打码在 LRU 淘汰后不再 KeyError / 忙碌判定含流水线线程
    b1  日志落文件
    b2  配置版本号对齐 + 写入失败可见
    b3  状态构造统一（core.state）
    b8  批量改显示名只触发一次保存
"""
import io
import logging
import sys

import numpy as np
import pytest
from PIL import Image

from app.core import config as config_mod
from app.core.config import default_config
from app.core.export import export_batch, run_pipeline_on_image
from app.core.image_ops import save_processed
from app.core.paths import unique_temp_path
from app.core.state import build_state, has_bitmap


# ----------------------------------------------------------------------
# a1 — dropped/downloaded images must land in unique files
# ----------------------------------------------------------------------
def test_unique_temp_path_never_collides():
    first = unique_temp_path("pytest_", ".png")
    second = unique_temp_path("pytest_", ".png")
    try:
        assert first != second
        assert first.exists() and second.exists()
    finally:
        for p in (first, second):
            p.unlink(missing_ok=True)


def test_data_uri_import_writes_one_file_per_drop():
    """两个 base64 图片连续导入不能落到同一个文件（旧版固定写 base64.png）。"""
    from app.core.fetch_image import decode_data_uri

    buf = io.BytesIO()
    Image.new("RGB", (3, 2), (10, 20, 30)).save(buf, "PNG")
    import base64
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    first = decode_data_uri(uri)
    second = decode_data_uri(uri)
    try:
        assert first != second
        with Image.open(first) as im:
            assert im.size == (3, 2)
    finally:
        for p in (first, second):
            p.unlink(missing_ok=True)


def test_guess_ext_maps_content_types():
    from app.core.fetch_image import guess_ext

    assert guess_ext("image/jpeg") == ".jpg"
    assert guess_ext("image/webp; charset=binary") == ".webp"
    assert guess_ext("image/gif") == ".gif"
    assert guess_ext("text/html") == ".png"      # fallback, re-decoded by PIL


def test_download_without_requests_fails_softly(monkeypatch):
    """requests 缺失时给一句人话，而不是 ImportError 冒到界面上（b7）。"""
    import builtins
    import app.core.fetch_image as fetch

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "requests":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="requests"):
        fetch.download_image("http://example.invalid/x.png")


# ----------------------------------------------------------------------
# a3 — BMP / GIF transparency is handled explicitly
# ----------------------------------------------------------------------
def test_bmp_export_flattens_alpha_on_white():
    src = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    converted, ext, pil_fmt, kwargs = save_processed(src, "BMP")
    assert converted.mode == "RGB"
    assert converted.getpixel((0, 0)) == (255, 255, 255)
    buf = io.BytesIO()
    converted.save(buf, pil_fmt, **kwargs)      # must not raise
    assert ext == "bmp"


def test_gif_export_keeps_transparency():
    src = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    src.putpixel((0, 0), (0, 255, 0, 255))
    converted, _ext, pil_fmt, kwargs = save_processed(src, "GIF")
    buf = io.BytesIO()
    converted.save(buf, pil_fmt, **kwargs)
    buf.seek(0)
    with Image.open(buf) as back:
        back.load()
        rgba = back.convert("RGBA")
        assert rgba.getpixel((1, 1))[3] == 0            # 透明仍是透明
        assert rgba.getpixel((0, 0))[:3] == (0, 255, 0)  # 不透明像素不变


# ----------------------------------------------------------------------
# a4 — untouched images are copied byte-for-byte
# ----------------------------------------------------------------------
def _save_cfg(out_dir):
    return {
        "out_dir": str(out_dir), "fmt": "PNG", "quality": 100,
        "name_mode": "preserve", "strip_metadata": "preserve",
        "scale_mode": "none", "on_name_conflict": "dedupe",
        "prefix": "IMG", "start": 1, "digits": 3,
    }


def test_unedited_export_is_byte_identical(tmp_path):
    src = tmp_path / "IMG_1.png"
    Image.new("RGB", (5, 5), (9, 9, 9)).save(src)
    out = tmp_path / "out"
    result = export_batch(
        [str(src)], {}, {"params": {}},
        {"auto_effect": "blur", "auto_strength": 15},
        _save_cfg(out), {},
    )
    assert result["processed"] == 1
    assert (out / "IMG_1.png").read_bytes() == src.read_bytes()


# ----------------------------------------------------------------------
# a6 — pipeline + LRU eviction, and the busy check
# ----------------------------------------------------------------------
class _NoDetections:
    model_path = "stub"
    providers = ["CPUExecutionProvider"]

    def detect(self, *args, **kwargs):
        return []


def test_pipeline_autocensor_survives_evicted_state(tmp_path):
    """LRU 淘汰掉 pil/rgb 后，流水线的自动打码动作不能 KeyError('pil')。"""
    src = tmp_path / "a.png"
    Image.new("RGB", (40, 30), (0, 0, 0)).save(src)
    evicted = {
        "preview_size": (40, 30), "orig_size": (40, 30),
        "selections": [], "stickers": [],
        "auto_mask": np.zeros((30, 40), dtype=bool),
        "erase_mask": np.zeros((30, 40), dtype=bool),
    }
    assert not has_bitmap(evicted)

    composed, _fmt, _kwargs, _ext, _name = run_pipeline_on_image(
        str(src), {str(src): evicted},
        [{"type": "auto_censor", "params": {}}],
        {}, {"auto_effect": "blur", "auto_strength": 15}, {},
        _NoDetections(), index=0,
    )
    assert composed.size == (40, 30)


def test_any_worker_running_counts_pipeline(qapp):
    from app.ui.main_window import MainWindow

    window = MainWindow(_NoDetections(), default_config())

    class _Running:
        def isRunning(self):
            return True

    assert window._any_worker_running() is False
    window._pipeline_worker = _Running()
    assert window._any_worker_running() is True


# ----------------------------------------------------------------------
# b1 — logging actually reaches a file
# ----------------------------------------------------------------------
def test_setup_logging_writes_to_file(tmp_path, monkeypatch):
    import app.core.logging_setup as logging_setup

    monkeypatch.setattr(logging_setup, "_CONFIGURED", False)
    monkeypatch.setattr(logging_setup, "_LOG_FILE", None)
    old_hook, old_thread_hook = sys.excepthook, getattr(
        __import__("threading"), "excepthook", None)
    logger = logging.getLogger("unified_image_tool")
    try:
        path = logging_setup.setup_logging(tmp_path)
        assert path == tmp_path / "app.log"
        logging_setup.get_logger("pytest").warning("日志落盘自检-中文")
        assert "日志落盘自检-中文" in path.read_text(encoding="utf-8")
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        sys.excepthook = old_hook
        if old_thread_hook is not None:
            import threading
            threading.excepthook = old_thread_hook


# ----------------------------------------------------------------------
# b2 — config version marker + visible save failure
# ----------------------------------------------------------------------
def test_ui_version_tracks_app_version():
    from app.version import __version__
    from app.core.config import UI_VERSION

    assert UI_VERSION == __version__


def test_save_config_reports_failure(tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")     # 文件挡在目录位置上
    monkeypatch.setattr(config_mod, "CONFIG_DIR", blocker)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", blocker / "config.json")
    assert config_mod.save_config({"a": 1}) is False
    assert config_mod.config_writable() is False


# ----------------------------------------------------------------------
# b3 — one state constructor, and it carries edit content safely
# ----------------------------------------------------------------------
def test_build_state_carries_content_and_normalizes_masks(tmp_path):
    src = tmp_path / "a.png"
    Image.new("RGB", (40, 30), (0, 0, 0)).save(src)
    prev = {
        "selections": ["sel"], "stickers": ["stk"],
        "auto_mask": np.ones((5, 5), dtype=bool),   # 尺寸不符，必须丢弃
    }
    state = build_state(str(src), prev=prev)
    assert state["selections"] == ["sel"]
    assert state["stickers"] == ["stk"]
    assert state["auto_mask"].shape == (30, 40)
    assert not state["auto_mask"].any()
    assert state["preview_size"] == (40, 30)
    assert state["orig_size"] == (40, 30)
    assert has_bitmap(state)


# ----------------------------------------------------------------------
# b8 — one config write per batch rename, not one per image
# ----------------------------------------------------------------------
def test_bulk_display_names_emits_once(qapp):
    from app.ui.thumbnail_list import ThumbnailList

    widget = ThumbnailList()
    widget.set_paths(["a.png", "b.png"])          # 文件不存在也能建条目
    calls = []
    widget.displayNamesChanged.connect(lambda: calls.append(1))
    widget.set_display_names_bulk({"a.png": "第一张", "b.png": "第二张"})
    assert calls == [1]
    assert widget.display_name("a.png") == "第一张"
