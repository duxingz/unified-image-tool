# -*- coding: utf-8 -*-
"""v1.23.0: brush/eraser WYSIWYG with overlays + sticker drag fast path.

These scenarios used to disagree between the in-drag preview and the released
result: stroke over auto mask / sticker / erased area, eraser over two layers,
and the sticker-drag path now reuses a cached censor layer."""
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from app.ui.editor_canvas import EditorCanvas
from app.core.selection import RectSelection, Sticker

W, H = 160, 120


def texture(seed=11):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (H, W, 3), dtype=np.uint8), "RGB")


def make_canvas():
    cv = EditorCanvas()
    cv.image_np = np.array(texture())
    cv.original_pil = texture()
    cv.sticker_library = {}
    cv.params = {}
    cv.auto_params = {}
    cv.auto_mask = np.zeros((H, W), dtype=bool)
    cv.erase_mask = np.zeros((H, W), dtype=bool)
    cv._rebuild()
    return cv


def _ev(cv, typ, pt, btn, btns):
    vp = cv.mapFromScene(QPointF(*pt))
    return QMouseEvent(typ, QPointF(vp), QPointF(vp), btn, btns,
                       Qt.KeyboardModifier.NoModifier)


def press(cv, pt):
    cv.mousePressEvent(_ev(cv, QEvent.Type.MouseButtonPress, pt,
                           Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton))


def move(cv, pt):
    cv.mouseMoveEvent(_ev(cv, QEvent.Type.MouseMove, pt,
                          Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton))


def release(cv, pt):
    cv.mouseReleaseEvent(_ev(cv, QEvent.Type.MouseButtonRelease, pt,
                             Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))


def drag_brush(cv, pts):
    press(cv, pts[0])
    for p in pts[1:]:
        move(cv, p)
        cv._render_drag_stroke()
    cv._render_drag_stroke()
    live = cv._live_img.copy()
    release(cv, pts[-1])
    return live, cv._composed_base.copy()


def drag_erase(cv, pts):
    press(cv, pts[0])
    for p in pts[1:]:
        move(cv, p)
        cv._render_drag_erase()
    cv._render_drag_erase()
    live = cv._live_img.copy()
    release(cv, pts[-1])
    return live, cv._composed_base.copy()


STROKE = [(x, 60) for x in range(20, 141, 5)]


@pytest.mark.parametrize("auto_eff,man_eff", [
    ("blur", "pixel"), ("pixel", "blur"), ("blur", "blur"),
])
def test_brush_preview_matches_release_over_auto_mask(qapp, auto_eff, man_eff):
    cv = make_canvas()
    am = np.zeros((H, W), dtype=bool); am[35:85, 40:120] = True
    cv.auto_mask = am
    cv.auto_params = {"auto_effect": auto_eff, "auto_strength": 10,
                      "auto_mask_dilate": 4}
    cv._rebuild()
    cv.tool = "brush"; cv.current_effect = man_eff; cv.current_strength = 15
    cv.brush_size = 20
    live, final = drag_brush(cv, STROKE)
    assert np.array_equal(live, final)


@pytest.mark.parametrize("overlap", [False, True])
def test_brush_preview_matches_release_over_sticker(qapp, overlap):
    cv = make_canvas()
    cv.sticker_library = {"st": Image.new("RGBA", (60, 60), (255, 60, 60, 255))}
    cv.stickers = [Sticker("st", W // 2, 60 if overlap else 10, 60, 60)]
    cv._rebuild()
    cv.tool = "brush"; cv.current_effect = "pixel"; cv.current_strength = 15
    cv.brush_size = 20
    live, final = drag_brush(cv, STROKE)
    assert np.array_equal(live, final)


@pytest.mark.parametrize("with_auto", [False, True])
def test_brush_preview_matches_release_over_erased_region(qapp, with_auto):
    cv = make_canvas()
    cv.selections = [RectSelection(35, 30, 130, 90, effect="blur", strength=10)]
    if with_auto:
        am = np.zeros((H, W), dtype=bool); am[30:90, 35:130] = True
        cv.auto_mask = am
    er = np.zeros((H, W), dtype=bool); er[45:75, 45:115] = True
    cv.erase_mask = er
    cv.auto_params = {"auto_effect": "blur", "auto_strength": 10,
                      "auto_mask_dilate": 4}
    cv._rebuild()
    cv.tool = "brush"; cv.current_effect = "pixel"; cv.current_strength = 15
    cv.brush_size = 20
    live, final = drag_brush(cv, STROKE)
    assert np.array_equal(live, final)


@pytest.mark.parametrize("sticker", [False, True])
def test_eraser_preview_matches_release_with_two_layers(qapp, sticker):
    cv = make_canvas()
    am = np.zeros((H, W), dtype=bool); am[25:95, 25:135] = True
    cv.auto_mask = am
    cv.selections = [RectSelection(45, 35, 115, 85, effect="pixel", strength=10)]
    if sticker:
        cv.sticker_library = {"st": Image.new("RGBA", (50, 50), (40, 200, 255, 255))}
        cv.stickers = [Sticker("st", 85, 60, 50, 50)]
    cv.auto_params = {"auto_effect": "blur", "auto_strength": 10,
                      "auto_mask_dilate": 6}
    cv._rebuild()
    cv.tool = "eraser"; cv.brush_size = 20
    live, final = drag_erase(cv, [(x, 60) for x in range(30, 130, 5)])
    assert np.array_equal(live, final)


def test_brush_release_includes_the_release_point(qapp):
    cv = make_canvas()
    cv.tool = "brush"; cv.current_effect = "blur"; cv.current_strength = 15
    cv.brush_size = 20
    press(cv, (20, 60)); move(cv, (80, 60)); release(cv, (140, 60))
    sel = cv.selections[-1]
    assert round(sel.points[-1][0]) == 140 and round(sel.points[-1][1]) == 60


def test_sticker_drag_preview_matches_final_rebuild(qapp):
    cv = make_canvas()
    cv.selections = [RectSelection(20, 20, 90, 70, effect="blur", strength=10)]
    cv.sticker_library = {"st": Image.new("RGBA", (40, 40), (10, 200, 50, 180))}
    cv.stickers = [Sticker("st", 80, 60, 40, 40)]
    cv._rebuild()
    cv._sel_sticker = 0
    cv._sticker_drag = "move"
    cv._s_drag = {"pushed": True}
    cv._sticker_grab_dx = 0
    cv._sticker_grab_dy = 0
    cv._drag_sticker_to(QPointF(95, 70))
    preview = cv._composed_base.copy()
    cv._sticker_drag = None; cv._s_drag = None
    cv._rebuild()
    assert np.array_equal(preview, cv._composed_base)


def test_cursor_ring_tracks_true_diameter(qapp):
    cv = make_canvas()
    cv.set_brush_size(100)
    cv.tool = "brush"
    cv.resetTransform(); cv.scale(5, 5)
    assert cv._make_brush_cursor()[0].width() == 500  # old cap was 200
    cv2 = make_canvas()
    cv2.set_brush_size(2)
    cv2.tool = "brush"
    cv2.resetTransform()
    pm, _ = cv2._make_brush_cursor()
    assert pm.width() == 8, "hotspot canvas stays usable"
    img = pm.toImage()
    pts = [(x, y) for x in range(img.width()) for y in range(img.height())
           if img.pixelColor(x, y).alpha() > 0]
    xs = [p[0] for p in pts]
    assert max(xs) - min(xs) + 1 <= 6, "2px brush should not draw an 8px ring"
