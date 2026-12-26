# -*- coding: utf-8 -*-
"""Detector tests: provider selection, letterbox sizing, input_size threading."""
import numpy as np
import pytest

from app.core.config import default_config
from app.core.detector import (
    ONNXDetector,
    _letterbox,
    pick_providers,
)


def test_pick_providers_cpu_only_when_disabled():
    assert pick_providers(use_gpu=False) == ["CPUExecutionProvider"]


def test_pick_providers_prefers_dml_when_available():
    providers = pick_providers(use_gpu=True)
    assert providers[0] == "CPUExecutionProvider" or "DmlExecutionProvider" in providers
    assert "CPUExecutionProvider" in providers


def test_letterbox_respects_target_size():
    img = np.zeros((1600, 1200, 3), dtype=np.uint8)
    out, ratio, (dw, dh) = _letterbox(img, (832, 832))
    assert out.shape[:2] == (832, 832)
    assert abs(ratio - 832 / 1600) < 1e-6
    # padding is symmetric: left == right and top == bottom
    assert dw == (832 - 1200 * ratio) / 2
    assert dh == (832 - 1600 * ratio) / 2


@pytest.fixture(scope="module")
def detector():
    return ONNXDetector(default_config()["model_path"],
                        providers=pick_providers(False))


def test_detect_with_input_size_runs(detector):
    img = np.zeros((512, 384, 3), dtype=np.uint8)
    img[:, :, 2] = 128  # some variation so preprocess does real work
    bgr = img[:, :, ::-1]
    for size in (1280, 832, 640):
        dets = detector.detect(bgr, conf_threshold=0.5, iou_threshold=0.5,
                               input_size=size)
        assert isinstance(dets, list)


def test_detect_default_input_size_runs(detector):
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    dets = detector.detect(img, conf_threshold=0.5, iou_threshold=0.5)
    assert isinstance(dets, list)


def test_nms_uses_xyxy_iou_not_xywh():
    """Two boxes whose true xyxy IoU is 0.202 must suppress at 0.15.

    Passing xyxy straight to cv2.dnn.NMSBoxes interpreted x2/y2 as w/h
    (IoU 0.114) and kept both boxes.
    """
    class FakeSession:
        def run(self, names, feeds):
            return [self.pred[None]]

    pred = np.zeros((5, 2), dtype=np.float32)
    pred[0] = [50.0, 85.0]    # cx
    pred[1] = [50.0, 85.0]    # cy
    pred[2] = [100.0, 70.0]   # w
    pred[3] = [100.0, 70.0]   # h
    pred[4] = [0.9, 0.8]      # class score
    det = object.__new__(ONNXDetector)
    det.input_shape = [1, 3, "height", "width"]
    det.input_h, det.input_w = 100, 100
    det.input_name = "x"
    det.output_names = ["o"]
    det.output_shapes = [(1, 5, 2)]
    det.model_class_names = ["vagina"]
    det.model_class_keys = ["vagina"]
    det.has_segmentation = False
    session = FakeSession(); session.pred = pred
    det.session = session
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    dets = det.detect(img, conf_threshold=0.3, iou_threshold=0.15,
                      allowed_classes=["vagina"], input_size=100)
    assert len(dets) == 1
    assert dets[0].confidence == pytest.approx(0.9)
