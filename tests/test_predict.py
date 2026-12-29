"""Smoke tests: the released weights load and predict.py runs end to end.
They do not measure accuracy."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict  # noqa: E402

CLASSES = {"crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"}


def test_released_model_has_six_classes():
    from ultralytics import YOLO
    assert set(YOLO(str(predict.WEIGHTS)).names.values()) == CLASSES


def test_predict_writes_an_image(tmp_path):
    import cv2
    image = tmp_path / "plate.jpg"
    cv2.imwrite(str(image), np.full((200, 200, 3), 128, np.uint8))
    predict.main([str(image), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "plate_jpg_pred.jpg").exists()


def test_missing_image_exits_with_error(tmp_path):
    with pytest.raises(SystemExit) as err:
        predict.main([str(tmp_path / "nothing.jpg")])
    assert err.value.code == 2
