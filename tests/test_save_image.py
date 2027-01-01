"""Tests for ImageProcessor.save_image."""

import logging

import cv2
import numpy as np

import image_processor
from image_processor import ImageProcessor


def test_save_image_writes_file(tmp_path, bgr_image) -> None:
    output_path = tmp_path / "out.png"
    assert ImageProcessor().save_image(bgr_image, output_path) is True
    assert output_path.is_file()
    loaded = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert loaded is not None
    assert np.array_equal(loaded, bgr_image)


def test_save_image_accepts_string_path(tmp_path, bgr_image) -> None:
    output_path = tmp_path / "out.png"
    assert ImageProcessor().save_image(bgr_image, str(output_path)) is True
    assert output_path.is_file()


def test_save_image_returns_false_and_logs_when_imwrite_fails(
    tmp_path, bgr_image, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(image_processor.cv2, "imwrite", lambda *_args, **_kwargs: False)
    output_path = tmp_path / "out.png"
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().save_image(bgr_image, output_path)
    assert result is False
    assert not output_path.exists()
    assert "Failed to save image" in caplog.text


def test_save_image_returns_false_for_unsupported_extension(tmp_path, bgr_image, caplog) -> None:
    output_path = tmp_path / "out.xyz"
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().save_image(bgr_image, output_path)
    assert result is False
    assert not output_path.exists()
    assert "Error saving image" in caplog.text


def test_save_image_creates_nested_parent_directories(tmp_path, bgr_image) -> None:
    output_path = tmp_path / "nested" / "deeper" / "out.png"
    assert ImageProcessor().save_image(bgr_image, output_path, create_dirs=True) is True
    assert output_path.is_file()


def test_save_image_does_not_create_directories_when_disabled(tmp_path, bgr_image) -> None:
    output_path = tmp_path / "missing" / "out.png"
    assert ImageProcessor().save_image(bgr_image, output_path, create_dirs=False) is False
    assert not output_path.parent.exists()


def test_save_image_returns_false_and_logs_on_write_exception(
    tmp_path, bgr_image, monkeypatch, caplog
) -> None:
    def exploding_imwrite(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(image_processor.cv2, "imwrite", exploding_imwrite)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().save_image(bgr_image, tmp_path / "out.png")
    assert result is False
    assert "disk full" in caplog.text
