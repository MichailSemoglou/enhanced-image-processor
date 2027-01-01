"""Shared fixtures and synthetic image helpers for the test suite."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_processor import ImageProcessor

IMAGE_SIZE = 48


def make_bgr_image(size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a synthetic BGR image with smooth color gradients."""
    ramp = np.linspace(0, 255, size, dtype=np.uint8)
    x, y = np.meshgrid(ramp, ramp)
    blue = x
    green = y
    red = ((x.astype(np.uint16) + y.astype(np.uint16)) // 2).astype(np.uint8)
    return np.ascontiguousarray(np.dstack([blue, green, red]))


def make_grayscale_image(size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a synthetic 2D grayscale image."""
    ramp = np.linspace(0, 255, size, dtype=np.uint8)
    x, y = np.meshgrid(ramp, ramp)
    gray = ((x.astype(np.uint16) + y.astype(np.uint16)) // 2).astype(np.uint8)
    return np.ascontiguousarray(gray)


def make_bgra_image(size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a synthetic BGRA image whose alpha channel differs from BGR."""
    bgr = make_bgr_image(size)
    alpha = np.tile(np.linspace(20, 235, size, dtype=np.uint8), (size, 1))
    return np.ascontiguousarray(np.dstack([bgr, alpha]))


def make_high_contrast_image(size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a black-and-white checkerboard BGR image."""
    image = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    image[:half, :half] = 255
    image[half:, half:] = 255
    return image


def make_low_contrast_image(size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a BGR image with two very close gray levels."""
    image = np.full((size, size, 3), 128, dtype=np.uint8)
    image[: size // 2, :] = 120
    image[size // 2 :, :] = 136
    return image


@pytest.fixture
def bgr_image() -> np.ndarray:
    """Synthetic 3-channel BGR image."""
    return make_bgr_image()


@pytest.fixture
def grayscale_image() -> np.ndarray:
    """Synthetic 2D grayscale image."""
    return make_grayscale_image()


@pytest.fixture
def bgra_image() -> np.ndarray:
    """Synthetic 4-channel BGRA image with a distinct alpha channel."""
    return make_bgra_image()


@pytest.fixture
def high_contrast_image() -> np.ndarray:
    """Synthetic checkerboard image used for auto-optimize tests."""
    return make_high_contrast_image()


@pytest.fixture
def low_contrast_image() -> np.ndarray:
    """Synthetic low-contrast image used for auto-optimize tests."""
    return make_low_contrast_image()


@pytest.fixture
def processor() -> ImageProcessor:
    """Default ImageProcessor instance."""
    return ImageProcessor()


@pytest.fixture
def write_image() -> Callable[[Path, np.ndarray], Path]:
    """Return a helper that writes a synthetic image to disk and returns its path."""

    def _write(path: Path, image: np.ndarray) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image), f"could not write synthetic image to {path}"
        return path

    return _write
