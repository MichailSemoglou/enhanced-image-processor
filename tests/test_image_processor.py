"""Tests for the ImageProcessor constructor, enhancement, and batch processing."""

import contextlib
import logging
import threading
import warnings
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import image_processor
from image_processor import SUPPORTED_COLOR_SPACES, ImageProcessor


def test_constructor_defaults_and_attributes() -> None:
    processor = ImageProcessor()
    assert processor.clip_limit == 2.0
    assert processor.tile_size == 8
    assert processor.color_space == "LAB"
    assert processor.normalize_output is True
    assert processor.auto_optimize is False
    assert processor.max_file_size == 256 * 1024 * 1024
    assert processor.max_pixels == 100_000_000
    for suffix in (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp", ".ppm"):
        assert suffix in processor.supported_formats


@pytest.mark.parametrize(
    "kwargs",
    [
        {"clip_limit": 0},
        {"clip_limit": -1.5},
        {"clip_limit": float("nan")},
        {"clip_limit": float("inf")},
        {"clip_limit": float("-inf")},
        {"tile_size": 1},
        {"tile_size": 0},
        {"tile_size": 8.5},
        {"tile_size": 8.0},
        {"tile_size": "8"},
        {"color_space": "RGB"},
        {"color_space": "lab"},
        {"max_file_size": 0},
        {"max_file_size": -1},
        {"max_file_size": 1.5},
        {"max_file_size": "10"},
        {"max_pixels": 0},
        {"max_pixels": -1},
        {"max_pixels": 1.5},
        {"max_pixels": "10"},
    ],
)
def test_constructor_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ImageProcessor(**kwargs)


def test_constructor_accepts_integer_like_tile_size() -> None:
    processor = ImageProcessor(tile_size=np.int64(8))

    assert processor.tile_size == 8
    assert type(processor.tile_size) is int


def test_constructor_accepts_none_and_integer_like_limits() -> None:
    unlimited = ImageProcessor(max_file_size=None, max_pixels=None)
    assert unlimited.max_file_size is None
    assert unlimited.max_pixels is None

    limited = ImageProcessor(max_file_size=np.int64(1024), max_pixels=np.int64(2048))
    assert limited.max_file_size == 1024
    assert type(limited.max_file_size) is int
    assert limited.max_pixels == 2048
    assert type(limited.max_pixels) is int


@pytest.mark.parametrize("color_space", SUPPORTED_COLOR_SPACES)
def test_constructor_accepts_supported_color_spaces(color_space: str) -> None:
    processor = ImageProcessor(color_space=color_space)
    assert processor.color_space == color_space


def test_color_space_specs_match_supported_color_spaces() -> None:
    specs = ImageProcessor()._color_space_specs
    assert tuple(specs) == SUPPORTED_COLOR_SPACES

    expected = {
        "LAB": (cv2.COLOR_BGR2LAB, cv2.COLOR_LAB2BGR, 0),
        "HSV": (cv2.COLOR_BGR2HSV, cv2.COLOR_HSV2BGR, 2),
        "YUV": (cv2.COLOR_BGR2YUV, cv2.COLOR_YUV2BGR, 0),
        "YCrCb": (cv2.COLOR_BGR2YCrCb, cv2.COLOR_YCrCb2BGR, 0),
        "HLS": (cv2.COLOR_BGR2HLS, cv2.COLOR_HLS2BGR, 1),
        "XYZ": (cv2.COLOR_BGR2XYZ, cv2.COLOR_XYZ2BGR, 1),
        "LUV": (cv2.COLOR_BGR2LUV, cv2.COLOR_LUV2BGR, 0),
    }
    assert set(specs) == set(expected)
    for color_space, (to_color_space, from_color_space, lum_idx) in expected.items():
        spec = specs[color_space]
        assert (spec.to_color_space, spec.from_color_space, spec.luminance_channel_index) == (
            to_color_space,
            from_color_space,
            lum_idx,
        )


def test_enhance_image_bgr(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    result = ImageProcessor().enhance_image(str(input_path))
    assert isinstance(result, np.ndarray)
    assert result.shape == bgr_image.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, bgr_image)


def test_enhance_image_grayscale_2d(tmp_path, write_image, grayscale_image) -> None:
    input_path = write_image(tmp_path / "gray.png", grayscale_image)
    result = ImageProcessor().enhance_image(input_path)
    assert result is not None
    assert result.shape == grayscale_image.shape
    assert result.dtype == np.uint8


def test_enhance_image_grayscale_with_single_channel_axis(
    tmp_path, write_image, grayscale_image, monkeypatch
) -> None:
    input_path = write_image(tmp_path / "gray.png", grayscale_image)
    stacked = grayscale_image[:, :, np.newaxis]
    monkeypatch.setattr(image_processor.cv2, "imread", lambda _path, _flags: stacked)
    result = ImageProcessor().enhance_image(input_path)
    assert result is not None
    assert result.shape == grayscale_image.shape
    assert result.dtype == np.uint8


def test_enhance_image_bgra_preserves_alpha(tmp_path, write_image, bgra_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgra_image)
    result = ImageProcessor().enhance_image(input_path)
    assert result is not None
    assert result.shape == bgra_image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result[:, :, 3], bgra_image[:, :, 3])


def test_enhance_image_16bit_bgra_converts_alpha_independently(tmp_path, write_image) -> None:
    size = 48
    ramp = np.linspace(10000, 20000, size, dtype=np.uint16)
    x, y = np.meshgrid(ramp, ramp)
    blue = x
    green = y
    red = ((x.astype(np.uint32) + y.astype(np.uint32)) // 2).astype(np.uint16)
    alpha = np.tile(np.linspace(0, 65535, size, dtype=np.uint16), (size, 1))
    bgr16 = np.ascontiguousarray(np.dstack([blue, green, red]))
    bgra16 = np.ascontiguousarray(np.dstack([bgr16, alpha]))
    assert bgra16.dtype == np.uint16

    input_path = write_image(tmp_path / "input16.png", bgra16)
    bgr_path = write_image(tmp_path / "input16_bgr.png", bgr16)

    result = ImageProcessor().enhance_image(input_path)
    bgr_only_result = ImageProcessor().enhance_image(bgr_path)
    assert result is not None
    assert bgr_only_result is not None
    assert result.shape == bgra16.shape
    assert result.dtype == np.uint8

    expected_alpha = np.rint(alpha.astype(np.float64) * 255.0 / 65535.0).astype(np.uint8)
    assert np.array_equal(result[:, :, 3], expected_alpha)
    assert result[0, 0, 3] == 0
    assert result[0, -1, 3] == 255

    # Alpha extremes (0-65535) must not compress BGR contrast: enhancing the
    # BGRA image must match enhancing the same 16-bit image without alpha.
    assert np.array_equal(result[:, :, :3], bgr_only_result)


def test_alpha_to_uint8_scales_floating_point_alpha() -> None:
    alpha = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)

    result = ImageProcessor()._alpha_to_uint8(alpha)

    assert result.dtype == np.uint8
    assert result.shape == alpha.shape
    assert result.tolist() == [0, 64, 128, 191, 255]


def test_alpha_to_uint8_constant_float_alpha_is_not_collapsed() -> None:
    alpha = np.full((4, 4), 0.5, dtype=np.float32)

    result = ImageProcessor()._alpha_to_uint8(alpha)

    assert result.dtype == np.uint8
    assert np.all(result == 128)


def test_alpha_to_uint8_clips_out_of_range_float_alpha() -> None:
    alpha = np.array([-0.5, 0.5, 1.5], dtype=np.float32)

    result = ImageProcessor()._alpha_to_uint8(alpha)

    assert result.tolist() == [0, 128, 255]


def test_convert_to_uint8_constant_uint16_scales_dtype_range() -> None:
    image = np.full((4, 4), 50000, dtype=np.uint16)

    result = ImageProcessor()._convert_to_uint8(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert np.all(result == 195)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(-0.5, 0, id="below_zero"),
        pytest.param(0.0, 0, id="zero"),
        pytest.param(0.5, 128, id="half"),
        pytest.param(1.0, 255, id="one"),
        pytest.param(1.5, 255, id="above_one"),
    ],
)
def test_convert_to_uint8_constant_float_scales_unit_range(value: float, expected: int) -> None:
    image = np.full((4, 4), value, dtype=np.float32)

    result = ImageProcessor()._convert_to_uint8(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert np.all(result == expected)


def test_convert_to_uint8_non_constant_float_preserves_min_max_and_rounds() -> None:
    image = np.array([[[0.25], [0.5], [0.75]]], dtype=np.float64)

    result = ImageProcessor()._convert_to_uint8(image)

    assert result.tolist() == [[[0], [128], [255]]]


def test_convert_to_uint8_non_constant_uint16_preserves_min_max_stretching() -> None:
    image = np.array([[1000, 1100]], dtype=np.uint16)

    result = ImageProcessor()._convert_to_uint8(image)

    assert result.tolist() == [[0, 255]]


def test_convert_to_uint8_sanitizes_non_finite_float_values() -> None:
    image = np.array([[[np.nan], [-np.inf], [np.inf], [0.5]]], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = ImageProcessor()._convert_to_uint8(image)

    assert result.dtype == np.uint8
    assert result.reshape(-1).tolist() == [0, 0, 255, 128]


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        pytest.param(np.nan, 0, id="nan"),
        pytest.param(-np.inf, 0, id="negative_infinity"),
        pytest.param(np.inf, 255, id="positive_infinity"),
    ],
)
def test_convert_to_uint8_constant_non_finite_float_fallback(
    raw_value: float, expected: int
) -> None:
    image = np.full((2, 2), raw_value, dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = ImageProcessor()._convert_to_uint8(image)

    assert result.dtype == np.uint8
    assert np.all(result == expected)


def test_convert_to_uint8_float_bgra_scales_constant_alpha() -> None:
    bgr = np.linspace(0.0, 1.0, 4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    alpha = np.full((4, 4), 0.5, dtype=np.float32)
    image = np.ascontiguousarray(np.dstack([bgr, alpha]))

    result = ImageProcessor()._convert_to_uint8(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert np.all(result[:, :, 3] == 128)


def test_enhance_image_unsupported_channel_count_returns_none(
    tmp_path, write_image, bgr_image, monkeypatch, caplog
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    two_channel = np.zeros((*bgr_image.shape[:2], 2), dtype=np.uint8)
    monkeypatch.setattr(image_processor.cv2, "imread", lambda _path, _flags: two_channel)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().enhance_image(input_path)
    assert result is None
    assert "Unsupported image shape" in caplog.text


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((48,), id="1d"),
        pytest.param((4, 48, 48, 3), id="4d"),
        pytest.param((48, 48, 5), id="3d_five_channels"),
    ],
)
def test_enhance_image_unsupported_shape_returns_none(
    tmp_path, write_image, bgr_image, monkeypatch, caplog, shape
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    unsupported = np.zeros(shape, dtype=np.uint8)
    monkeypatch.setattr(image_processor.cv2, "imread", lambda _path, _flags: unsupported)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().enhance_image(input_path)
    assert result is None
    assert (
        f"Unsupported image shape {shape}: expected grayscale, BGR (HxWx3), or BGRA (HxWx4)"
        in caplog.text
    )


def test_enhance_image_returns_none_on_unexpected_error(
    tmp_path, write_image, bgr_image, monkeypatch, caplog
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)

    def raise_error(*_args, **_kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(ImageProcessor, "_enhance_array", raise_error)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().enhance_image(input_path)
    assert result is None
    assert "Error processing image" in caplog.text
    assert "unexpected failure" in caplog.text


def test_enhance_image_missing_path_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="Invalid image path"):
        ImageProcessor().enhance_image(tmp_path / "missing.jpg")


def test_enhance_image_unsupported_suffix_raises(tmp_path) -> None:
    input_path = tmp_path / "notes.txt"
    input_path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid image path"):
        ImageProcessor().enhance_image(input_path)


def test_enhance_image_directory_with_image_suffix_raises(tmp_path) -> None:
    directory = tmp_path / "photo.jpg"
    directory.mkdir()
    with pytest.raises(ValueError, match="Invalid image path"):
        ImageProcessor().enhance_image(directory)


def test_enhance_image_corrupt_file_returns_none(tmp_path, caplog) -> None:
    input_path = tmp_path / "corrupt.png"
    input_path.write_bytes(b"definitely not an image")
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor().enhance_image(input_path)
    assert result is None
    assert "Failed to load image" in caplog.text


def test_enhance_image_rejects_file_above_max_file_size(
    tmp_path, write_image, bgr_image, caplog
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor(max_file_size=1).enhance_image(input_path)
    assert result is None
    assert "max_file_size" in caplog.text


def test_enhance_image_allows_disabled_file_size_limit(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    result = ImageProcessor(max_file_size=None).enhance_image(input_path)
    assert result is not None


def test_enhance_image_rejects_image_above_max_pixels(
    tmp_path, write_image, bgr_image, caplog
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        result = ImageProcessor(max_pixels=1).enhance_image(input_path)
    assert result is None
    assert "max_pixels" in caplog.text


def test_enhance_image_allows_disabled_pixel_limit(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    result = ImageProcessor(max_pixels=None).enhance_image(input_path)
    assert result is not None


@pytest.mark.parametrize("color_space", SUPPORTED_COLOR_SPACES)
def test_enhance_image_supports_each_color_space(
    tmp_path, write_image, bgr_image, color_space
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    result = ImageProcessor(color_space=color_space).enhance_image(input_path)
    assert result is not None
    assert result.shape == bgr_image.shape
    assert result.dtype == np.uint8


def _mean_absolute_hue_shift_degrees(original: np.ndarray, enhanced: np.ndarray) -> float:
    original_hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    enhanced_hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    hue_shift = (
        np.abs(original_hsv[:, :, 0].astype(np.float64) - enhanced_hsv[:, :, 0].astype(np.float64))
        * 2.0
    )
    hue_shift = np.minimum(hue_shift, 360.0 - hue_shift)
    return float(hue_shift.mean())


def test_xyz_enhancement_preserves_neutral_chromaticity(tmp_path, write_image) -> None:
    size = 48
    gray = np.full((size, size), 80, dtype=np.uint8)
    gray[:, ::2] = 180
    neutral = np.ascontiguousarray(np.dstack([gray, gray, gray]))
    input_path = write_image(tmp_path / "neutral.png", neutral)

    result = ImageProcessor(color_space="XYZ").enhance_image(input_path)

    assert result is not None
    assert not np.array_equal(result, neutral)
    b, g, r = cv2.split(result)
    greenness = g.astype(np.float64) - (r.astype(np.float64) + b.astype(np.float64)) / 2.0
    assert float(np.abs(greenness).mean()) < 2.0
    assert float(np.abs(greenness).max()) < 3.0


def test_xyz_enhancement_has_bounded_hue_shift(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "color.png", bgr_image)
    result = ImageProcessor(color_space="XYZ").enhance_image(input_path)
    assert result is not None
    assert _mean_absolute_hue_shift_degrees(bgr_image, result) < 15.0


def _make_narrow_band_grayscale(size: int = 48) -> np.ndarray:
    """Create a deterministic narrow-band gradient whose CLAHE output stays inside 0-255."""
    ramp = np.linspace(90, 165, size, dtype=np.uint8)
    return np.ascontiguousarray(np.tile(ramp, (size, 1)))


def test_enhance_image_without_normalization(tmp_path, write_image) -> None:
    gray = _make_narrow_band_grayscale()
    image = np.ascontiguousarray(np.dstack([gray, gray, gray]))
    input_path = write_image(tmp_path / "input.png", image)

    result = ImageProcessor(normalize_output=False).enhance_image(input_path)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel, a_channel, b_channel = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    expected = cv2.cvtColor(
        cv2.merge((clahe.apply(l_channel), a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )
    assert result is not None
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result, expected)
    assert result.min() > 0
    assert result.max() < 255

    normalized = ImageProcessor().enhance_image(input_path)
    assert normalized is not None
    assert normalized.min() == 0
    assert normalized.max() == 255
    assert not np.array_equal(result, normalized)


def test_enhance_image_grayscale_without_normalization(tmp_path, write_image) -> None:
    image = _make_narrow_band_grayscale()
    input_path = write_image(tmp_path / "gray.png", image)

    result = ImageProcessor(normalize_output=False).enhance_image(input_path)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    expected = clahe.apply(image)
    assert result is not None
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result, expected)
    assert result.min() > 0
    assert result.max() < 255

    normalized = ImageProcessor().enhance_image(input_path)
    assert normalized is not None
    assert normalized.min() == 0
    assert normalized.max() == 255
    assert not np.array_equal(result, normalized)


@pytest.mark.parametrize("level", [64, 128, 200])
def test_enhance_image_constant_grayscale_preserves_constant_value(
    tmp_path, write_image, level: int
) -> None:
    image = np.full((48, 48), level, dtype=np.uint8)
    input_path = write_image(tmp_path / f"constant_gray_{level}.png", image)

    normalized = ImageProcessor().enhance_image(input_path)
    unnormalized = ImageProcessor(normalize_output=False).enhance_image(input_path)

    assert normalized is not None
    assert unnormalized is not None
    assert normalized.min() == normalized.max() > 0
    assert np.array_equal(normalized, unnormalized)


@pytest.mark.parametrize("level", [100, 128, 200])
def test_enhance_image_constant_bgr_preserves_constant_value(
    tmp_path, write_image, level: int
) -> None:
    image = np.full((48, 48, 3), level, dtype=np.uint8)
    input_path = write_image(tmp_path / f"constant_bgr_{level}.png", image)

    normalized = ImageProcessor().enhance_image(input_path)
    unnormalized = ImageProcessor(normalize_output=False).enhance_image(input_path)

    assert normalized is not None
    assert unnormalized is not None
    assert normalized.min() == normalized.max() > 0
    assert np.array_equal(normalized, unnormalized)


def test_auto_optimize_does_not_mutate_instance_parameters(
    tmp_path, write_image, low_contrast_image, high_contrast_image
) -> None:
    processor = ImageProcessor(clip_limit=1.25, tile_size=4, auto_optimize=True)
    low_path = write_image(tmp_path / "low.png", low_contrast_image)
    high_path = write_image(tmp_path / "high.png", high_contrast_image)

    assert processor.enhance_image(low_path) is not None
    assert processor.enhance_image(high_path) is not None
    assert processor.clip_limit == 1.25
    assert processor.tile_size == 4


def test_auto_optimize_batch_is_deterministic_under_concurrency(
    tmp_path, write_image, low_contrast_image, high_contrast_image
) -> None:
    input_dir = tmp_path / "in"
    inputs = {
        "low_a.png": low_contrast_image,
        "high_a.png": high_contrast_image,
        "low_b.png": low_contrast_image.copy(),
        "high_b.png": high_contrast_image.copy(),
    }
    paths = {name: write_image(input_dir / name, image) for name, image in inputs.items()}

    expected: dict[str, np.ndarray] = {}
    for name, path in paths.items():
        single_result = ImageProcessor(auto_optimize=True).enhance_image(path)
        assert single_result is not None
        expected[name] = single_result

    processor = ImageProcessor(auto_optimize=True)
    output_dir = tmp_path / "out"
    expected_statuses = sorted((name, "Success") for name in inputs)
    for _attempt in range(3):
        results = processor.batch_process(input_dir, output_dir, max_workers=4, show_progress=False)
        assert results == expected_statuses
        for name, expected_image in expected.items():
            saved = cv2.imread(str(output_dir / f"enhanced_{name}"), cv2.IMREAD_UNCHANGED)
            assert saved is not None
            assert np.array_equal(saved, expected_image), f"output for {name} changed"

    assert processor.clip_limit == 2.0
    assert processor.tile_size == 8


def test_to_grayscale_handles_all_supported_layouts(grayscale_image, bgr_image, bgra_image) -> None:
    processor = ImageProcessor()

    assert np.array_equal(processor._to_grayscale(grayscale_image), grayscale_image)
    assert np.array_equal(
        processor._to_grayscale(grayscale_image[:, :, np.newaxis]), grayscale_image
    )
    assert np.array_equal(
        processor._to_grayscale(bgr_image),
        cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY),
    )
    assert np.array_equal(
        processor._to_grayscale(bgra_image),
        cv2.cvtColor(bgra_image, cv2.COLOR_BGRA2GRAY),
    )


def test_optimize_parameters_medium_entropy_branch() -> None:
    rng = np.random.default_rng(7)
    random_gray = rng.integers(64, 192, (48, 48), dtype=np.uint8)

    clip_limit, tile_size = ImageProcessor()._optimize_parameters(random_gray)

    assert clip_limit == 3.0
    assert tile_size == 8


@pytest.mark.parametrize(
    ("pixel_value", "expected_clip_limit", "expected_tile_size"),
    [
        pytest.param(40, 3.6, 16, id="dark"),
        pytest.param(220, 2.4, 16, id="bright"),
    ],
)
def test_optimize_parameters_brightness_branches(
    pixel_value, expected_clip_limit, expected_tile_size
) -> None:
    image = np.full((48, 48), pixel_value, dtype=np.uint8)

    clip_limit, tile_size = ImageProcessor()._optimize_parameters(image)

    assert clip_limit == pytest.approx(expected_clip_limit)
    assert tile_size == expected_tile_size


def test_get_version_falls_back_to_unknown_when_package_is_missing(monkeypatch) -> None:
    def raise_not_found(_name: str) -> str:
        raise image_processor.importlib.metadata.PackageNotFoundError("enhanced-image-processor")

    monkeypatch.setattr(image_processor.importlib.metadata, "version", raise_not_found)

    assert image_processor._get_version() == "unknown"


def test_batch_process_raises_for_non_directory_input(tmp_path) -> None:
    processor = ImageProcessor()
    with pytest.raises(ValueError):
        processor.batch_process(tmp_path / "missing", tmp_path / "out")

    file_path = tmp_path / "not_a_dir.png"
    file_path.write_bytes(b"data")
    with pytest.raises(ValueError):
        processor.batch_process(file_path, tmp_path / "out")


def test_batch_process_empty_directory_returns_empty_list(tmp_path) -> None:
    input_dir = tmp_path / "empty"
    input_dir.mkdir()
    output_dir = tmp_path / "out"
    results = ImageProcessor().batch_process(input_dir, output_dir, show_progress=False)
    assert results == []
    assert not output_dir.exists()


@pytest.mark.parametrize("max_workers", [0, -1])
def test_batch_process_rejects_non_positive_max_workers(tmp_path, max_workers: int) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    output_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="max_workers"):
        ImageProcessor().batch_process(
            empty_dir, output_dir, max_workers=max_workers, show_progress=False
        )

    with pytest.raises(ValueError, match="max_workers"):
        ImageProcessor().batch_process(
            tmp_path / "missing", output_dir, max_workers=max_workers, show_progress=False
        )

    assert not output_dir.exists()


def test_batch_process_skips_directories_named_like_images(
    tmp_path, write_image, bgr_image
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "real.png", bgr_image)
    (input_dir / "fake.jpg").mkdir()
    (input_dir / "notes.txt").write_text("hello", encoding="utf-8")

    output_dir = tmp_path / "out"
    results = ImageProcessor().batch_process(input_dir, output_dir, show_progress=False)
    assert results == [("real.png", "Success")]
    assert {path.name for path in output_dir.iterdir()} == {"enhanced_real.png"}


def test_batch_process_processes_multiple_images(
    tmp_path, write_image, bgr_image, grayscale_image
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    write_image(input_dir / "two.png", grayscale_image)
    output_dir = tmp_path / "out"

    results = ImageProcessor().batch_process(
        input_dir, output_dir, max_workers=2, show_progress=False
    )
    assert sorted(results) == [("one.png", "Success"), ("two.png", "Success")]
    assert (output_dir / "enhanced_one.png").is_file()
    assert (output_dir / "enhanced_two.png").is_file()


def test_batch_process_returns_results_in_sorted_path_order(
    tmp_path, write_image, bgr_image, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    for name in ("c.png", "a.png", "b.png"):
        write_image(input_dir / name, bgr_image)

    release_a = threading.Event()
    completed: list[str] = []
    lock = threading.Lock()

    def fake_process_single_image(input_path, _output_dir) -> str:
        if input_path.name == "a.png":
            assert release_a.wait(timeout=5)
            return "Success"
        with lock:
            completed.append(input_path.name)
            if len(completed) == 2:
                release_a.set()
        return "Success"

    processor = ImageProcessor()
    monkeypatch.setattr(processor, "_process_single_image", fake_process_single_image)

    results = processor.batch_process(
        input_dir, tmp_path / "out", max_workers=3, show_progress=False
    )

    assert results == [
        ("a.png", "Success"),
        ("b.png", "Success"),
        ("c.png", "Success"),
    ]


def test_batch_process_respects_show_progress_flag(
    tmp_path, write_image, bgr_image, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    output_dir = tmp_path / "out"
    recorded_disable: list[bool] = []

    def fake_tqdm(*_args, **kwargs):
        recorded_disable.append(kwargs["disable"])
        return contextlib.nullcontext(SimpleNamespace(update=lambda _n=1: None))

    monkeypatch.setattr(image_processor, "tqdm", fake_tqdm)
    processor = ImageProcessor()

    assert processor.batch_process(input_dir, output_dir, show_progress=False) == [
        ("one.png", "Success")
    ]
    assert processor.batch_process(input_dir, output_dir, show_progress=True) == [
        ("one.png", "Success")
    ]
    assert recorded_disable == [True, False]


def test_batch_process_reports_save_failure(tmp_path, write_image, bgr_image, monkeypatch) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    processor = ImageProcessor()
    monkeypatch.setattr(processor, "save_image", lambda _image, _path: False)

    results = processor.batch_process(input_dir, tmp_path / "out", show_progress=False)
    assert results == [("one.png", "Failed to save")]


def test_batch_process_reports_enhancement_failure(
    tmp_path, write_image, bgr_image, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    processor = ImageProcessor()
    monkeypatch.setattr(processor, "enhance_image", lambda _path: None)

    results = processor.batch_process(input_dir, tmp_path / "out", show_progress=False)
    assert results == [("one.png", "Enhancement failed")]


def test_batch_process_reports_exception_as_error_status(
    tmp_path, write_image, bgr_image, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    processor = ImageProcessor()

    def raise_error(_path):
        raise RuntimeError("boom")

    monkeypatch.setattr(processor, "enhance_image", raise_error)
    results = processor.batch_process(input_dir, tmp_path / "out", show_progress=False)
    assert results == [("one.png", "Error: boom")]


def test_batch_process_reports_future_exception_as_error_status(
    tmp_path, write_image, bgr_image, monkeypatch, caplog
) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)

    def raise_error(*_args, **_kwargs):
        raise RuntimeError("worker boom")

    monkeypatch.setattr(ImageProcessor, "_process_single_image", raise_error)
    processor = ImageProcessor()
    with caplog.at_level(logging.ERROR, logger="image_processor"):
        results = processor.batch_process(input_dir, tmp_path / "out", show_progress=False)
    assert results == [("one.png", "Error: worker boom")]
    assert "Error processing" in caplog.text
