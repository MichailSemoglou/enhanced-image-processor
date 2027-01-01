"""Enhance image contrast with CLAHE (Contrast Limited Adaptive Histogram Equalization).

``ImageProcessor`` handles single images and directory batches, and the module
also provides the ``image-processor`` command-line entry point.
"""

import argparse
import importlib.metadata
import logging
import math
import operator
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

__all__ = ["ImageProcessor"]

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Color spaces supported by ImageProcessor and the CLI --color-space option.
SUPPORTED_COLOR_SPACES: tuple[str, ...] = ("LAB", "HSV", "YUV", "YCrCb", "HLS", "XYZ", "LUV")
_SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".tiff",
        ".bmp",
        ".webp",
        ".ppm",
        ".pgm",
        ".pbm",
        ".sr",
        ".ras",
        # High dynamic range formats
        ".exr",
        ".hdr",
        ".pic",
    }
)

# CLAHE, CLI, and input-limit defaults shared by the class and the parser.
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_SIZE = 8
DEFAULT_COLOR_SPACE = "LAB"
DEFAULT_WORKERS = 4
DEFAULT_MAX_FILE_SIZE_MB = 256
DEFAULT_MAX_MEGAPIXELS = 100
_BYTES_PER_MIB = 1024 * 1024
_PIXELS_PER_MEGAPIXEL = 1_000_000
DEFAULT_MAX_FILE_SIZE_BYTES = DEFAULT_MAX_FILE_SIZE_MB * _BYTES_PER_MIB
DEFAULT_MAX_PIXELS = DEFAULT_MAX_MEGAPIXELS * _PIXELS_PER_MEGAPIXEL
_STATUS_SUCCESS = "Success"


@dataclass(frozen=True)
class _ColorSpaceSpec:
    """BGR conversion codes and luminance channel index for one color space."""

    to_color_space: int
    from_color_space: int
    luminance_channel_index: int


_COLOR_SPACE_SPECS: dict[str, _ColorSpaceSpec] = {
    "LAB": _ColorSpaceSpec(cv2.COLOR_BGR2LAB, cv2.COLOR_LAB2BGR, 0),  # L channel
    "HSV": _ColorSpaceSpec(cv2.COLOR_BGR2HSV, cv2.COLOR_HSV2BGR, 2),  # V channel
    "YUV": _ColorSpaceSpec(cv2.COLOR_BGR2YUV, cv2.COLOR_YUV2BGR, 0),  # Y channel
    "YCrCb": _ColorSpaceSpec(cv2.COLOR_BGR2YCrCb, cv2.COLOR_YCrCb2BGR, 0),  # Y channel
    "HLS": _ColorSpaceSpec(cv2.COLOR_BGR2HLS, cv2.COLOR_HLS2BGR, 1),  # L channel
    "XYZ": _ColorSpaceSpec(cv2.COLOR_BGR2XYZ, cv2.COLOR_XYZ2BGR, 1),  # Y channel
    "LUV": _ColorSpaceSpec(cv2.COLOR_BGR2LUV, cv2.COLOR_LUV2BGR, 0),  # L channel
}


def _validate_optional_positive_int(name: str, value: int | None) -> int | None:
    """Return a validated positive integer or None for an optional limit."""
    if value is None:
        return None
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer or None") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return int(parsed)


class ImageProcessor:
    """Enhance image contrast with CLAHE in a configurable color space."""

    def __init__(
        self,
        clip_limit: float = DEFAULT_CLIP_LIMIT,
        tile_size: int = DEFAULT_TILE_SIZE,
        color_space: str = DEFAULT_COLOR_SPACE,
        normalize_output: bool = True,
        auto_optimize: bool = False,
        max_file_size: int | None = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_pixels: int | None = DEFAULT_MAX_PIXELS,
    ) -> None:
        """
        Initialize the processor with CLAHE parameters and input limits.

        Args:
            clip_limit: Finite positive threshold for contrast limiting. Default is 2.0.
            tile_size: Integer grid size of at least 2 for histogram equalization.
                Integer-like objects such as ``np.int64`` are accepted and stored
                as a plain ``int``. Default is 8.
            color_space: One of LAB, HSV, YUV, YCrCb, HLS, XYZ, or LUV. Default is LAB.
            normalize_output: Min-max normalize the output image. Default is True.
            auto_optimize: Tune CLAHE parameters per image. Default is False.
            max_file_size: Maximum input file size in bytes before decoding. Set to
                None to disable the limit. Default is 256 MiB.
            max_pixels: Maximum decoded image size in pixels. Set to None to disable
                the limit. Default is 100 megapixels.

        Raises:
            ValueError: If clip_limit is non-finite or not positive, tile_size is not
                an integer of at least 2, color_space is unsupported, or a limit is not
                a positive integer or None.
        """
        if not math.isfinite(clip_limit) or clip_limit <= 0:
            raise ValueError("clip_limit must be a finite positive number")
        try:
            tile_size_int = operator.index(tile_size)
        except TypeError as exc:
            raise ValueError("tile_size must be an integer") from exc
        if tile_size_int < 2:
            raise ValueError("tile_size must be at least 2")
        if color_space not in SUPPORTED_COLOR_SPACES:
            raise ValueError(f"color_space must be one of: {', '.join(SUPPORTED_COLOR_SPACES)}")
        max_file_size_value = _validate_optional_positive_int("max_file_size", max_file_size)
        max_pixels_value = _validate_optional_positive_int("max_pixels", max_pixels)

        self.clip_limit = clip_limit
        self.tile_size = int(tile_size_int)
        self.color_space = color_space
        self.normalize_output = normalize_output
        self.auto_optimize = auto_optimize
        self.max_file_size = max_file_size_value
        self.max_pixels = max_pixels_value

        self.supported_formats = set(_SUPPORTED_IMAGE_FORMATS)
        self._color_space_specs = _COLOR_SPACE_SPECS

    def enhance_image(self, image_path: str | Path) -> np.ndarray | None:
        """
        Apply CLAHE enhancement to a single image.

        Supports grayscale (2D or HxWx1), BGR (HxWx3), and BGRA (HxWx4) images.
        BGRA alpha is preserved and only the BGR channels are enhanced. Non-8-bit
        inputs are converted to 8-bit first; for BGRA images the alpha channel is
        converted independently so it neither affects nor is affected by BGR
        values. Floating-point alpha is treated as normalized [0, 1] opacity.
        Files larger than ``max_file_size`` before decoding and images larger than
        ``max_pixels`` after decoding are rejected with a logged error.

        Args:
            image_path: Path to the input image.

        Returns:
            The enhanced image, or ``None`` when the image cannot be loaded, exceeds
            a configured limit, or cannot be processed.

        Raises:
            ValueError: If the path is not an existing file or the format is unsupported.
        """
        image_path = Path(image_path)

        if not self._is_valid_image_path(image_path):
            raise ValueError(f"Invalid image path or unsupported format: {image_path}")

        try:
            if self._exceeds_file_size_limit(image_path):
                logger.error(
                    f"Image file exceeds max_file_size ({self.max_file_size} bytes): {image_path}"
                )
                return None

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                logger.error(f"Failed to load image: {image_path}")
                return None

            if self._exceeds_pixel_limit(img):
                logger.error(f"Image exceeds max_pixels ({self.max_pixels} pixels): {image_path}")
                return None

            if img.dtype != np.uint8:
                img = self._convert_to_uint8(img)

            # Keep effective parameters local; auto-optimization never mutates instance state.
            clip_limit, tile_size = self.clip_limit, self.tile_size
            if self.auto_optimize:
                clip_limit, tile_size = self._optimize_parameters(img)
                logger.info(
                    f"Using optimized parameters: clip_limit={clip_limit:.1f}, "
                    f"tile_size={tile_size}"
                )

            return self._enhance_array(img, clip_limit, tile_size)

        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return None

    def save_image(
        self, image: np.ndarray, output_path: str | Path, create_dirs: bool = True
    ) -> bool:
        """
        Save an image to disk.

        Args:
            image: Image to save.
            output_path: Destination path.
            create_dirs: Create missing parent directories before writing. Default is True.

        Returns:
            ``True`` if the save succeeded, ``False`` otherwise.
        """
        output_path = Path(output_path)

        try:
            if create_dirs:
                output_path.parent.mkdir(parents=True, exist_ok=True)

            written = cv2.imwrite(str(output_path), image)
            if not written:
                logger.error(f"Failed to save image to {output_path}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error saving image to {output_path}: {e}")
            return False

    def batch_process(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        max_workers: int = 4,
        show_progress: bool = True,
    ) -> list[tuple[str, str]]:
        """
        Enhance every supported image in a directory using a thread pool.

        Args:
            input_dir: Directory containing input images.
            output_dir: Directory for saving processed images.
            max_workers: Maximum number of concurrent threads; must be at least 1.
            show_progress: Show a progress bar while processing. Default is True.

        Returns:
            ``(filename, status)`` tuples ordered by input filename.

        Raises:
            ValueError: If max_workers is less than 1, or input_dir does not exist or
                is not a directory.
        """
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        input_dir = Path(input_dir)
        output_dir = Path(output_dir)

        image_files = self._collect_image_files(input_dir)
        if not image_files:
            logger.warning(f"No supported image files found in {input_dir}")
            return []

        results = self._run_batch(image_files, output_dir, max_workers, show_progress)
        self._log_batch_summary(results)
        return results

    def _is_valid_image_path(self, path: Path) -> bool:
        """Return True when path is an existing file with a supported extension."""
        return path.is_file() and path.suffix.lower() in self.supported_formats

    def _exceeds_file_size_limit(self, path: Path) -> bool:
        """Return True when the file exceeds max_file_size."""
        if self.max_file_size is None:
            return False
        return path.stat().st_size > self.max_file_size

    def _exceeds_pixel_limit(self, img: np.ndarray) -> bool:
        """Return True when a supported image layout exceeds max_pixels."""
        if self.max_pixels is None or img.ndim not in (2, 3):
            return False
        return img.shape[0] * img.shape[1] > self.max_pixels

    def _collect_image_files(self, input_dir: Path) -> list[Path]:
        """Validate input_dir and return its supported image files sorted by path."""
        if not input_dir.is_dir():
            raise ValueError(f"Input directory does not exist or is not a directory: {input_dir}")
        return sorted(
            f
            for f in input_dir.glob("*")
            if f.is_file() and f.suffix.lower() in self.supported_formats
        )

    def _run_batch(
        self,
        image_files: list[Path],
        output_dir: Path,
        max_workers: int,
        show_progress: bool,
    ) -> list[tuple[str, str]]:
        """Process image files concurrently and return (filename, status) tuples in order."""
        results_by_path: dict[Path, tuple[str, str]] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(self._process_single_image, input_path, output_dir): input_path
                for input_path in image_files
            }

            with tqdm(
                total=len(future_to_file),
                desc="Processing images",
                unit="image",
                disable=not show_progress,
            ) as pbar:
                for future in as_completed(future_to_file):
                    input_path = future_to_file[future]
                    pbar.update(1)

                    try:
                        status = future.result()
                    except Exception as e:
                        status = f"Error: {e}"
                        logger.error(f"Error processing {input_path}: {e}")

                    results_by_path[input_path] = (input_path.name, status)

        return [results_by_path[input_path] for input_path in image_files]

    def _log_batch_summary(self, results: list[tuple[str, str]]) -> None:
        """Log a summary of batch processing results."""
        success_count = sum(1 for _, status in results if status == _STATUS_SUCCESS)
        logger.info(
            f"Processed {len(results)} images: {success_count} successful, "
            f"{len(results) - success_count} failed"
        )

    def _process_single_image(self, input_path: Path, output_dir: Path) -> str:
        """Enhance one file into output_dir and return its status string."""
        enhanced_image = self.enhance_image(input_path)
        if enhanced_image is None:
            return "Enhancement failed"

        output_path = output_dir / f"enhanced_{input_path.name}"
        if self.save_image(enhanced_image, output_path):
            return _STATUS_SUCCESS
        return "Failed to save"

    def _convert_to_uint8(self, img: np.ndarray) -> np.ndarray:
        """Convert a non-uint8 image to uint8, converting BGRA alpha independently of BGR."""
        if img.ndim == 3 and img.shape[2] == 4:
            bgr = np.ascontiguousarray(img[:, :, :3])
            alpha = img[:, :, 3]
            bgr_8bit = self._array_to_uint8(bgr)
            alpha_8bit = self._alpha_to_uint8(alpha)
            return self._merge_bgr_with_alpha(bgr_8bit, alpha_8bit)

        return self._array_to_uint8(img)

    @staticmethod
    def _merge_bgr_with_alpha(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Merge a BGR array and an alpha plane into a BGRA array."""
        b, g, r = cv2.split(bgr)
        return cv2.merge((b, g, r, alpha))

    def _array_to_uint8(self, array: np.ndarray) -> np.ndarray:
        """
        Convert a non-uint8 array to uint8.

        Non-constant arrays are min-max stretched to 0-255. Constant arrays fall
        back to dtype-range scaling (integers by dtype maximum, floats as [0, 1]
        values), and non-finite floats map to finite endpoints before conversion.
        """
        if np.issubdtype(array.dtype, np.floating):
            array = self._sanitize_float_array(array)

        if array.min() == array.max():
            return self._constant_array_to_uint8(array)

        normalized = cv2.normalize(array, np.empty_like(array), 0, 255, cv2.NORM_MINMAX)
        return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)

    @staticmethod
    def _sanitize_float_array(array: np.ndarray) -> np.ndarray:
        """
        Replace non-finite float values with finite endpoints.

        NaN and negative infinity map to 0.0; positive infinity maps to 1.0.
        """
        return np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)

    @staticmethod
    def _constant_array_to_uint8(array: np.ndarray) -> np.ndarray:
        """Scale a constant by its dtype range so it does not collapse to zero."""
        if np.issubdtype(array.dtype, np.integer):
            return ImageProcessor._scale_integer_to_uint8(array)
        scaled = np.clip(array, 0.0, 1.0) * 255.0
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

    @staticmethod
    def _scale_integer_to_uint8(array: np.ndarray) -> np.ndarray:
        """Scale an integer array by its dtype maximum into 0-255 and round."""
        max_value = float(np.iinfo(array.dtype).max)
        scaled = array.astype(np.float64) * (255.0 / max_value)
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

    def _alpha_to_uint8(self, alpha: np.ndarray) -> np.ndarray:
        """
        Convert a non-uint8 alpha plane to uint8 independently of BGR.

        Integer dtypes scale by the dtype maximum so full opacity maps to 255
        (65535 -> 255 for uint16). Floating-point dtypes are treated as [0, 1]
        opacity: non-finite values are sanitized, out-of-range values are
        clipped, and the result is scaled and rounded.
        """
        if np.issubdtype(alpha.dtype, np.integer):
            return self._scale_integer_to_uint8(alpha)

        sanitized = self._sanitize_float_array(alpha)
        scaled_alpha = np.clip(sanitized, 0.0, 1.0) * 255.0
        return np.rint(scaled_alpha).astype(np.uint8)

    def _enhance_array(
        self, img: np.ndarray, clip_limit: float, tile_size: int
    ) -> np.ndarray | None:
        """Dispatch enhancement by channel layout: grayscale, BGR, or BGRA."""
        if img.ndim == 2:
            return self._enhance_grayscale(img, clip_limit, tile_size)

        channels = img.shape[2] if img.ndim == 3 else None
        if channels == 1:
            return self._enhance_grayscale(img[:, :, 0], clip_limit, tile_size)
        if channels == 3:
            return self._enhance_bgr(img, clip_limit, tile_size)
        if channels == 4:
            alpha = np.ascontiguousarray(img[:, :, 3])
            bgr = np.ascontiguousarray(img[:, :, :3])
            enhanced_bgr = self._enhance_bgr(bgr, clip_limit, tile_size)
            return self._merge_bgr_with_alpha(enhanced_bgr, alpha)

        logger.error(
            f"Unsupported image shape {img.shape}: expected grayscale, BGR (HxWx3), or BGRA (HxWx4)"
        )
        return None

    def _enhance_grayscale(self, gray: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
        """Apply CLAHE to a 2D uint8 grayscale image."""
        enhanced_gray = self._apply_clahe(gray, clip_limit, tile_size)
        if self.normalize_output:
            return self._normalize_uint8_output(enhanced_gray)
        return enhanced_gray

    @staticmethod
    def _apply_clahe(channel: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
        """Apply CLAHE to a single uint8 channel and return the result."""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(np.ascontiguousarray(channel))

    @staticmethod
    def _normalize_uint8_output(image: np.ndarray) -> np.ndarray:
        """Min-max normalize a uint8 image unless it is constant."""
        if image.min() == image.max():
            return image
        return cv2.normalize(image, np.empty_like(image), 0, 255, cv2.NORM_MINMAX)

    def _enhance_bgr(self, img: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
        """Enhance a 3-channel BGR image in the configured color space."""
        spec = self._color_space_specs[self.color_space]
        converted = cv2.cvtColor(img, spec.to_color_space)
        channels = list(cv2.split(converted))

        original_luminance = channels[spec.luminance_channel_index]
        channels[spec.luminance_channel_index] = self._apply_clahe(
            original_luminance, clip_limit, tile_size
        )

        if self.color_space == "XYZ":
            channels = self._scale_xyz_channels(channels, original_luminance)

        enhanced_color = cv2.merge(channels)
        enhanced_image = cv2.cvtColor(enhanced_color, spec.from_color_space)

        if self.normalize_output:
            enhanced_image = self._normalize_uint8_output(enhanced_image)

        return enhanced_image

    def _scale_xyz_channels(
        self, channels: list[np.ndarray], original_y: np.ndarray
    ) -> list[np.ndarray]:
        """
        Scale the XYZ X and Z channels by the CLAHE luminance ratio.

        XYZ is a linear tristimulus space, so scaling X and Z by the same
        per-pixel ratio applied to Y preserves chromaticity and avoids a color
        cast when luminance changes.
        """
        enhanced_y = channels[1]
        ratio = np.divide(
            enhanced_y.astype(np.float32),
            original_y.astype(np.float32),
            out=np.ones_like(original_y, dtype=np.float32),
            where=original_y > 0,
        )
        scaled_x = self._scale_channel_to_uint8(channels[0], ratio)
        scaled_z = self._scale_channel_to_uint8(channels[2], ratio)
        return [scaled_x, enhanced_y, scaled_z]

    @staticmethod
    def _scale_channel_to_uint8(channel: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        """Scale an 8-bit channel by a ratio, clip to 0-255, and round."""
        scaled = channel.astype(np.float32) * ratio
        return np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)

    def _to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert a grayscale, BGR, or BGRA image to a single-channel 2D array."""
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        if img.ndim == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.ndim == 3 and img.shape[2] == 1:
            return img[:, :, 0]
        return img

    def _optimize_parameters(self, img: np.ndarray) -> tuple[float, int]:
        """Tune clip_limit and tile_size from contrast, entropy, and brightness."""
        gray = self._to_grayscale(img)

        contrast = self._calculate_contrast(gray)
        entropy = self._calculate_entropy(gray)
        brightness = self._calculate_brightness(gray)

        if contrast < 0.3:  # Low contrast image
            clip_limit = 3.0
        else:  # Medium contrast
            clip_limit = 2.0

        if entropy < 6.0:  # Low detail
            tile_size = 16
        elif entropy > 7.5:  # High detail
            tile_size = 6
        else:  # Medium detail
            tile_size = 8

        if brightness < 0.3:  # Dark image
            clip_limit *= 1.2
        elif brightness > 0.7:  # Bright image
            clip_limit *= 0.8

        logger.debug(f"Optimized parameters - Clip limit: {clip_limit:.1f}, tile_size: {tile_size}")

        return clip_limit, tile_size

    def _calculate_contrast(self, img: np.ndarray) -> float:
        """Return contrast as standard deviation scaled to [0, 1]."""
        return float(np.std(img) / 255.0)

    def _calculate_entropy(self, img: np.ndarray) -> float:
        """Return Shannon entropy of the 8-bit histogram in bits."""
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]  # Remove zero probabilities
        return float(-np.sum(hist * np.log2(hist)))

    def _calculate_brightness(self, img: np.ndarray) -> float:
        """Return mean intensity scaled to [0, 1]."""
        return float(np.mean(img) / 255.0)


def _get_version() -> str:
    """Return the installed package version, or ``unknown`` when not installed."""
    try:
        return importlib.metadata.version("enhanced-image-processor")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _parse_int_argument(value: str) -> int:
    """Parse an integer CLI argument or raise argparse.ArgumentTypeError."""
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc


def _positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers."""
    parsed = _parse_int_argument(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {parsed}")
    return parsed


def _positive_float(value: str) -> float:
    """Argparse type validator for strictly positive finite floats."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value}")
    return parsed


def _min_two_int(value: str) -> int:
    """Argparse type validator for integers of at least 2."""
    parsed = _parse_int_argument(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {parsed}")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="image-processor",
        description="Enhance image contrast using CLAHE.",
    )
    parser.add_argument("input", help="Input image file or directory of images.")
    parser.add_argument("output", help="Output image file or output directory.")
    parser.add_argument(
        "--clip-limit",
        type=_positive_float,
        default=DEFAULT_CLIP_LIMIT,
        help=f"CLAHE clip limit (default: {DEFAULT_CLIP_LIMIT}).",
    )
    parser.add_argument(
        "--tile-size",
        type=_min_two_int,
        default=DEFAULT_TILE_SIZE,
        help=f"CLAHE tile grid size (default: {DEFAULT_TILE_SIZE}).",
    )
    parser.add_argument(
        "--color-space",
        choices=SUPPORTED_COLOR_SPACES,
        default=DEFAULT_COLOR_SPACE,
        help=f"Color space used for enhancement (default: {DEFAULT_COLOR_SPACE}).",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Automatically optimize CLAHE parameters per image.",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable output min-max normalization.",
    )
    parser.add_argument(
        "--max-file-mb",
        type=_positive_int,
        default=DEFAULT_MAX_FILE_SIZE_MB,
        help=f"Maximum input file size in MiB (default: {DEFAULT_MAX_FILE_SIZE_MB}).",
    )
    parser.add_argument(
        "--max-megapixels",
        type=_positive_int,
        default=DEFAULT_MAX_MEGAPIXELS,
        help=f"Maximum decoded image size in megapixels (default: {DEFAULT_MAX_MEGAPIXELS}).",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=DEFAULT_WORKERS,
        help=f"Number of worker threads for batch mode (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the batch progress bar.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )
    return parser


def _run_batch_mode(
    processor: ImageProcessor,
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> int:
    """Run directory batch mode and return the CLI exit code."""
    try:
        results = processor.batch_process(
            input_path,
            output_path,
            max_workers=args.workers,
            show_progress=not args.no_progress,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not results:
        print(f"Error: no supported image files found in {input_path}", file=sys.stderr)
        return 1

    failures = [name for name, status in results if status != _STATUS_SUCCESS]
    if failures:
        print(f"Error: {len(failures)} image(s) failed: {', '.join(failures)}", file=sys.stderr)
        return 1

    return 0


def _run_file_mode(processor: ImageProcessor, input_path: Path, output_path: Path) -> int:
    """Run single-file mode and return the CLI exit code."""
    try:
        enhanced = processor.enhance_image(input_path)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if enhanced is None:
        print(f"Error: failed to process image: {input_path}", file=sys.stderr)
        return 1

    if not processor.save_image(enhanced, output_path):
        print(f"Error: failed to save image: {output_path}", file=sys.stderr)
        return 1

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for single-image and batch enhancement."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        processor = ImageProcessor(
            clip_limit=args.clip_limit,
            tile_size=args.tile_size,
            color_space=args.color_space,
            normalize_output=not args.no_normalize,
            auto_optimize=args.auto,
            max_file_size=args.max_file_mb * _BYTES_PER_MIB,
            max_pixels=args.max_megapixels * _PIXELS_PER_MEGAPIXEL,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_dir():
        return _run_batch_mode(processor, input_path, output_path, args)

    return _run_file_mode(processor, input_path, output_path)


if __name__ == "__main__":
    raise SystemExit(main())
