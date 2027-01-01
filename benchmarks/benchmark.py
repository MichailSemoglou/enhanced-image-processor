"""Benchmark CLAHE enhancement across all supported color spaces.

Reusable helpers for the benchmark notebook (bundled sample path, timing, and
report formatting) live here alongside a CLI entry point that times
``ImageProcessor.enhance_image`` for each color space on the bundled 1920x1280
sample photo (``benchmarks/sample.jpg``) and prints a Markdown table of the
averages with environment details.

Usage:
    python benchmarks/benchmark.py
"""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from image_processor import SUPPORTED_COLOR_SPACES, ImageProcessor

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080
RUNS = 3
SEED = 42
BUNDLED_IMAGE_PATH = Path(__file__).resolve().parent / "sample.jpg"


@dataclass(frozen=True)
class BenchmarkResult:
    """Average enhancement time for one color space."""

    color_space: str
    average_seconds: float


QUALITY_COMPONENT_ORDER: tuple[str, ...] = (
    "contrast",
    "local_detail",
    "entropy",
    "hue",
    "chroma",
    "clipping",
    "oversaturation",
    "flat_region_noise",
)

QUALITY_COMPONENT_LABELS: dict[str, str] = {
    "contrast": "Contrast\n+20",
    "local_detail": "Detail\n+20",
    "entropy": "Entropy\n+10",
    "hue": "Hue\n+30",
    "chroma": "Chroma\n+20",
    "clipping": "Clip\n−15",
    "oversaturation": "Oversat\n−5",
    "flat_region_noise": "Noise\n−10",
}

QUALITY_COMPONENT_WEIGHTS: dict[str, float] = {
    "contrast": 20.0,
    "local_detail": 20.0,
    "entropy": 10.0,
    "hue": 30.0,
    "chroma": 20.0,
    "clipping": -15.0,
    "oversaturation": -5.0,
    "flat_region_noise": -10.0,
}

QUALITY_PENALTY_COMPONENTS: frozenset[str] = frozenset(
    {"clipping", "oversaturation", "flat_region_noise"}
)
ORIGINAL_BASELINE_SCORE = 50.0
_QUALITY_TIE_MARGIN = 2.0
_EPSILON = 1e-6
# Original-signal floors in OpenCV float L* units (L* spans 0-100, so 1.0 L*
# is roughly 2.55 gray levels on a 0-255 scale). Below these floors the
# contrast/local-detail ratios are treated as 1.0 (no measurable gain) so
# near-flat originals cannot produce inflated ratios and near-full scores.
_CONTRAST_SIGNAL_FLOOR = 1.0
_LOCAL_DETAIL_SIGNAL_FLOOR = 1.0


@dataclass(frozen=True)
class QualityComponentSpec:
    """Rubric metadata for one quality-score component."""

    key: str
    label: str
    weight: float
    is_penalty: bool


QUALITY_COMPONENTS: tuple[QualityComponentSpec, ...] = tuple(
    QualityComponentSpec(
        key=key,
        label=QUALITY_COMPONENT_LABELS[key],
        weight=QUALITY_COMPONENT_WEIGHTS[key],
        is_penalty=key in QUALITY_PENALTY_COMPONENTS,
    )
    for key in QUALITY_COMPONENT_ORDER
)


@dataclass(frozen=True)
class QualityBreakdown:
    """Computational quality score, signed component points, and raw metrics."""

    score: float
    components: dict[str, float]
    metrics: dict[str, float]


@dataclass(frozen=True)
class ColorSpaceQuality:
    """Computational quality result for one color space."""

    color_space: str
    score: float
    components: dict[str, float]
    metrics: dict[str, float]


def make_synthetic_image(width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> np.ndarray:
    """Create a seeded synthetic BGR uint8 image with gradients and noise."""
    rng = np.random.default_rng(SEED)
    horizontal = np.linspace(30.0, 220.0, width, dtype=np.float32)[None, :]
    vertical = np.linspace(60.0, 200.0, height, dtype=np.float32)[:, None]
    base = (horizontal + vertical) / 2.0
    noise = rng.normal(0.0, 18.0, size=(height, width)).astype(np.float32)

    image = np.empty((height, width, 3), dtype=np.uint8)
    for channel, offset in enumerate((0.0, 12.0, -12.0)):
        channel_values = np.clip(base + noise + offset, 0.0, 255.0)
        image[:, :, channel] = channel_values.astype(np.uint8)
    return image


def write_benchmark_image(image: np.ndarray, path: Path) -> Path:
    """Write a benchmark image to disk and return its path."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        written = cv2.imwrite(str(path), image)
    except Exception as exc:
        raise RuntimeError(f"Failed to write benchmark image: {path}") from exc
    if not written:
        raise RuntimeError(f"Failed to write benchmark image: {path}")
    return path


def time_processor(image_path: Path, processor: ImageProcessor, runs: int = RUNS) -> float:
    """Return the average enhancement time in seconds for one processor."""
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    warmup = processor.enhance_image(image_path)
    if warmup is None:
        raise RuntimeError(f"Warm-up enhancement failed for color space: {processor.color_space}")

    total = 0.0
    for _ in range(runs):
        start = time.perf_counter()
        enhanced = processor.enhance_image(image_path)
        elapsed = time.perf_counter() - start
        if enhanced is None:
            raise RuntimeError(f"Enhancement failed for color space: {processor.color_space}")
        total += elapsed

    return total / runs


def time_color_space(
    image_path: Path,
    color_space: str,
    runs: int = RUNS,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> float:
    """Return the average enhancement time in seconds for one color space."""
    processor = ImageProcessor(
        clip_limit=clip_limit,
        tile_size=tile_size,
        color_space=color_space,
    )
    return time_processor(image_path, processor, runs=runs)


def run_benchmark(
    image_path: Path,
    color_spaces: Sequence[str] = SUPPORTED_COLOR_SPACES,
    runs: int = RUNS,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> list[BenchmarkResult]:
    """Run the benchmark for each requested color space."""
    return [
        BenchmarkResult(
            color_space=color_space,
            average_seconds=time_color_space(
                image_path,
                color_space,
                runs=runs,
                clip_limit=clip_limit,
                tile_size=tile_size,
            ),
        )
        for color_space in color_spaces
    ]


def _validate_bgr_array(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise ValueError(f"{name} must be a numpy array")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must be a 3-channel BGR image, got shape: {image.shape}")
    if image.size == 0:
        raise ValueError(f"{name} must not be empty")


def _validate_bgr_pair(original: np.ndarray, enhanced: np.ndarray) -> None:
    _validate_bgr_array(original, "original")
    _validate_bgr_array(enhanced, "enhanced")
    if original.shape != enhanced.shape:
        raise ValueError(
            "original and enhanced must have the same shape, "
            f"got {original.shape} and {enhanced.shape}"
        )


def _bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def _luminance_channel(lab: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(lab[:, :, 0])


def _chroma(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[:, :, 1], lab[:, :, 2])


def _gradient_magnitude(l_star: np.ndarray) -> np.ndarray:
    grad_x = cv2.Sobel(l_star, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(l_star, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(grad_x, grad_y)


def _shannon_entropy_bits(bgr: np.ndarray) -> float:
    gray = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0:  # pragma: no cover - defensive; validated images are non-empty
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(denominator, _EPSILON))


def _score_contrast(original_l: np.ndarray, enhanced_l: np.ndarray) -> tuple[float, float]:
    original_std = float(np.std(original_l))
    if original_std < _CONTRAST_SIGNAL_FLOOR:
        ratio = 1.0
    else:
        enhanced_std = float(np.std(enhanced_l))
        ratio = _safe_ratio(enhanced_std, original_std)
    points = QUALITY_COMPONENT_WEIGHTS["contrast"] * float(np.clip((ratio - 1.0) / 1.0, 0.0, 1.0))
    return points, ratio


def _score_local_detail(
    original_gradient: np.ndarray, enhanced_gradient: np.ndarray
) -> tuple[float, float]:
    original_mean = float(np.mean(original_gradient))
    if original_mean < _LOCAL_DETAIL_SIGNAL_FLOOR:
        ratio = 1.0
    else:
        enhanced_mean = float(np.mean(enhanced_gradient))
        ratio = _safe_ratio(enhanced_mean, original_mean)
    points = QUALITY_COMPONENT_WEIGHTS["local_detail"] * float(
        np.clip((ratio - 1.0) / 1.5, 0.0, 1.0)
    )
    return points, ratio


def _score_entropy(original: np.ndarray, enhanced: np.ndarray) -> tuple[float, float]:
    gain = _shannon_entropy_bits(enhanced) - _shannon_entropy_bits(original)
    points = QUALITY_COMPONENT_WEIGHTS["entropy"] * float(np.clip(gain / 1.0, 0.0, 1.0))
    return points, gain


def _score_hue(
    original_lab: np.ndarray, enhanced_lab: np.ndarray, original_chroma: np.ndarray
) -> tuple[float, float]:
    eligible = original_chroma >= 5.0
    if not np.any(eligible):
        return QUALITY_COMPONENT_WEIGHTS["hue"], 0.0
    original_hue = np.arctan2(original_lab[:, :, 2], original_lab[:, :, 1])
    enhanced_hue = np.arctan2(enhanced_lab[:, :, 2], enhanced_lab[:, :, 1])
    hue_delta = (enhanced_hue - original_hue + np.pi) % (2.0 * np.pi) - np.pi
    hue_shift = np.abs(np.degrees(hue_delta))
    mean_shift = float(np.average(hue_shift[eligible], weights=original_chroma[eligible]))
    points = QUALITY_COMPONENT_WEIGHTS["hue"] * float(np.clip(1.0 - mean_shift / 15.0, 0.0, 1.0))
    return points, mean_shift


def _score_chroma(original_chroma: np.ndarray, enhanced_chroma: np.ndarray) -> tuple[float, float]:
    drift = float(np.mean(np.abs(enhanced_chroma - original_chroma)))
    drift_fraction = drift / max(float(np.mean(original_chroma)), 20.0)
    points = QUALITY_COMPONENT_WEIGHTS["chroma"] * float(
        np.clip(1.0 - drift_fraction / 0.25, 0.0, 1.0)
    )
    return points, drift_fraction


def _score_clipping(original: np.ndarray, enhanced: np.ndarray) -> tuple[float, float]:
    """Measure the percentage of pixels with newly clipped channels."""
    original_rail = (original == 0) | (original == 255)
    enhanced_rail = (enhanced == 0) | (enhanced == 255)
    # Count a pixel when any channel becomes newly clipped, even if a
    # different channel was already clipped in the original.
    newly_clipped = np.any(enhanced_rail & ~original_rail, axis=2)
    new_clipping_percent = float(np.mean(newly_clipped) * 100.0)
    points = QUALITY_COMPONENT_WEIGHTS["clipping"] * float(
        np.clip(new_clipping_percent / 5.0, 0.0, 1.0)
    )
    return points, new_clipping_percent


def _score_oversaturation(
    original_chroma: np.ndarray, enhanced_chroma: np.ndarray
) -> tuple[float, float]:
    oversaturated = (original_chroma >= 5.0) & (enhanced_chroma > 1.3 * original_chroma)
    oversaturation_percent = float(np.mean(oversaturated) * 100.0)
    points = QUALITY_COMPONENT_WEIGHTS["oversaturation"] * float(
        np.clip(oversaturation_percent / 10.0, 0.0, 1.0)
    )
    return points, oversaturation_percent


def _score_flat_region_noise(
    original_l: np.ndarray, enhanced_l: np.ndarray, original_gradient: np.ndarray
) -> tuple[float, float]:
    original_highpass = original_l - cv2.GaussianBlur(original_l, (0, 0), sigmaX=2.0, sigmaY=2.0)
    enhanced_highpass = enhanced_l - cv2.GaussianBlur(enhanced_l, (0, 0), sigmaX=2.0, sigmaY=2.0)
    threshold = float(np.quantile(original_gradient, 0.2))
    flat_mask = original_gradient <= threshold
    if not np.any(flat_mask):  # pragma: no cover - defensive; quantile keeps 20% flat
        flat_mask = np.ones(original_gradient.shape, dtype=bool)
    noise_ratio = _safe_ratio(
        float(np.std(enhanced_highpass[flat_mask])),
        float(np.std(original_highpass[flat_mask])),
    )
    points = QUALITY_COMPONENT_WEIGHTS["flat_region_noise"] * float(
        np.clip((noise_ratio - 1.0) / 2.5, 0.0, 1.0)
    )
    return points, noise_ratio


def measure_quality(original: np.ndarray, enhanced: np.ndarray) -> QualityBreakdown:
    """Measure computational quality of an enhanced BGR image against the original."""
    _validate_bgr_pair(original, enhanced)

    original_lab = _bgr_to_lab(original)
    enhanced_lab = _bgr_to_lab(enhanced)
    original_l = _luminance_channel(original_lab)
    enhanced_l = _luminance_channel(enhanced_lab)
    original_chroma = _chroma(original_lab)
    enhanced_chroma = _chroma(enhanced_lab)
    original_gradient = _gradient_magnitude(original_l)
    enhanced_gradient = _gradient_magnitude(enhanced_l)

    contrast_points, contrast_ratio = _score_contrast(original_l, enhanced_l)
    detail_points, gradient_ratio = _score_local_detail(original_gradient, enhanced_gradient)
    entropy_points, entropy_gain = _score_entropy(original, enhanced)
    hue_points, hue_shift = _score_hue(original_lab, enhanced_lab, original_chroma)
    chroma_points, chroma_drift = _score_chroma(original_chroma, enhanced_chroma)
    clipping_points, new_clipping_pct = _score_clipping(original, enhanced)
    oversaturation_points, oversaturation_pct = _score_oversaturation(
        original_chroma, enhanced_chroma
    )
    noise_points, noise_ratio = _score_flat_region_noise(original_l, enhanced_l, original_gradient)

    components = {
        key: 0.0 if points == 0.0 else points
        for key, points in (
            ("contrast", contrast_points),
            ("local_detail", detail_points),
            ("entropy", entropy_points),
            ("hue", hue_points),
            ("chroma", chroma_points),
            ("clipping", clipping_points),
            ("oversaturation", oversaturation_points),
            ("flat_region_noise", noise_points),
        )
    }
    metrics = {
        "contrast_std_ratio": contrast_ratio,
        "local_detail_gradient_ratio": gradient_ratio,
        "entropy_gain_bits": entropy_gain,
        "hue_shift_deg": hue_shift,
        "chroma_drift_fraction": chroma_drift,
        "new_clipping_percent": new_clipping_pct,
        "oversaturation_percent": oversaturation_pct,
        "flat_noise_ratio": noise_ratio,
    }
    score = float(np.clip(sum(components.values()), 0.0, 100.0))
    return QualityBreakdown(score=score, components=components, metrics=metrics)


def _load_bgr_image(image_path: str | Path) -> np.ndarray:
    path = Path(image_path)
    # Match ImageProcessor.enhance_image: preserve source dtype and ignore EXIF
    # orientation so non-uint8 inputs are rejected instead of silently converted.
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Failed to load benchmark image: {path}")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise RuntimeError(
            "Benchmark image must be a uint8 3-channel BGR image, "
            f"got shape: {image.shape}, dtype: {image.dtype}"
        )
    return image


def score_color_spaces(
    image_path: str | Path,
    color_spaces: Sequence[str] = SUPPORTED_COLOR_SPACES,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> list[ColorSpaceQuality]:
    """Score enhanced images for each requested color space using the fixed rubric."""
    path = Path(image_path)
    original = _load_bgr_image(path)
    results: list[ColorSpaceQuality] = []
    for color_space in color_spaces:
        processor = ImageProcessor(
            clip_limit=clip_limit, tile_size=tile_size, color_space=color_space
        )
        enhanced = processor.enhance_image(path)
        if enhanced is None:
            raise RuntimeError(f"Enhancement failed for color space: {color_space}")
        breakdown = measure_quality(original, enhanced)
        results.append(
            ColorSpaceQuality(
                color_space=color_space,
                score=breakdown.score,
                components=breakdown.components,
                metrics=breakdown.metrics,
            )
        )
    return results


def format_quality_caption(
    results: Sequence[ColorSpaceQuality],
    *,
    baseline_score: float = ORIGINAL_BASELINE_SCORE,
) -> str:
    """Format a Markdown caption for the quality-score graph.

    ``baseline_score`` is the comparison threshold in the winner sentence; the
    unchanged-image score is always ``ORIGINAL_BASELINE_SCORE``.
    """
    if not results:
        raise ValueError("results must not be empty")
    ranked = sorted(results, key=lambda result: result.score, reverse=True)
    winner = ranked[0]
    pick = f"**computer's pick:** {winner.color_space} ({winner.score:.1f})."
    if len(ranked) > 1:
        runner_up = ranked[1]
        margin = winner.score - runner_up.score
        pick += (
            f" Runner-up: {runner_up.color_space} ({runner_up.score:.1f}); "
            f"margin {margin:.1f} points."
        )
        if margin <= _QUALITY_TIE_MARGIN:
            pick += " Scores within ~2 points are effectively tied."
    if winner.score > baseline_score:
        baseline_phrase = "beats"
    elif winner.score < baseline_score:
        baseline_phrase = "does not beat"
    else:
        baseline_phrase = "ties"
    rubric = (
        "**Rubric:** composite 0-100 = detail gain (contrast up to 20: L* standard-deviation "
        "ratio +1.0 reaches full points; local detail up to 20: Sobel gradient ratio +1.5; "
        "entropy up to 10: +1 bit; contrast and local-detail gains are only measured above "
        "the original signal floor of 1.0 L* std / mean Sobel gradient, below which the ratio "
        "is treated as 1.0) + color fidelity (hue up to 30: 0° shift is full, 15° or more is "
        "zero; chroma up to 20: 25% drift is zero) - artifacts (clipping up to 15: 5% or more "
        "pixels with newly clipped channels is full; oversaturation up to 5: 10% or more "
        "oversaturated pixels is full; flat-region noise up to 10: noise ratio +2.5 is full). "
        "An unchanged image "
        f"scores {ORIGINAL_BASELINE_SCORE:.1f} on the baseline (full color fidelity, zero "
        "detail gain and penalties)."
    )
    caveat = (
        "This is a relative computational proxy, not absolute aesthetic truth. Raw contrast "
        "and local detail can reward noise, which the flat-region noise penalty offsets."
    )
    return "\n\n".join(
        [
            pick,
            f"The winner {baseline_phrase} the Original baseline of {baseline_score:.1f}.",
            rubric,
            caveat,
        ]
    )


def collect_environment() -> list[tuple[str, str]]:
    """Collect environment details relevant to benchmark results."""
    return [
        ("Platform", platform.platform()),
        ("Machine", platform.machine()),
        ("Python", sys.version.split()[0]),
        ("OpenCV", cv2.__version__),
        ("NumPy", np.__version__),
    ]


def format_report(
    results: Sequence[BenchmarkResult],
    *,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
    runs: int = RUNS,
    environment: Sequence[tuple[str, str]] | None = None,
    source_label: str = "Synthetic",
) -> str:
    """Format benchmark results and environment details as Markdown."""
    if environment is None:
        environment = collect_environment()

    lines = [
        "## Benchmark",
        "",
        f"{source_label} {width}x{height} BGR image, {runs} timed runs per color space",
        "(after one warm-up run).",
        "",
        "| Color space | Average time (ms) |",
        "| ----------- | ----------------- |",
    ]
    lines.extend(
        f"| {result.color_space} | {result.average_seconds * 1000:.1f} |" for result in results
    )
    lines.extend(["", "Environment:"])
    lines.extend(f"- {label}: `{value}`" for label, value in environment)
    return "\n".join(lines)


def print_environment() -> None:
    """Print environment details as Markdown list items."""
    for label, value in collect_environment():
        print(f"- {label}: `{value}`")


def main() -> int:
    """Run the benchmark on the bundled sample photo and print a Markdown report."""
    image = _load_bgr_image(BUNDLED_IMAGE_PATH)
    results = run_benchmark(BUNDLED_IMAGE_PATH)
    print(
        format_report(
            results,
            width=image.shape[1],
            height=image.shape[0],
            environment=collect_environment(),
            source_label="Bundled",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
