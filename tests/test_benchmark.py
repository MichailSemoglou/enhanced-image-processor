"""Tests for the benchmark helper module."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import struct
import sys
import warnings
from datetime import datetime
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest

from image_processor import SUPPORTED_COLOR_SPACES, ImageProcessor

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
BENCHMARK_NOTEBOOK_PATH = BENCHMARK_PATH.with_name("benchmark.ipynb")


def load_benchmark_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_under_test", BENCHMARK_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark = load_benchmark_module()


def write_small_image(tmp_path: Path) -> Path:
    image = benchmark.make_synthetic_image(width=96, height=64)
    return benchmark.write_benchmark_image(image, tmp_path / "small.png")


def test_make_synthetic_image_custom_dimensions_are_deterministic() -> None:
    first = benchmark.make_synthetic_image(width=32, height=16)
    second = benchmark.make_synthetic_image(width=32, height=16)

    assert first.shape == (16, 32, 3)
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_bundled_image_is_sample_photo_with_attribution_metadata() -> None:
    assert benchmark.BUNDLED_IMAGE_PATH == BENCHMARK_PATH.parent / "sample.jpg"
    assert benchmark.BUNDLED_IMAGE_PATH.is_file()

    image = cv2.imread(str(benchmark.BUNDLED_IMAGE_PATH))
    assert image is not None
    assert image.shape == (1280, 1920, 3)
    assert image.dtype == np.uint8

    raw = benchmark.BUNDLED_IMAGE_PATH.read_bytes()
    assert b"Michail Semoglou" in raw
    assert b"CC BY 4.0" in raw
    assert b"MPF\x00" not in raw
    assert b"ns.adobe.com/xap" not in raw


def test_format_report_matches_expected_layout() -> None:
    results = [
        benchmark.BenchmarkResult(color_space="LAB", average_seconds=0.0301),
        benchmark.BenchmarkResult(color_space="HSV", average_seconds=0.0290),
    ]
    environment = [
        ("Platform", "macOS-26.4.1-arm64-arm-64bit-Mach-O"),
        ("Machine", "arm64"),
        ("Python", "3.13.7"),
        ("OpenCV", "4.14.0"),
        ("NumPy", "2.2.6"),
    ]
    expected = "\n".join(
        [
            "## Benchmark",
            "",
            "Synthetic 1920x1080 BGR image, 3 timed runs per color space",
            "(after one warm-up run).",
            "",
            "| Color space | Average time (ms) |",
            "| ----------- | ----------------- |",
            "| LAB | 30.1 |",
            "| HSV | 29.0 |",
            "",
            "Environment:",
            "- Platform: `macOS-26.4.1-arm64-arm-64bit-Mach-O`",
            "- Machine: `arm64`",
            "- Python: `3.13.7`",
            "- OpenCV: `4.14.0`",
            "- NumPy: `2.2.6`",
        ]
    )

    assert benchmark.format_report(results, environment=environment) == expected


def test_format_report_custom_source_label_and_dimensions() -> None:
    results = [benchmark.BenchmarkResult(color_space="LUV", average_seconds=0.05)]
    environment = [
        ("Platform", "Linux"),
        ("Machine", "x86_64"),
    ]
    expected = "\n".join(
        [
            "## Benchmark",
            "",
            "Local 640x480 BGR image, 2 timed runs per color space",
            "(after one warm-up run).",
            "",
            "| Color space | Average time (ms) |",
            "| ----------- | ----------------- |",
            "| LUV | 50.0 |",
            "",
            "Environment:",
            "- Platform: `Linux`",
            "- Machine: `x86_64`",
        ]
    )

    report = benchmark.format_report(
        results,
        width=640,
        height=480,
        runs=2,
        environment=environment,
        source_label="Local",
    )

    assert report == expected


def test_collect_environment_labels_in_order_with_values() -> None:
    environment = benchmark.collect_environment()

    assert [label for label, _ in environment] == [
        "Platform",
        "Machine",
        "Python",
        "OpenCV",
        "NumPy",
    ]
    assert all(value.strip() for _, value in environment)


def test_run_benchmark_returns_results_in_color_space_order(tmp_path: Path) -> None:
    image_path = write_small_image(tmp_path)

    results = benchmark.run_benchmark(image_path, runs=1)

    assert [result.color_space for result in results] == list(SUPPORTED_COLOR_SPACES)
    assert all(result.average_seconds > 0 for result in results)


def test_time_color_space_accepts_custom_parameters(tmp_path: Path) -> None:
    image_path = write_small_image(tmp_path)

    seconds = benchmark.time_color_space(
        image_path,
        "LAB",
        runs=1,
        clip_limit=1.5,
        tile_size=4,
    )

    assert seconds > 0


def test_time_color_space_rejects_invalid_parameters(tmp_path: Path) -> None:
    image_path = write_small_image(tmp_path)

    with pytest.raises(ValueError):
        benchmark.time_color_space(image_path, "LAB", runs=1, clip_limit=0)
    with pytest.raises(ValueError):
        benchmark.time_color_space(image_path, "LAB", runs=1, tile_size=1)


@pytest.mark.parametrize("runs", [0, -1])
def test_time_processor_rejects_runs_below_one_before_processing(tmp_path: Path, runs: int) -> None:
    processor = ImageProcessor(color_space="LAB")

    with pytest.raises(ValueError, match="runs must be at least 1"):
        benchmark.time_processor(tmp_path / "missing.png", processor, runs=runs)


@pytest.mark.parametrize("runs", [0, -1])
def test_time_color_space_rejects_runs_below_one(tmp_path: Path, runs: int) -> None:
    image_path = write_small_image(tmp_path)

    with pytest.raises(ValueError, match="runs must be at least 1"):
        benchmark.time_color_space(image_path, "LAB", runs=runs)


@pytest.mark.parametrize("runs", [0, -1])
def test_run_benchmark_rejects_runs_below_one(tmp_path: Path, runs: int) -> None:
    image_path = write_small_image(tmp_path)

    with pytest.raises(ValueError, match="runs must be at least 1"):
        benchmark.run_benchmark(image_path, color_spaces=["LAB"], runs=runs)


def test_time_processor_raises_when_warmup_fails(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    processor = ImageProcessor(color_space="LAB")

    with pytest.raises(RuntimeError, match="Warm-up enhancement failed for color space: LAB"):
        benchmark.time_processor(corrupt, processor, runs=1)


def test_time_processor_raises_when_timed_run_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = write_small_image(tmp_path)
    processor = ImageProcessor(color_space="HSV")
    real_enhance = processor.enhance_image
    calls = {"count": 0}

    def flaky_enhance(_self: ImageProcessor, path: Path) -> np.ndarray | None:
        calls["count"] += 1
        if calls["count"] == 1:
            return real_enhance(path)
        return None

    monkeypatch.setattr(ImageProcessor, "enhance_image", flaky_enhance)

    with pytest.raises(RuntimeError, match="Enhancement failed for color space: HSV"):
        benchmark.time_processor(image_path, processor, runs=1)


def test_write_benchmark_image_writes_file(tmp_path: Path) -> None:
    image = benchmark.make_synthetic_image(width=16, height=8)
    destination = tmp_path / "nested" / "image.png"

    written = benchmark.write_benchmark_image(image, destination)

    assert written == destination
    assert destination.is_file()
    loaded = cv2.imread(str(destination), cv2.IMREAD_UNCHANGED)
    assert loaded is not None
    assert np.array_equal(loaded, image)


def test_write_benchmark_image_raises_for_unsupported_extension(tmp_path: Path) -> None:
    image = benchmark.make_synthetic_image(width=16, height=8)

    with pytest.raises(RuntimeError, match="Failed to write benchmark image"):
        benchmark.write_benchmark_image(image, tmp_path / "image.unsupported")


def test_write_benchmark_image_raises_when_imwrite_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = benchmark.make_synthetic_image(width=16, height=8)
    monkeypatch.setattr(benchmark.cv2, "imwrite", lambda *_args, **_kwargs: False)

    with pytest.raises(RuntimeError, match="Failed to write benchmark image"):
        benchmark.write_benchmark_image(image, tmp_path / "image.png")


def test_write_benchmark_image_wraps_parent_directory_creation_errors(tmp_path: Path) -> None:
    image = benchmark.make_synthetic_image(width=16, height=8)
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Failed to write benchmark image") as exc_info:
        benchmark.write_benchmark_image(image, blocker / "image.png")

    assert isinstance(exc_info.value.__cause__, OSError)


def make_textured_color_image(width: int = 96, height: int = 64) -> np.ndarray:
    rng = np.random.default_rng(123)
    gradient = np.linspace(70.0, 170.0, width, dtype=np.float32)[None, :, None]
    offsets = np.array([10.0, -10.0, 20.0], dtype=np.float32)[None, None, :]
    noise = rng.normal(0.0, 6.0, size=(height, width, 3)).astype(np.float32)
    values = np.clip(gradient + offsets + noise, 20.0, 235.0)
    return values.astype(np.uint8)


def rotate_lab_hue(image: np.ndarray, degrees: float) -> np.ndarray:
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    angle = np.deg2rad(degrees)
    a_channel = lab[:, :, 1].copy()
    b_channel = lab[:, :, 2].copy()
    lab[:, :, 1] = a_channel * np.cos(angle) - b_channel * np.sin(angle)
    lab[:, :, 2] = a_channel * np.sin(angle) + b_channel * np.cos(angle)
    rotated = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.clip(np.rint(rotated * 255.0), 0.0, 255.0).astype(np.uint8)


def test_measure_quality_identity_neutral_scores_baseline() -> None:
    neutral = np.full((64, 96, 3), 128, dtype=np.uint8)

    breakdown = benchmark.measure_quality(neutral, neutral)

    assert breakdown.score == pytest.approx(benchmark.ORIGINAL_BASELINE_SCORE)
    assert breakdown.score == pytest.approx(50.0)
    assert breakdown.components["contrast"] == 0.0
    assert breakdown.components["local_detail"] == 0.0
    assert breakdown.components["entropy"] == 0.0
    assert breakdown.components["hue"] == 30.0
    assert breakdown.components["chroma"] == 20.0
    for penalty in benchmark.QUALITY_PENALTY_COMPONENTS:
        assert breakdown.components[penalty] == 0.0
    assert list(breakdown.components) == list(benchmark.QUALITY_COMPONENT_ORDER)
    assert math.isfinite(breakdown.score)
    assert all(math.isfinite(value) for value in breakdown.components.values())
    assert all(math.isfinite(value) for value in breakdown.metrics.values())


def test_measure_quality_hue_rotation_lowers_hue_points() -> None:
    original = np.full((64, 96, 3), (100, 120, 180), dtype=np.uint8)
    rotated = rotate_lab_hue(original, 30.0)

    breakdown = benchmark.measure_quality(original, rotated)

    assert breakdown.metrics["hue_shift_deg"] == pytest.approx(30.0, abs=2.0)
    assert breakdown.components["hue"] < 1.0
    assert breakdown.components["hue"] < 30.0
    assert breakdown.components["chroma"] > 15.0
    assert math.isfinite(breakdown.score)


def test_measure_quality_brightness_only_keeps_color_fidelity_high() -> None:
    original = make_textured_color_image()
    brightened = np.clip(original.astype(np.int16) + 20, 0, 255).astype(np.uint8)

    identity = benchmark.measure_quality(original, original)
    brightness = benchmark.measure_quality(original, brightened)

    assert identity.components["hue"] == 30.0
    assert identity.components["chroma"] == 20.0
    assert brightness.components["hue"] > 25.0
    assert brightness.components["chroma"] > 15.0
    assert brightness.components["hue"] + brightness.components["chroma"] > 45.0
    assert math.isfinite(brightness.score)


def test_measure_quality_color_cast_on_neutral_gray_scores_below_baseline() -> None:
    neutral = np.full((64, 96, 3), 128, dtype=np.uint8)
    cast = neutral.copy()
    cast[:, :, 0] = 110
    cast[:, :, 1] = 150

    breakdown = benchmark.measure_quality(neutral, cast)

    assert breakdown.metrics["chroma_drift_fraction"] > 0.25
    assert breakdown.components["chroma"] < 10.0
    assert breakdown.score < benchmark.ORIGINAL_BASELINE_SCORE


def test_measure_quality_clipping_penalty_saturates_at_five_percent() -> None:
    original = np.full((100, 100, 3), 128, dtype=np.uint8)
    clipped = original.copy()
    clipped[:25, :20, :] = 255

    breakdown = benchmark.measure_quality(original, clipped)

    assert breakdown.metrics["new_clipping_percent"] == pytest.approx(5.0)
    assert breakdown.components["clipping"] == pytest.approx(-15.0)
    assert math.isfinite(breakdown.score)


def test_measure_quality_identity_with_pre_existing_clipping_scores_baseline() -> None:
    original = np.zeros((100, 100, 3), dtype=np.uint8)
    original[:, 50:, :] = 255
    enhanced = original.copy()

    breakdown = benchmark.measure_quality(original, enhanced)

    assert breakdown.metrics["new_clipping_percent"] == 0.0
    assert breakdown.components["clipping"] == 0.0
    assert breakdown.score == pytest.approx(benchmark.ORIGINAL_BASELINE_SCORE)


def test_measure_quality_clipping_detects_new_channel_clip_when_other_channel_preclipped() -> None:
    original = np.full((10, 10, 3), 128, dtype=np.uint8)
    enhanced = original.copy()
    original[0, 0] = (0, 128, 128)
    enhanced[0, 0] = (255, 0, 128)

    breakdown = benchmark.measure_quality(original, enhanced)

    assert breakdown.metrics["new_clipping_percent"] == pytest.approx(1.0)
    assert breakdown.components["clipping"] == pytest.approx(-3.0)


def test_measure_quality_flat_and_constant_inputs_are_finite_without_warnings() -> None:
    images = [
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.full((32, 32, 3), 255, dtype=np.uint8),
        np.full((32, 32, 3), 42, dtype=np.uint8),
        np.full((32, 32, 3), (10, 40, 90), dtype=np.uint8),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            for image in images:
                breakdown = benchmark.measure_quality(image, image)
                assert math.isfinite(breakdown.score)
                assert 0.0 <= breakdown.score <= 100.0
                assert all(math.isfinite(value) for value in breakdown.components.values())
                assert all(math.isfinite(value) for value in breakdown.metrics.values())


def test_measure_quality_near_flat_original_does_not_inflate_ratios() -> None:
    original = np.full((64, 96, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 0.5, size=original.shape)
    cast = np.array([3.0, -2.0, 2.0], dtype=np.float64)[None, None, :]
    enhanced = np.clip(np.rint(original.astype(np.float64) + noise + cast), 0, 255).astype(np.uint8)

    breakdown = benchmark.measure_quality(original, enhanced)

    assert breakdown.metrics["contrast_std_ratio"] == 1.0
    assert breakdown.metrics["local_detail_gradient_ratio"] == 1.0
    assert breakdown.components["contrast"] == 0.0
    assert breakdown.components["local_detail"] == 0.0
    assert breakdown.score < 80.0


def make_low_contrast_block_image(amplitude: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    pattern = rng.integers(-amplitude, amplitude + 1, size=(16, 24, 3))
    blocks = np.repeat(np.repeat(pattern, 4, axis=0), 4, axis=1)
    return np.clip(blocks + 128, 0, 255).astype(np.uint8)


def test_measure_quality_low_contrast_fixture_above_floor_is_measured() -> None:
    original = make_low_contrast_block_image(6)
    enhanced = make_low_contrast_block_image(10)

    breakdown = benchmark.measure_quality(original, enhanced)

    assert breakdown.metrics["contrast_std_ratio"] > 1.0
    assert breakdown.metrics["local_detail_gradient_ratio"] > 1.0
    assert breakdown.components["contrast"] > 0.0
    assert breakdown.components["local_detail"] > 0.0


def test_score_color_spaces_returns_ordered_finite_results(tmp_path: Path) -> None:
    image_path = write_small_image(tmp_path)

    results = benchmark.score_color_spaces(image_path)

    assert [result.color_space for result in results] == list(SUPPORTED_COLOR_SPACES)
    assert all(isinstance(result, benchmark.ColorSpaceQuality) for result in results)
    for result in results:
        assert list(result.components) == list(benchmark.QUALITY_COMPONENT_ORDER)
        assert math.isfinite(result.score)
        assert 0.0 <= result.score <= 100.0
        assert result.score == pytest.approx(
            float(np.clip(sum(result.components.values()), 0.0, 100.0))
        )
        assert all(math.isfinite(value) for value in result.metrics.values())
    winner = max(results, key=lambda result: result.score)
    scores = {result.color_space: result.score for result in results}
    assert winner.color_space == "LAB"
    assert winner.score > benchmark.ORIGINAL_BASELINE_SCORE
    assert (
        scores["LAB"]
        > scores["YCrCb"]
        > scores["LUV"]
        > scores["YUV"]
        > scores["HSV"]
        > scores["HLS"]
        > scores["XYZ"]
    )


def test_score_color_spaces_raises_runtime_error_on_load_or_enhancement_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="Failed to load benchmark image"):
        benchmark.score_color_spaces(tmp_path / "missing.png")

    image_path = write_small_image(tmp_path)
    monkeypatch.setattr(benchmark.ImageProcessor, "enhance_image", lambda self, path: None)
    with pytest.raises(RuntimeError, match="Enhancement failed for color space: LAB"):
        benchmark.score_color_spaces(image_path, color_spaces=["LAB"])


def test_format_quality_caption_reports_pick_tie_baseline_and_caveat() -> None:
    results = [
        benchmark.ColorSpaceQuality("HSV", 59.0, {}, {}),
        benchmark.ColorSpaceQuality("LAB", 60.0, {}, {}),
        benchmark.ColorSpaceQuality("YUV", 40.0, {}, {}),
    ]

    caption = benchmark.format_quality_caption(results)

    assert "computer's pick:" in caption
    assert "LAB (60.0)" in caption
    assert "Runner-up: HSV (59.0); margin 1.0 points." in caption
    assert "effectively tied" in caption
    assert "beats the Original baseline of 50.0" in caption
    assert "An unchanged image scores 50.0 on the baseline" in caption
    assert "pixels with newly clipped channels" in caption
    assert "original signal floor" in caption
    assert "relative computational proxy" in caption
    assert "noise penalty offsets" in caption


def load_benchmark_notebook() -> dict:
    return json.loads(BENCHMARK_NOTEBOOK_PATH.read_text(encoding="utf-8"))


def notebook_code_sources() -> dict[str, str]:
    return {
        cell["id"]: "".join(cell["source"])
        for cell in load_benchmark_notebook()["cells"]
        if cell["cell_type"] == "code"
    }


def notebook_assigned_literals(source: str) -> dict[str, object]:
    values: dict[str, object] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(value)
                except ValueError:
                    continue
    return values


def image_source_modes(source: str) -> set[str]:
    modes: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "IMAGE_SOURCE"
        ):
            for comparator in node.comparators:
                if isinstance(comparator, ast.Constant) and isinstance(comparator.value, str):
                    modes.add(comparator.value)
    return modes


def test_benchmark_notebook_has_expected_cell_structure() -> None:
    notebook = load_benchmark_notebook()
    cells = notebook["cells"]
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]

    assert len(cells) == 9
    assert [cell["id"] for cell in cells] == [
        "intro",
        "bootstrap",
        "config",
        "load-image",
        "timing",
        "bar-chart",
        "previews",
        "quality-score",
        "parameter-sweep",
    ]
    assert [cell["cell_type"] for cell in cells] == ["markdown"] + ["code"] * 8
    assert all(cell["execution_count"] is None for cell in code_cells)
    assert all(cell["outputs"] == [] for cell in code_cells)
    for cell_id, source in notebook_code_sources().items():
        ast.parse(source, filename=f"{cell_id}.py")


def test_benchmark_notebook_bootstrap_configures_repository_import_paths() -> None:
    bootstrap = notebook_code_sources()["bootstrap"]

    assert "import sys" in bootstrap
    assert "from pathlib import Path" in bootstrap
    assert "pyproject.toml" in bootstrap
    assert "Path.cwd()" in bootstrap
    assert "sys.path.append" in bootstrap
    assert 'repo_root / "benchmarks"' in bootstrap


def test_benchmark_notebook_supports_bundled_local_and_synthetic_image_sources() -> None:
    sources = notebook_code_sources()
    config_values = notebook_assigned_literals(sources["config"])
    load_source = sources["load-image"]

    assert config_values["IMAGE_SOURCE"] == "bundled"
    assert config_values["LOCAL_IMAGE_PATH"] is None
    assert isinstance(config_values["RUNS"], int) and config_values["RUNS"] >= 1
    assert isinstance(config_values["SWEEP_RUNS"], int) and config_values["SWEEP_RUNS"] >= 1
    assert image_source_modes(load_source) == {"bundled", "local", "synthetic"}
    assert "def prepare_synthetic_image(" in load_source
    assert "benchmark.BUNDLED_IMAGE_PATH" in load_source
    assert "benchmark.make_synthetic_image(" in load_source
    assert "benchmark.write_benchmark_image(" in load_source
    assert "benchmark._load_bgr_image(" in load_source


def test_benchmark_notebook_cells_reference_expected_benchmark_apis() -> None:
    sources = notebook_code_sources()
    expected_references = {
        "timing": (
            "benchmark.run_benchmark(",
            "benchmark.format_report(",
            "benchmark.collect_environment()",
        ),
        "bar-chart": ("SUPPORTED_COLOR_SPACES",),
        "previews": ("SUPPORTED_COLOR_SPACES", "ImageProcessor(", ".enhance_image("),
        "quality-score": (
            "benchmark.score_color_spaces(",
            "benchmark.format_quality_caption(",
            "benchmark.QUALITY_COMPONENTS",
            "benchmark.ORIGINAL_BASELINE_SCORE",
            "def relative_luminance(",
        ),
        "parameter-sweep": ("benchmark.time_color_space(", "clip_limit", "tile_size"),
    }

    for cell_id, expected_tokens in expected_references.items():
        source = sources[cell_id]
        for token in expected_tokens:
            assert token in source, f"{cell_id} cell should reference {token!r}"


def test_benchmark_notebook_has_no_network_or_coco_download_path() -> None:
    notebook_text = BENCHMARK_NOTEBOOK_PATH.read_text(encoding="utf-8").lower()
    assert "coco" not in notebook_text

    code_source = "\n".join(notebook_code_sources().values()).lower()
    for forbidden in (
        "urllib",
        "requests",
        "urlopen",
        "urlretrieve",
        "http://",
        "https://",
        "download",
        "wget",
        "curl",
    ):
        assert forbidden not in code_source


def test_benchmark_notebook_code_cell_execution_metadata_is_chronological() -> None:
    notebook = load_benchmark_notebook()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells

    previous_idle: datetime | None = None
    for cell in code_cells:
        execution = cell["metadata"]["execution"]
        timestamps = {
            key: datetime.fromisoformat(execution[key].replace("Z", "+00:00"))
            for key in (
                "iopub.status.busy",
                "iopub.execute_input",
                "shell.execute_reply",
                "iopub.status.idle",
            )
        }
        assert timestamps["iopub.status.busy"] <= timestamps["iopub.execute_input"]
        assert timestamps["iopub.execute_input"] <= timestamps["shell.execute_reply"]
        assert timestamps["shell.execute_reply"] <= timestamps["iopub.status.idle"]
        if previous_idle is not None:
            assert previous_idle <= timestamps["iopub.execute_input"]
        previous_idle = timestamps["iopub.status.idle"]


@pytest.mark.parametrize(
    ("image", "message"),
    [
        pytest.param([[1, 2, 3]], "must be a numpy array", id="non-ndarray"),
        pytest.param(
            np.zeros((4, 4, 3), dtype=np.float32), "must have dtype uint8", id="wrong-dtype"
        ),
        pytest.param(np.zeros((4, 4), dtype=np.uint8), "must be a 3-channel", id="2d"),
        pytest.param(np.zeros((4, 4, 4), dtype=np.uint8), "must be a 3-channel", id="4-channel"),
        pytest.param(np.zeros((0, 0, 3), dtype=np.uint8), "must not be empty", id="empty"),
    ],
)
def test_validate_bgr_array_rejects_invalid_inputs(image, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        benchmark._validate_bgr_array(image, "original")


def test_measure_quality_rejects_mismatched_shapes() -> None:
    original = np.zeros((8, 8, 3), dtype=np.uint8)
    enhanced = np.zeros((8, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="original and enhanced must have the same shape"):
        benchmark.measure_quality(original, enhanced)


@pytest.mark.parametrize(
    "image",
    [
        pytest.param(np.zeros((8, 8), dtype=np.uint8), id="2d"),
        pytest.param(np.zeros((8, 8, 4), dtype=np.uint8), id="4-channel"),
        pytest.param(np.zeros((8, 8, 3), dtype=np.float32), id="float32"),
    ],
)
def test_load_bgr_image_rejects_invalid_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image: np.ndarray
) -> None:
    monkeypatch.setattr(benchmark.cv2, "imread", lambda *_args, **_kwargs: image)

    with pytest.raises(RuntimeError, match="Benchmark image must be a uint8 3-channel BGR image"):
        benchmark._load_bgr_image(tmp_path / "image.png")


def write_exif_orientation_jpeg(path: Path, image: np.ndarray, orientation: int) -> Path:
    """Write a JPEG and inject an EXIF orientation tag into its APP1 segment."""
    assert cv2.imwrite(str(path), image), f"could not write test JPEG to {path}"
    tiff = (
        b"II*\x00"
        + struct.pack("<I", 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHI", 0x0112, 3, 1)
        + struct.pack("<HH", orientation, 0)
        + struct.pack("<I", 0)
    )
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    raw = path.read_bytes()
    path.write_bytes(raw[:2] + app1 + raw[2:])
    return path


def test_load_bgr_image_rejects_real_16_bit_png(tmp_path: Path) -> None:
    image = np.full((8, 8, 3), 10000, dtype=np.uint16)
    image[:, :4] = 20000
    path = tmp_path / "16bit.png"
    assert cv2.imwrite(str(path), image)

    with pytest.raises(RuntimeError, match="Benchmark image must be a uint8 3-channel BGR image"):
        benchmark._load_bgr_image(path)


def test_load_bgr_image_handles_exif_oriented_jpeg(tmp_path: Path) -> None:
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    image[:, :48] = (10, 20, 30)
    image[:, 48:] = (200, 180, 160)
    path = write_exif_orientation_jpeg(tmp_path / "oriented.jpg", image, orientation=6)

    assert cv2.imread(str(path)).shape == (96, 64, 3)
    assert benchmark._load_bgr_image(path).shape == (64, 96, 3)

    results = benchmark.score_color_spaces(path)
    assert [result.color_space for result in results] == list(SUPPORTED_COLOR_SPACES)
    assert all(math.isfinite(result.score) for result in results)


def test_format_quality_caption_rejects_empty_results() -> None:
    with pytest.raises(ValueError, match="results must not be empty"):
        benchmark.format_quality_caption([])


def test_format_quality_caption_single_result_has_no_runner_up() -> None:
    results = [benchmark.ColorSpaceQuality("LAB", 65.0, {}, {})]

    caption = benchmark.format_quality_caption(results)

    assert "**computer's pick:** LAB (65.0)." in caption
    assert "Runner-up" not in caption
    assert "effectively tied" not in caption


def test_format_quality_caption_large_margin_is_not_effectively_tied() -> None:
    results = [
        benchmark.ColorSpaceQuality("LAB", 70.0, {}, {}),
        benchmark.ColorSpaceQuality("HSV", 60.0, {}, {}),
    ]

    caption = benchmark.format_quality_caption(results)

    assert "Runner-up: HSV (60.0); margin 10.0 points." in caption
    assert "effectively tied" not in caption


@pytest.mark.parametrize(
    ("score", "expected_phrase"),
    [
        pytest.param(40.0, "does not beat the Original baseline of 50.0", id="below-baseline"),
        pytest.param(50.0, "ties the Original baseline of 50.0", id="ties-baseline"),
    ],
)
def test_format_quality_caption_baseline_comparisons(score: float, expected_phrase: str) -> None:
    results = [benchmark.ColorSpaceQuality("LAB", score, {}, {})]

    caption = benchmark.format_quality_caption(results)

    assert f"The winner {expected_phrase}." in caption


def test_format_quality_caption_interpolates_custom_baseline_score() -> None:
    results = [benchmark.ColorSpaceQuality("LAB", 70.0, {}, {})]

    caption = benchmark.format_quality_caption(results, baseline_score=65.0)

    assert "The winner beats the Original baseline of 65.0." in caption
    assert "An unchanged image scores 50.0 on the baseline" in caption
    assert "An unchanged image scores 65.0" not in caption


def test_format_report_collects_environment_by_default() -> None:
    results = [benchmark.BenchmarkResult(color_space="LAB", average_seconds=0.02)]

    report = benchmark.format_report(results)

    assert "Environment:" in report
    assert "- Platform: `" in report
    assert "- Python: `" in report


def test_print_environment_prints_all_labels(capsys) -> None:
    benchmark.print_environment()

    output = capsys.readouterr().out
    for label in ("Platform", "Machine", "Python", "OpenCV", "NumPy"):
        assert f"- {label}: `" in output


def test_benchmark_main_prints_report_with_stubbed_benchmark(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    seen_paths: list[Path] = []

    def fake_run_benchmark(image_path: Path) -> list:
        seen_paths.append(image_path)
        assert image_path.is_file()
        return [benchmark.BenchmarkResult(color_space="LAB", average_seconds=0.02)]

    monkeypatch.setattr(benchmark, "run_benchmark", fake_run_benchmark)

    exit_code = benchmark.main()

    assert exit_code == 0
    assert seen_paths == [benchmark.BUNDLED_IMAGE_PATH]
    output = capsys.readouterr().out
    assert "## Benchmark" in output
    assert "Bundled 1920x1280 BGR image, 3 timed runs per color space" in output
    assert "| LAB | 20.0 |" in output
    assert "Environment:" in output
