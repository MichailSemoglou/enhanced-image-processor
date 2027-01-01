"""Tests for the image_processor command-line interface."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import image_processor
from image_processor import ImageProcessor, main

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBPROCESS_TIMEOUT_SECONDS = 30


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    repo_root = str(REPO_ROOT)
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        env["PYTHONPATH"] = os.pathsep.join((repo_root, existing_pythonpath))
    else:
        env["PYTHONPATH"] = repo_root
    return subprocess.run(
        [sys.executable, "-m", "image_processor", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
        cwd=REPO_ROOT,
        env=env,
    )


def test_main_single_file_success(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    output_path = tmp_path / "out" / "enhanced.png"
    assert main([str(input_path), str(output_path)]) == 0
    assert output_path.is_file()


def test_main_single_file_with_options(tmp_path, write_image, bgr_image, monkeypatch) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    output_path = tmp_path / "enhanced_hsv.png"

    real_processor_cls = ImageProcessor
    created_processors: list[ImageProcessor] = []

    def recording_processor(*args: Any, **kwargs: Any) -> ImageProcessor:
        processor = real_processor_cls(*args, **kwargs)
        created_processors.append(processor)
        return processor

    monkeypatch.setattr(image_processor, "ImageProcessor", recording_processor)

    exit_code = main(
        [
            str(input_path),
            str(output_path),
            "--clip-limit",
            "1.5",
            "--tile-size",
            "16",
            "--color-space",
            "HSV",
            "--auto",
            "--no-normalize",
            "--max-file-mb",
            "300",
            "--max-megapixels",
            "200",
        ]
    )

    assert exit_code == 0
    assert output_path.is_file()
    assert len(created_processors) == 1
    processor = created_processors[0]
    assert processor.clip_limit == 1.5
    assert processor.tile_size == 16
    assert processor.color_space == "HSV"
    assert processor.normalize_output is False
    assert processor.auto_optimize is True
    assert processor.max_file_size == 300 * 1024 * 1024
    assert processor.max_pixels == 200_000_000

    expected_processor = real_processor_cls(
        clip_limit=1.5,
        tile_size=16,
        color_space="HSV",
        normalize_output=False,
        auto_optimize=True,
    )
    expected = expected_processor.enhance_image(input_path)
    assert expected is not None
    written = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert written is not None
    assert np.array_equal(written, expected)

    default_output = real_processor_cls().enhance_image(input_path)
    assert default_output is not None
    assert not np.array_equal(written, default_output)


def test_main_missing_input_returns_error(tmp_path, capsys) -> None:
    exit_code = main([str(tmp_path / "missing.png"), str(tmp_path / "out.png")])
    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err


def test_main_unsupported_input_format_returns_error(tmp_path, capsys) -> None:
    input_path = tmp_path / "notes.txt"
    input_path.write_text("not an image", encoding="utf-8")
    exit_code = main([str(input_path), str(tmp_path / "out.png")])
    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err


def test_main_corrupt_image_returns_error(tmp_path, capsys) -> None:
    input_path = tmp_path / "corrupt.png"
    input_path.write_bytes(b"not an image")
    exit_code = main([str(input_path), str(tmp_path / "out.png")])
    assert exit_code == 1
    assert "failed to process image" in capsys.readouterr().err.lower()


def test_main_save_failure_returns_error(tmp_path, write_image, bgr_image, capsys) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    output_path = tmp_path / "out.xyz"
    exit_code = main([str(input_path), str(output_path)])
    assert exit_code == 1
    assert "failed to save image" in capsys.readouterr().err.lower()


def test_main_rejects_file_above_max_file_size(tmp_path, capsys) -> None:
    input_path = tmp_path / "large.png"
    input_path.write_bytes(b"\0" * (1024 * 1024 + 1))
    exit_code = main([str(input_path), str(tmp_path / "out.png"), "--max-file-mb", "1"])
    assert exit_code == 1
    assert "failed to process image" in capsys.readouterr().err.lower()


def test_main_rejects_image_above_max_pixels(tmp_path, write_image, capsys) -> None:
    image = np.zeros((1024, 1024, 3), dtype=np.uint8)
    input_path = write_image(tmp_path / "large.png", image)
    output_path = tmp_path / "out.png"
    exit_code = main([str(input_path), str(output_path), "--max-megapixels", "1"])
    assert exit_code == 1
    assert "failed to process image" in capsys.readouterr().err.lower()
    assert not output_path.exists()


@pytest.mark.parametrize(
    "option",
    [
        ("--clip-limit", "0"),
        ("--clip-limit", "-1.5"),
        ("--clip-limit", "abc"),
        ("--clip-limit", "inf"),
        ("--clip-limit", "-inf"),
        ("--clip-limit", "nan"),
        ("--tile-size", "1"),
        ("--tile-size", "0"),
        ("--tile-size", "abc"),
        ("--max-file-mb", "0"),
        ("--max-file-mb", "abc"),
        ("--max-megapixels", "0"),
        ("--max-megapixels", "abc"),
    ],
)
def test_main_invalid_enhancement_parameters_exit_with_code_2(
    tmp_path, write_image, bgr_image, option
) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    with pytest.raises(SystemExit) as excinfo:
        main([str(input_path), str(tmp_path / "out.png"), *option])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_positive_float_rejects_non_finite_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="must be a positive number"):
        image_processor._positive_float(value)


def test_main_batch_directory_success(tmp_path, write_image, bgr_image, grayscale_image) -> None:
    input_dir = tmp_path / "in"
    write_image(input_dir / "one.png", bgr_image)
    write_image(input_dir / "two.png", grayscale_image)
    output_dir = tmp_path / "out"

    exit_code = main([str(input_dir), str(output_dir), "--workers", "2", "--no-progress"])
    assert exit_code == 0
    assert (output_dir / "enhanced_one.png").is_file()
    assert (output_dir / "enhanced_two.png").is_file()


def test_main_batch_empty_directory_returns_error(tmp_path, capsys) -> None:
    input_dir = tmp_path / "empty"
    input_dir.mkdir()
    exit_code = main([str(input_dir), str(tmp_path / "out"), "--no-progress"])
    assert exit_code == 1
    assert "no supported image files" in capsys.readouterr().err.lower()


def test_main_batch_with_failed_image_returns_error(tmp_path, capsys) -> None:
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    (input_dir / "corrupt.png").write_bytes(b"not an image")
    exit_code = main([str(input_dir), str(tmp_path / "out"), "--no-progress"])
    assert exit_code == 1
    assert "failed" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    "argv",
    [
        ["--workers", "0", "in.png", "out.png"],
        ["--workers", "abc", "in.png", "out.png"],
        ["--color-space", "RGB", "in.png", "out.png"],
        ["in.png"],
        [],
    ],
)
def test_main_usage_errors_exit_with_code_2(argv) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_main_help_and_version_exit_zero(flag, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([flag])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert "image-processor" in captured.out


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_module_invocation_help_and_version(flag) -> None:
    completed = _run_module(flag)
    assert completed.returncode == 0, completed.stderr
    assert "image-processor" in completed.stdout


def test_module_invocation_processes_single_image(tmp_path, write_image, bgr_image) -> None:
    input_path = write_image(tmp_path / "input.png", bgr_image)
    output_path = tmp_path / "out" / "enhanced.png"
    completed = _run_module(str(input_path), str(output_path))
    assert completed.returncode == 0, completed.stderr
    assert output_path.is_file()


def test_run_batch_mode_returns_error_when_batch_process_raises_value_error(
    tmp_path, capsys
) -> None:
    input_path = tmp_path / "input.png"
    input_path.write_bytes(b"not a directory")
    args = argparse.Namespace(workers=2, no_progress=True)

    exit_code = image_processor._run_batch_mode(
        ImageProcessor(), input_path, tmp_path / "out", args
    )

    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err


def test_main_returns_error_when_processor_construction_fails(
    tmp_path, monkeypatch, capsys
) -> None:
    def raise_value_error(*_args, **_kwargs):
        raise ValueError("invalid processor configuration")

    monkeypatch.setattr(image_processor, "ImageProcessor", raise_value_error)

    exit_code = main([str(tmp_path / "input.png"), str(tmp_path / "out.png")])

    assert exit_code == 1
    assert "Error: invalid processor configuration" in capsys.readouterr().err
