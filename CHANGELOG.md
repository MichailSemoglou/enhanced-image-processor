# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Updated the CI and release workflow actions to `actions/checkout` v7.0.1, `actions/setup-python` v7.1.0, `actions/upload-artifact` v7.0.2, and `actions/download-artifact` v8.0.2.
- Widened the `opencv-python` requirement to `>=4.14.0.94,<6` and updated the verified pin versions to `opencv-python==5.1.0.95` and `tqdm==4.70.2`. The OpenCV 5.1 wheel requires macOS 15 or newer; on macOS 13 and 14, pin `opencv-python==4.14.0.94` to use the OpenCV 4.14 wheel.

## [1.0.0] - 2027-01-01

First stable release.

- Packaging metadata in `pyproject.toml` (`enhanced-image-processor`) using setuptools `py-modules`, with Python 3.10-3.13 classifiers, dependency bounds, and dev extras.
- Command-line interface via the `image-processor` console script and `python -m image_processor`, supporting single-file and batch enhancement with `--clip-limit`, `--tile-size`, `--color-space`, `--auto`, `--no-normalize`, `--max-file-mb`, `--max-megapixels`, `--workers`, `--no-progress`, `--help`, and `--version`.
- `enhance_image` applies default input limits: it logs the reason and returns `None` for files larger than 256 MiB before decoding or decoded images larger than 100 megapixels. The constructor accepts `max_file_size` and `max_pixels` (`None` disables a limit), and the CLI exposes `--max-file-mb` and `--max-megapixels`.
- Pytest test suite covering `enhance_image`, `save_image`, `batch_process`, CLI behavior, the README Python examples, and the benchmark helpers, using synthetic in-memory images.
- `pytest-cov>=7` dev dependency and a 100% branch coverage gate over `image_processor.py` and `benchmarks/benchmark.py`, enforced by `scripts/check.sh` and CI.
- Local quality gate script (`scripts/check.sh`) running Ruff lint, Ruff format check, mypy, and the coverage-gated pytest suite.
- Static security scanning with `bandit>=1.9` over `image_processor.py` and `benchmarks/benchmark.py`, enforced by `scripts/check.sh` and CI.
- CI workflow (`.github/workflows/ci.yml`) testing Python 3.10-3.13 with pip caching, lint, format, type checks, bandit security scan, and coverage-gated tests, plus a separate build job that runs the package build, `twine check`, and a fresh-venv wheel smoke test outside the repository checkout.
- Release workflow (`.github/workflows/release.yml`) splitting build and publish jobs for OIDC PyPI trusted publishing on `v*` tags, with a `pypi` environment, publish-only `id-token: write`, non-cancelling per-tag concurrency, and release actions pinned to full commit SHAs.
- Benchmark script (`benchmarks/benchmark.py`) measuring per-color-space enhancement time on the bundled 1920x1280 sample photo (`benchmarks/sample.jpg`, CC BY 4.0).
- Computational quality-score graph in the benchmark notebook with typed scoring helpers in `benchmarks/benchmark.py` (`score_color_spaces`, `measure_quality`, and fixed rubric specs) that compare each color space against the original as a relative proxy. Clipping counts pixels with newly clipped channels, and improvements are only measured above an original signal floor.
- Exploratory benchmark notebook (`benchmarks/benchmark.ipynb`) with a timing bar chart (average milliseconds per color space and milliseconds per megapixel), before/after previews for every supported color space, and a `clip_limit`/`tile_size` sweep heatmap. Image sources work offline: the bundled sample photo (`benchmarks/sample.jpg`, a 1920x1280 resize of an original photo by Michail Semoglou, licensed CC BY 4.0), a local photo, and the seeded synthetic image.
- README preview figure (`benchmarks/sample_previews.jpg`), rendered from the benchmark notebook, showing the bundled 1920x1280 sample photo before and after enhancement for every supported color space.
- `notebook` optional dependency extra (`matplotlib>=3.8`, `nbformat>=5`, `nbconvert>=7`, `nbclient>=0.6`, `ipykernel>=6`) for running the benchmark notebook.
- Documentation and community files: expanded README (installation, CLI, error handling contract, known limitations, and measured benchmark), `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue templates, and a pull request template.
- `benchmarks/benchmark.py` exposes importable helper functions alongside its command-line entry point.
- `requirements.txt` pins the verified dependency versions, while flexible ranges live in `pyproject.toml`. Runtime dependency floors require `opencv-python>=4.14.0.94,<5`, `numpy>=2,<3`, and `tqdm>=4.67.1,<5`; OpenCV 4.14.0.94 includes the FFmpeg 8.1.2 and libwebp security fixes.
- CI dependency audit job and release audit step using `pip-audit --skip-editable`, a `pip-audit>=2.9` dev dependency, weekly Dependabot updates for Python dependencies and GitHub Actions, and release workflow notes for protecting the `pypi` environment.
- Dev requirement `twine>=7` matches the PEP 639 metadata produced by `setuptools>=77`.
- Logging uses a module-level `logger` with a `NullHandler`; the CLI configures logging, and importing the module does not.
- Type information ships as full inline annotations checked by mypy over `image_processor.py` and `benchmarks/benchmark.py`. `py.typed` is intentionally omitted because the flat single-module setuptools `py-modules` layout has no package directory to host a PEP 561 marker.
- `save_image` checks the return value of `cv2.imwrite` and logs and returns `False` when writing fails.
- `auto_optimize` does not mutate the shared `clip_limit` and `tile_size` attributes, keeping batch processing thread-safe and deterministic.
- Grayscale (2D or HxWx1) and BGRA inputs are handled correctly. The alpha channel is preserved and not enhanced; non-8-bit alpha is rescaled proportionally to 8-bit instead of min-max stretched, including floating-point opacity. Unsupported channel counts return `None` instead of raising, and degenerate non-8-bit conversions are normalized without collapsing to black.
- `normalize_output` preserves constant images instead of mapping them to black.
- Constructor and CLI parameter validation rejects non-finite or non-positive `clip_limit` values and requires `tile_size` to be an integer of at least 2.
- `enhance_image` path validation requires an existing file, so directories named with an image suffix are rejected.
- `batch_process` skips directories that happen to have an image suffix when collecting files, validates `max_workers`, and returns results in deterministic filename order.
- XYZ color-space enhancement scales the X and Z channels by the CLAHE luminance ratio to preserve chromaticity and avoid a green cast.
- Benchmark timing rejects non-positive `runs`. Quality captions report the fixed unchanged-image score of 50.0 separately from the comparison baseline, and output-directory write failures are wrapped consistently.

[1.0.0]: https://github.com/MichailSemoglou/enhanced-image-processor/releases/tag/v1.0.0
