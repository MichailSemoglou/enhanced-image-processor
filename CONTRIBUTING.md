# Contributing to Enhanced Image Processor

Thanks for your interest in improving Enhanced Image Processor. This guide covers development setup, the local quality gate, test expectations, and how to submit changes.

## Development setup

The project targets Python 3.10+. Create an isolated environment and install the package in editable mode with the dev extras:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

The dev extras install pytest, pytest-cov, Ruff 0.16 or newer, mypy, bandit 1.9 or newer, build, twine 7 or newer, and pip-audit 2.9 or newer. On Linux, OpenCV also needs the system libraries `libgl1` and `libglib2.0-0` (the CI workflow installs them with `apt-get`).

CI runs `bandit` in the test job and `pip-audit --skip-editable` in a separate audit job, and Dependabot checks Python dependencies and GitHub Actions weekly. Run `pip-audit -r requirements.txt` locally to check the pinned runtime dependencies.

## Local quality gate

Before opening a pull request, run the local gate from the repository root:

```bash
./scripts/check.sh
```

It runs the same lint, format, type, security, and coverage-gated test checks as the CI test job (the packaging build and wheel smoke test remain a separate CI build job):

```bash
ruff check .
ruff format --check .
mypy image_processor.py benchmarks/benchmark.py
bandit -q image_processor.py benchmarks/benchmark.py
pytest --cov --cov-branch --cov-fail-under=100 --cov-report=term-missing
```

The pytest step enforces 100% branch coverage over `image_processor.py` and `benchmarks/benchmark.py` (configured in `pyproject.toml`) and removes the generated `.coverage` file when the gate exits.

If Ruff reports formatting differences in Python files, apply them with `ruff format <file>`. `ruff format --check .` also checks Python code blocks embedded in Markdown, so run `ruff format README.md` after editing any documented Python example.

## Typing

Type information ships as full inline annotations, and mypy checks `image_processor.py` and `benchmarks/benchmark.py` as part of `./scripts/check.sh` and CI. `py.typed` is deliberately absent because the flat single-module setuptools `py-modules` layout has no package directory for a PEP 561 marker.

## Benchmark notebook

The local gate and CI test job only need the `dev` extra. Working with or executing `benchmarks/benchmark.ipynb` also requires the `notebook` extra:

```bash
pip install -e ".[dev,notebook]"
```

Interactive execution also requires a Jupyter frontend such as JupyterLab (`pip install jupyterlab`); the headless command below works with the extra alone.

`./scripts/check.sh` lints and format-checks the notebook through Ruff's notebook support; after editing it, run `ruff format benchmarks/benchmark.ipynb`. To execute the notebook headlessly from the repository root:

```bash
jupyter nbconvert --to notebook --execute benchmarks/benchmark.ipynb --output /tmp/benchmark_executed.ipynb
```

`benchmarks/sample.jpg` is the bundled 1920x1280 sample photo by Michail Semoglou, licensed under CC BY 4.0. Do not replace it with unlicensed images. `benchmarks/sample_previews.jpg` is the committed README render of the notebook's `previews` cell; regenerate it from the notebook output when the sample photo or preview styling changes.

## Test expectations

- Generate test images synthetically in memory with NumPy/OpenCV (see fixtures in `tests/conftest.py`) and write them into pytest's `tmp_path` when a file is needed.
- Do not commit binary image fixtures. The only exceptions are the bundled `benchmarks/sample.jpg` and its README preview render `benchmarks/sample_previews.jpg`.
- Keep every fenced `python` block in `README.md` complete and self-contained: include its own imports and `ImageProcessor` construction, and assume only that `input.jpg` and `input_folder/sample.jpg` exist in the working directory. `tests/test_readme_examples.py` executes each block in a temporary directory, so examples cannot rely on state from earlier blocks.
- Add or update tests for bug fixes and new behavior; the suite already covers the CLI, single-image enhancement, saving, batch processing, and README examples.
- Exercise every reachable branch with tests. Use `# pragma: no cover` only for proven-unreachable defensive clauses and report new exclusions in the pull request.

## Issues and pull requests

- Search existing issues before opening a new one.
- For bugs, use the bug report template and include the version from `image-processor --version`, your environment (OS, Python, OpenCV, NumPy), and a minimal reproducer.
- For feature ideas, use the feature request template and describe the problem, proposed solution, and alternatives considered.
- Do not file security reports as public issues; follow [SECURITY.md](SECURITY.md) instead.
- For pull requests, follow the pull request template: keep changes focused, reference the related issue, and confirm tests and checks pass.

## Changelog

Add a short entry under a new `## [Unreleased]` heading at the top of [CHANGELOG.md](CHANGELOG.md) for user-visible additions, changes, or fixes, following the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## Code of conduct

By participating in this project, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
