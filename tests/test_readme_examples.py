"""Execute the fenced Python examples in README.md to verify they stay runnable."""

import re
from pathlib import Path

import pytest

README_PATH = Path(__file__).resolve().parent.parent / "README.md"
PYTHON_FENCE_PATTERN = re.compile(
    r"^```python[ \t]*\r?\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL
)


def extract_python_blocks(readme_text: str) -> list[str]:
    """Return the source code of every fenced ```python block in the document."""
    return [match.group(1) for match in PYTHON_FENCE_PATTERN.finditer(readme_text)]


def test_readme_python_examples_are_executable(
    tmp_path, monkeypatch, write_image, bgr_image
) -> None:
    blocks = extract_python_blocks(README_PATH.read_text(encoding="utf-8"))
    assert blocks, "README.md should contain at least one fenced python example"

    write_image(tmp_path / "input.jpg", bgr_image)
    write_image(tmp_path / "input_folder" / "sample.jpg", bgr_image)
    monkeypatch.chdir(tmp_path)

    for index, code in enumerate(blocks, start=1):
        namespace: dict[str, object] = {"__name__": "__main__"}
        try:
            exec(compile(code, f"README.md:python_block_{index}", "exec"), namespace)
        except Exception as exc:
            pytest.fail(f"README python block #{index} failed: {exc}\n--- block ---\n{code}")

    assert (tmp_path / "enhanced_input.jpg").is_file()
