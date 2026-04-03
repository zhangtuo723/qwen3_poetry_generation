from __future__ import annotations

import sys


def main() -> None:
    message = (
        "Use one of these entrypoints:\n"
        "  uv run train-qwen3-poetry --help\n"
        "  uv run generate-qwen3-poetry --help\n"
    )
    sys.stdout.write(message)
