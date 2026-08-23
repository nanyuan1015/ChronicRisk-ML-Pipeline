"""Run lightweight, dependency-free checks before publishing the repository."""

from __future__ import annotations

import ast
import csv
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PATHS = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "paper/Bapmcm25201637.pdf",
    "problem/APMCM2025_Problem_B.pdf",
    "problem/dataset_description_appendix.docx",
    "data/raw/stroke.csv",
    "data/raw/heart.csv",
    "data/raw/cirrhosis.csv",
    "data/processed/stroke_processed.csv",
    "data/processed/heart_processed.csv",
    "data/processed/cirrhosis_processed.csv",
    "results/metrics/reproduced_summary.csv",
]
CSV_TARGETS = {
    "data/raw/stroke.csv": "stroke",
    "data/raw/heart.csv": "HeartDisease",
    "data/raw/cirrhosis.csv": "Status",
    "data/processed/stroke_processed.csv": "stroke",
    "data/processed/heart_processed.csv": "HeartDisease",
    "data/processed/cirrhosis_processed.csv": "Status",
}
FORBIDDEN_TEXT = [
    "C:/Users/" + "21628",
    "C:\\Users\\" + "21628",
    "PyCharm" + "MiscProject/" + "城市数据",
]


def check_expected_paths(errors: list[str]) -> None:
    for relative in EXPECTED_PATHS:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing expected file: {relative}")


def check_python_syntax(errors: list[str]) -> int:
    count = 0
    for path in sorted((ROOT / "src").glob("*.py")):
        count += 1
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"Python parse failed for {path.relative_to(ROOT)}: {exc}")
    return count


def check_forbidden_paths(errors: list[str]) -> None:
    for folder in (ROOT / "src", ROOT / "scripts"):
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".txt"}:
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            text = path.read_text(encoding="utf-8")
            for forbidden in FORBIDDEN_TEXT:
                if forbidden in text:
                    errors.append(
                        f"Hard-coded legacy path found in {path.relative_to(ROOT)}: {forbidden}"
                    )


def check_markdown_links(errors: list[str]) -> int:
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for target in pattern.findall(text):
            cleaned = target.strip().split("#", 1)[0]
            if not cleaned or cleaned.startswith(("http://", "https://", "mailto:")):
                continue
            checked += 1
            decoded = cleaned.replace("%20", " ")
            if not (path.parent / decoded).resolve().exists():
                errors.append(
                    f"Broken local link in {path.relative_to(ROOT)}: {target}"
                )
    return checked


def check_csv_headers(errors: list[str]) -> int:
    count = 0
    for relative, target in CSV_TARGETS.items():
        path = ROOT / relative
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
        count += 1
        if target not in header:
            errors.append(f"CSV target {target!r} missing from {relative}")
    return count


def main() -> int:
    errors: list[str] = []
    check_expected_paths(errors)
    python_count = check_python_syntax(errors)
    check_forbidden_paths(errors)
    link_count = check_markdown_links(errors)
    csv_count = check_csv_headers(errors)

    if errors:
        print("Repository verification failed:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(
        "Repository verification passed: "
        f"{python_count} Python files parsed, "
        f"{link_count} local Markdown links checked, "
        f"{csv_count} CSV schemas checked."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
