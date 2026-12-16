#!/usr/bin/env python3
"""Validate pytrio-cookbook directory conventions, naming, and README index links."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"

TWO_LEVEL_CATEGORIES = {"getting-started", "sft", "agentic-rl"}
THREE_LEVEL_CATEGORIES = {"preference", "rl", "distillation"}
ALLOWED_CATEGORIES = TWO_LEVEL_CATEGORIES | THREE_LEVEL_CATEGORIES
DISALLOWED_ROOT_DIRS = {"pytrio_cookbook", "common", "core", "framework"}

KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SNAKE_PY_RE = re.compile(r"^[a-z][a-z0-9_]*\.py$")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def iter_subdirs(path: Path) -> list[Path]:
    return sorted(
        p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    )


def extract_local_links(md_path: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    links: list[str] = []
    for raw in MD_LINK_RE.findall(text):
        target = raw.strip().split("#", 1)[0]
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        links.append(target)
    return links


def check_local_links(md_path: Path, errors: list[str]) -> set[Path]:
    resolved: set[Path] = set()
    for rel in extract_local_links(md_path):
        target = (md_path.parent / rel).resolve()
        if not target.exists():
            errors.append(f"Broken link in {md_path.relative_to(ROOT)}: {rel}")
        else:
            resolved.add(target)
    return resolved


def validate_case_dir(case_dir: Path, errors: list[str]) -> None:
    rel = case_dir.relative_to(ROOT)
    if not KEBAB_RE.match(case_dir.name):
        errors.append(f"Case directory must be kebab-case: {rel}")

    readme = case_dir / "README.md"
    if not readme.is_file():
        errors.append(f"Missing README.md in case directory: {rel}")

    py_files = [
        p
        for p in case_dir.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    if py_files and not (case_dir / "pyproject.toml").is_file():
        errors.append(f"Case directory with Python code must include pyproject.toml: {rel}")

    for py_file in sorted(case_dir.glob("*.py")):
        if not SNAKE_PY_RE.match(py_file.name):
            errors.append(f"Python file must be snake_case: {py_file.relative_to(ROOT)}")
        if py_file.name == "analyse.py":
            errors.append(f"Use 'analysis.py' instead of 'analyse.py': {py_file.relative_to(ROOT)}")


def main() -> int:
    errors: list[str] = []

    for req in ("README.md", "CONTRIBUTING.md", ".gitignore"):
        if not (ROOT / req).is_file():
            errors.append(f"Missing required root file: {req}")

    for forbidden in DISALLOWED_ROOT_DIRS:
        if (ROOT / forbidden).exists():
            errors.append(f"Shared framework directory is not allowed in cookbook: {forbidden}/")

    if not EXAMPLES_DIR.is_dir():
        errors.append("Missing examples/ directory")
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    leaf_cases: list[Path] = []
    algo_cases: dict[Path, list[Path]] = {}

    for category_dir in iter_subdirs(EXAMPLES_DIR):
        cat_name = category_dir.name
        if cat_name not in ALLOWED_CATEGORIES:
            errors.append(f"Unknown category under examples/: {cat_name}")
            continue

        if cat_name in TWO_LEVEL_CATEGORIES:
            cases = iter_subdirs(category_dir)
            if not cases:
                errors.append(f"Category has no case directories: {category_dir.relative_to(ROOT)}")
            for case_dir in cases:
                validate_case_dir(case_dir, errors)
                leaf_cases.append(case_dir)
        else:
            algos = iter_subdirs(category_dir)
            if not algos:
                errors.append(f"Category has no algorithm directories: {category_dir.relative_to(ROOT)}")
            for algo_dir in algos:
                if not KEBAB_RE.match(algo_dir.name):
                    errors.append(f"Algorithm directory must be kebab-case: {algo_dir.relative_to(ROOT)}")
                algo_readme = algo_dir / "README.md"
                if not algo_readme.is_file():
                    errors.append(f"Missing algorithm README.md: {algo_dir.relative_to(ROOT)}")
                tasks = iter_subdirs(algo_dir)
                if not tasks:
                    errors.append(f"Algorithm directory has no task subdirectories: {algo_dir.relative_to(ROOT)}")
                algo_cases[algo_dir] = tasks
                for task_dir in tasks:
                    validate_case_dir(task_dir, errors)
                    leaf_cases.append(task_dir)

    root_readme = ROOT / "README.md"
    if root_readme.is_file():
        root_links = check_local_links(root_readme, errors)
        for case_dir in leaf_cases:
            resolved_case = case_dir.resolve()
            if resolved_case not in root_links and (resolved_case / "README.md") not in root_links:
                errors.append(f"Case not linked from root README.md: {case_dir.relative_to(ROOT)}")

    for algo_dir, tasks in algo_cases.items():
        algo_readme = algo_dir / "README.md"
        if algo_readme.is_file():
            algo_links = check_local_links(algo_readme, errors)
            for task_dir in tasks:
                resolved_task = task_dir.resolve()
                if resolved_task not in algo_links and (resolved_task / "README.md") not in algo_links:
                    errors.append(
                        f"Task not linked from {algo_readme.relative_to(ROOT)}: {task_dir.relative_to(ROOT)}"
                    )

    if errors:
        print(f"Structure check failed with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK: validated {len(leaf_cases)} case directories across {len(ALLOWED_CATEGORIES)} categories "
        f"({len(algo_cases)} algorithm groups)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
