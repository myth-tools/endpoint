# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Code Quality & Security Audit Pipeline

Usage:
    python scripts/lint.py                       Auto-format + lint all .py files
    python scripts/lint.py --check               Check only, no auto-fix
    python scripts/lint.py --diff                Show what ruff would change
    python scripts/lint.py --ci                  CI mode (halt on first failure)
    python scripts/lint.py --skip tests          Skip tests
    python scripts/lint.py --target endpoint/    Only check endpoint/
    python scripts/lint.py --all-ext             Include .ipynb and other extensions
"""

import argparse
import contextlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import NoReturn, TextIO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.gettempdir()


# ── Cache / temp management ─────────────────────────────────────────


def _clean_legacy_caches() -> None:
    project_root = pathlib.Path(ROOT_DIR)
    for pattern in ("__pycache__", ".ruff_cache", ".pytest_cache", ".mypy_cache"):
        for cache_dir in project_root.rglob(pattern):
            with contextlib.suppress(Exception):
                if cache_dir.is_dir():
                    shutil.rmtree(cache_dir)


def _set_cache_env() -> None:
    os.environ["RUFF_CACHE_DIR"] = os.path.join(_TMP, "endpoint_ruff_cache")
    os.environ["PYTHONPYCACHEPREFIX"] = os.path.join(_TMP, "endpoint_pycache")
    os.environ["PYTEST_CACHE_DIR"] = os.path.join(_TMP, "endpoint_pytest_cache")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    _clean_legacy_caches()


_set_cache_env()


# ── CLI / output helpers ────────────────────────────────────────────


class Style:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    WARN = "\033[93m"
    FAIL = "\033[91m"
    END = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"


failures: list[tuple[str, int | str]] = []


def _writeline(line: str = "", file: TextIO | None = None) -> None:
    print(line, file=file)


def die(msg: str) -> NoReturn:
    print(f"{Style.FAIL}{msg}{Style.END}", file=sys.stderr)
    sys.exit(1)


# ── Argument parsing ────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python scripts/lint.py",
        description="Endpoint Code Quality & Security Audit Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/lint.py                       Auto-format + lint all .py files\n"
            "  python scripts/lint.py --check               Check only, no auto-fix\n"
            "  python scripts/lint.py --diff                Show what ruff would change\n"
            "  python scripts/lint.py --ci                  CI mode (halt on first failure)\n"
            "  python scripts/lint.py --skip tests          Skip tests\n"
            "  python scripts/lint.py --target endpoint/    Only check endpoint/\n"
            "  python scripts/lint.py --all-ext             Include .ipynb + other exts"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check only, no auto-fix (default is auto-fix)",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Auto-format (default — kept for backward compat)",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="Show diff of what ruff would change (no modifications)",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="CI mode: halt on first failure, no auto-fix",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="STEP",
        help="Skip a step (format, lint, typecheck, tests). May be repeated.",
    )
    parser.add_argument(
        "--target",
        nargs="+",
        default=[],
        metavar="PATH",
        help="Only check specific file(s) or director(ies)",
    )
    parser.add_argument(
        "--all-ext",
        action="store_true",
        help="Include .ipynb (and other ruff-supported extensions beyond .py)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output (pass --verbose to ruff)",
    )
    return parser.parse_args(argv)


# ── Dependency check ────────────────────────────────────────────────


def verify_deps() -> None:
    required = {"ruff": "code linter", "mypy": "type checker", "pytest": "test runner"}
    missing = [
        f"  {pkg}: {desc}"
        for pkg, desc in required.items()
        if shutil.which(pkg) is None
    ]
    if missing:
        die(
            "Missing dev dependencies:\n"
            + "\n".join(missing)
            + "\n\nInstall: uv sync --all-extras"
        )


# ── Step runner ─────────────────────────────────────────────────────


def run_step(
    name: str,
    cmd: list[str],
    cwd: str | None = None,
    halt: bool = True,
) -> bool:
    _writeline(f"\n{Style.BLUE}{Style.BOLD}{name}{Style.END}")
    start = time.time()
    try:
        subprocess.run(cmd, cwd=cwd, check=True)
        elapsed = time.time() - start
        print(f"{Style.GREEN}Completed in {elapsed:.2f}s{Style.END}")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        print(
            f"{Style.FAIL}Failed after {elapsed:.2f}s (code {e.returncode}){Style.END}"
        )
        failures.append((name, e.returncode))
        if halt:
            sys.exit(e.returncode)
        return False
    except FileNotFoundError:
        print(
            f"{Style.FAIL}Command not found: {cmd[0]}{Style.END}\n"
            f"  Install with: uv sync --all-extras"
        )
        failures.append((name, "NOT_FOUND"))
        if halt:
            sys.exit(1)
        return False
    except Exception as e:
        print(f"{Style.FAIL}Unexpected: {e}{Style.END}")
        failures.append((name, "UNEXPECTED"))
        if halt:
            sys.exit(1)
        return False


# ── Main pipeline ───────────────────────────────────────────────────


def _run_sync(skip: set[str]) -> None:
    if "sync" not in skip:
        run_step("Dependency Sync", ["uv", "sync", "--all-extras"], halt=True)


def _run_fix_phase(
    base_ruff: list[str], targets: list[str], ext_arg: list[str], skip: set[str]
) -> None:
    if "format" not in skip:
        run_step("Auto-format", [*base_ruff, "format", *targets, *ext_arg], halt=True)
    if "lint" not in skip:
        run_step(
            "Auto-safe-fix",
            [*base_ruff, "check", "--fix", *targets, *ext_arg],
            halt=True,
        )


def _run_format_check(
    base_ruff: list[str],
    targets: list[str],
    ext_arg: list[str],
    diff_flag: list[str],
    is_fix: bool,
    ci_halt: bool,
    skip: set[str],
) -> None:
    if "format" in skip:
        return
    if is_fix:
        run_step(
            "Format Check",
            [*base_ruff, "format", "--check", *targets, *ext_arg],
            halt=False,
        )
    else:
        run_step(
            "Format Check",
            [*base_ruff, "format", "--check", *diff_flag, *targets, *ext_arg],
            halt=ci_halt,
        )


def _run_lint_check(
    base_ruff: list[str],
    targets: list[str],
    ext_arg: list[str],
    diff_flag: list[str],
    verbose_flag: list[str],
    is_fix: bool,
    ci_halt: bool,
    skip: set[str],
) -> None:
    if "lint" in skip:
        return
    if is_fix:
        run_step("Lint Check", [*base_ruff, "check", *targets, *ext_arg], halt=False)
    else:
        run_step(
            "Lint Check",
            [*base_ruff, "check", *diff_flag, *verbose_flag, *targets, *ext_arg],
            halt=ci_halt,
        )


def _run_type_check(targets: list[str], skip: set[str], halt: bool) -> None:
    if "typecheck" not in skip:
        run_step("Type Check", [sys.executable, "-m", "mypy", *targets], halt=halt)


def _run_tests(skip: set[str], verbose_flag: list[str]) -> None:
    if "tests" not in skip:
        test_file = os.path.join(ROOT_DIR, "tests", "sanity_test.py")
        test_dir = os.path.join(ROOT_DIR, "tests")
        if os.path.exists(test_file):
            run_step(
                "Tests",
                [sys.executable, "-m", "pytest", test_file, "-v", *verbose_flag],
                halt=False,
            )
        elif os.path.exists(test_dir):
            run_step(
                "Tests",
                [sys.executable, "-m", "pytest", test_dir, "-v", *verbose_flag],
                halt=False,
            )


def _print_summary(total_start: float) -> None:
    total = time.time() - total_start
    if not failures:
        print(
            f"\n{Style.GREEN}{Style.BOLD}All checks passed ({total:.2f}s){Style.END}\n"
        )
    else:
        print(f"\n{Style.FAIL}{len(failures)} failure(s) ({total:.2f}s){Style.END}")
        for name, code in failures:
            print(f"  - {name} (code {code})")
        sys.exit(1)


def main() -> None:
    args = parse_args()
    total_start = time.time()
    print(f"{Style.HEADER}{Style.BOLD}Endpoint Audit{Style.END}\n")
    verify_deps()

    skip = {s for item in args.skip for s in item.split(",")}
    is_fix = (not args.check) and not args.ci
    _run_sync(skip)

    base_ruff: list[str] = [sys.executable, "-m", "ruff"]
    targets: list[str] = args.target if args.target else [ROOT_DIR]
    ext_arg: list[str] = ["--extension", "ipynb"] if args.all_ext else []
    verbose_flag: list[str] = ["--verbose"] if args.verbose else []
    diff_flag: list[str] = ["--diff"] if args.diff else []

    if is_fix:
        _run_fix_phase(base_ruff, targets, ext_arg, skip)
    _run_format_check(base_ruff, targets, ext_arg, diff_flag, is_fix, args.ci, skip)
    _run_lint_check(
        base_ruff, targets, ext_arg, diff_flag, verbose_flag, is_fix, args.ci, skip
    )
    _run_type_check(targets, skip, args.ci)
    _run_tests(skip, verbose_flag)
    _print_summary(total_start)


if __name__ == "__main__":
    main()
