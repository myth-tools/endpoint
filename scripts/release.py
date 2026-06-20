# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Release Orchestrator — PyPI + GitHub Release Pipeline
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, NoReturn

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONPYCACHEPREFIX"] = os.path.join(tempfile.gettempdir(), ".pycache")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_DIR = os.path.join(REPO_ROOT, "release")


class C:
    H = "\033[95m"
    B = "\033[94m"
    OK = "\033[92m"
    W = "\033[93m"
    F = "\033[91m"
    E = "\033[0m"
    BOLD = "\033[1m"


def log(msg: str) -> None:
    print(f"{C.B}{C.BOLD}{msg}{C.E}")


def ok(msg: str) -> None:
    print(f"{C.OK}{msg}{C.E}")


def warn(msg: str) -> None:
    print(f"{C.W}{msg}{C.E}")


def fail(msg: str) -> NoReturn:
    print(f"{C.F}{msg}{C.E}")
    sys.exit(1)


def run(
    cmd: list[str],
    cwd: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[Any]:
    if cmd and not os.path.isabs(cmd[0]):
        tool = shutil.which(cmd[0])
        if tool:
            cmd[0] = tool
    start = time.time()
    try:
        result = subprocess.run(cmd, cwd=cwd, check=check)
        ok(f"Completed in {time.time() - start:.2f}s")
        return result
    except subprocess.CalledProcessError as e:
        fail(f"Failed: {' '.join(cmd)} (code {e.returncode})")
        raise


def get_version() -> str:
    import tomllib

    pp = os.path.join(REPO_ROOT, "pyproject.toml")
    with open(pp, "rb") as f:
        data = tomllib.load(f)
    ver = data.get("project", {}).get("version")
    if not isinstance(ver, str):
        fail("Version not found in pyproject.toml")
    return ver


def verify_deps() -> None:
    required = {"gh": "GitHub CLI", "tar": "Archive tool"}
    missing = [f"  - {t}: {d}" for t, d in required.items() if shutil.which(t) is None]
    if missing:
        fail("Missing:\n" + "\n".join(missing))


def build_archive(version: str) -> str:
    log("Building archive...")
    name = f"endpoint-cli-v{version}.tar.gz"
    path = os.path.join(RELEASE_DIR, name)
    os.makedirs(RELEASE_DIR, exist_ok=True)
    run(
        [
            "tar",
            "-czf",
            path,
            "endpoint/",
            "endpoint-config.yaml",
            "pyproject.toml",
            "Makefile",
            "man/",
            "scripts/",
            "engine/",
            "cloudflare/",
            "README.md",
            "LICENSE",
            ".env.example",
        ],
        cwd=REPO_ROOT,
    )
    return path


def build_pypi() -> list[str]:
    log("Building PyPI package (wheel + sdist)...")
    run(["uv", "build"], cwd=REPO_ROOT)
    dist = os.path.join(REPO_ROOT, "dist")
    artifacts = sorted(
        os.path.join(dist, f)
        for f in os.listdir(dist)
        if f.endswith((".tar.gz", ".whl"))
    )
    for a in artifacts:
        ok(f"  {os.path.basename(a)}")
    return artifacts


def gen_checksums(artifacts: list[str]) -> str:
    log("Generating checksums...")
    cs_file = os.path.join(RELEASE_DIR, "SHA256SUMS.txt")
    with open(cs_file, "w") as f:
        for a in artifacts:
            sha = hashlib.sha256()
            with open(a, "rb") as bf:
                for block in iter(lambda: bf.read(4096), b""):
                    sha.update(block)
            f.write(f"{sha.hexdigest()}  {os.path.basename(a)}\n")
    return cs_file


def publish_github(version: str, artifacts: list[str]) -> None:
    tag = f"v{version}"
    log(f"Publishing {tag}...")

    repo = os.environ.get("GITHUB_REPO")
    if not repo:
        fail("Set GITHUB_REPO env var (e.g. 'user/repo').")

    subprocess.run(["git", "fetch"], cwd=REPO_ROOT, check=False)
    run(["git", "add", "-A"], cwd=REPO_ROOT)
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        run(
            ["git", "commit", "-m", f"release: v{version}"],
            cwd=REPO_ROOT,
            check=False,
        )

    subprocess.run(
        ["git", "push", "--delete", tag],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    subprocess.run(
        ["git", "tag", "-d", tag],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    run(["git", "tag", "-a", tag, "-m", f"Endpoint CLI v{version}"], cwd=REPO_ROOT)
    run(["git", "push", "--tags"], cwd=REPO_ROOT)

    subprocess.run(
        ["gh", "release", "delete", tag, "--repo", repo, "--yes", "--cleanup-tag"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    run(
        [
            "gh",
            "release",
            "create",
            tag,
            "--repo",
            repo,
            "--title",
            f"Endpoint CLI v{version}",
            "--generate-notes",
            *artifacts,
        ],
        cwd=REPO_ROOT,
    )
    ok(f"Release v{version} published!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"{C.H}{C.BOLD}Endpoint Release{C.E}\n")
    verify_deps()
    version = get_version()
    ok(f"Version: {version}")

    if not args.skip_audit:
        log("Running audit...")
        run(["uv", "run", "lint"], cwd=REPO_ROOT)
    else:
        log("Audit skipped.")

    log("Syncing engine...")
    run(["uv", "run", "endpoint-sync"], cwd=REPO_ROOT)

    log("Building PyPI package...")
    pypi_artifacts = build_pypi()

    log("Building archive...")
    archive = build_archive(version)
    collected = [archive, *pypi_artifacts]

    cs = gen_checksums(collected)
    collected.append(cs)

    if not args.dry_run:
        publish_github(version, collected)
        log("\nPyPI publish: run 'uv publish' to push to PyPI.")

    log("Release complete.")


if __name__ == "__main__":
    main()
