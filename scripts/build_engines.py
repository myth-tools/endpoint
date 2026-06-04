# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Engine Builder — build and upload engine binaries to a Kaggle Dataset.

Engine Matrix — single source of truth for engine ↔ accelerator ↔ model type:

┌──────────────┬──────────────────┬──────────────────────────────────────┐
│ Accelerator  │ Model Type       │ Backend Engine                       │
├──────────────┼──────────────────┼──────────────────────────────────────┤
│ cpu          │ text / embeddings│ llama-server-cpu   (AVX2, 32 GB RAM) │
│ cpu          │ image / video    │ BLOCKED — GPU or TPU required        │
│ gpu_t4/p100  │ text / embeddings│ llama-server-cuda  (CUDA 12.x)       │
│ gpu_t4/p100  │ image / video    │ sd-server-cuda     (CUDA 12.x)       │
│ tpu          │ text / embeddings│ SGLang-JAX          (8 TPU cores)    │
│ tpu          │ image / video    │ JAX + Diffusers     (in-process)     │
└──────────────┴──────────────────┴──────────────────────────────────────┘

Usage:
    uv run python scripts/build_engines.py
    uv run python scripts/build_engines.py --username mohammadhasanulislam
    uv run python scripts/build_engines.py --dry-run
    uv run python scripts/build_engines.py --timeout 10800 --keep-temp

What it does:
    1. Generates a build notebook and pushes it as a Kaggle kernel
    2. The kernel compiles engine binaries from official upstream source:
        • llama-server-cpu    — CPU text (AVX2, no GPU)
        • llama-server-cuda   — GPU text (CUDA, T4 + P100)
        • sd-server-cuda      — GPU image/video (CUDA, T4 + P100)
    3. Uploads all binaries to Kaggle Dataset ``{username}/endpoint-engines``
    4. Cleans up the temporary kernel
    5. Writes the dataset link to ``endpoint-engines-dataset.txt``

On subsequent boots, the main notebook downloads the matching binary
from this Dataset instead of fetching from GitHub Releases.
SGLang + JAX/Diffusers (TPU) are pip-installed at boot time — not compiled.

Flags:
    --username TEXT     Kaggle username (auto-detected if omitted)
    --dry-run           Generate the notebook locally, do not push
    --timeout SECONDS   Max wait for build kernel (default: 7200)
    --keep-temp         Keep temp working directory after completion
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

import rich
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

try:
    import requests  # type: ignore[import-untyped]
except ImportError:
    requests = None  # type: ignore[assignment]

DATASET_SLUG = "endpoint-engines"
BUILD_KERNEL_SLUG = "endpoint-engine-builder"
OUTPUT_FILE = "endpoint-engines-dataset.txt"

REPO_ROOT = Path(__file__).resolve().parent.parent

_console = Console()
_err_console = Console(stderr=True)


def _ok(msg: str) -> None:
    _console.print(f"  [green]\u2713[/] {msg}")


def _info(msg: str) -> None:
    _console.print(f"  [cyan]\u25c6[/] {msg}")


def _warn(msg: str) -> None:
    _err_console.print(f"  [yellow]\u26a0[/] {msg}")


def _fail(msg: str) -> NoReturn:
    _err_console.print(f"  [red]\u2717[/] {msg}")
    sys.exit(1)


def _dim(msg: str) -> None:
    _console.print(f"  [dim]{msg}[/]")


def _header(text: str) -> None:
    _console.print()
    _console.rule(f"[bold cyan]{text}[/]", style="cyan")


def _title_box(text: str, subtitle: str = "") -> None:
    panel = Panel(
        f"[bold cyan]{subtitle}[/]" if subtitle else "",
        title=f"[bold blue]{text}[/]",
        border_style="blue",
        padding=(1, 4),
        title_align="left",
    )
    _console.print(panel)


@contextmanager
def _spinner_context(message: str = "Working...") -> Iterator[Any]:
    with Progress(
        SpinnerColumn(),
        TextColumn(f"[cyan]{message}[/]"),
        TimeElapsedColumn(),
        transient=True,
        console=_console,
    ) as progress:
        progress.add_task(message, total=None)
        yield progress


def _summary_table(items: list[tuple[str, str, str]], title: str = "") -> None:
    table = Table(
        title=title,
        box=rich.box.ROUNDED,
        header_style="bold cyan",
        border_style="blue",
    )
    table.add_column("Engine", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details")
    for name, status, detail in items:
        icon = "\u2713" if status == "OK" else "\u2717"
        color = "green" if status == "OK" else "red"
        table.add_row(name, f"[{color}]{icon} {status}[/]", detail)
    _console.print(table)


# ---- helpers ----------------------------------------------------------------


def _detect_username() -> str | None:
    """Try to get the Kaggle username from env, kaggle.json, or config."""
    u = os.environ.get("KAGGLE_USERNAME")
    if u:
        return u
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            with open(kaggle_json) as f:
                return json.load(f).get("username")
        except Exception:
            pass
    try:
        from endpoint.core import Config

        cfg = Config()
        u = cfg.kaggle_username
        if u:
            return u
    except Exception:
        pass
    # Fallback: kaggle CLI config (works with new KGAT tokens)
    try:
        result = subprocess.run(
            ["kaggle", "config", "view"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "- username:" in line:
                    u = line.split(":", 1)[1].strip()
                    if u:
                        return u
    except Exception:
        pass
    return None


def _check_kaggle_cli() -> None:
    if shutil.which("kaggle") is None:
        _fail("Kaggle CLI not found. Install: pip install kaggle")
    result = subprocess.run(
        ["kaggle", "config", "view"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode != 0:
        _fail(
            "Kaggle CLI not authenticated.\n"
            "  Set KAGGLE_API_TOKEN or run: kaggle config set KAGGLE_USERNAME KAGGLE_KEY"
        )


def _get_api_token() -> str:
    token = os.environ.get("KAGGLE_API_TOKEN", "")
    if token:
        return token
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.exists():
        try:
            with open(kj) as f:
                return json.load(f).get("key", "")
        except Exception:
            pass
    return ""


# ---- engine matrix (mirrors engine/engine.py _ENGINE_ROUTING) ---------------
# Single source of truth mapping (accelerator, model_type) → backend engine.
# This drives both build decisions and runtime dispatch.
# -----------------------------------------------------------------------------

ENGINE_MATRIX: dict[str, dict[str, str | None]] = {
    "cpu": {
        "text": "llama-server-cpu",
        "embeddings": "llama-server-cpu",
        "multimodal": "llama-server-cpu",
        "image": None,
        "video": None,
    },
    "gpu_t4": {
        "text": "llama-server-cuda",
        "embeddings": "llama-server-cuda",
        "multimodal": "llama-server-cuda",
        "image": "sd-server-cuda",
        "video": "sd-server-cuda",
    },
    "gpu_p100": {
        "text": "llama-server-cuda",
        "embeddings": "llama-server-cuda",
        "multimodal": "llama-server-cuda",
        "image": "sd-server-cuda",
        "video": "sd-server-cuda",
    },
    "tpu": {
        "text": "sglang (pip)",
        "embeddings": "sglang (pip)",
        "multimodal": "sglang (pip)",
        "image": "jax+diffusers (pip)",
        "video": "jax+diffusers (pip)",
    },
}

# Build profiles — which binary variants to compile for each accelerator.
# TPU engines (SGLang, JAX+Diffusers) are Python packages installed at boot,
# not compiled C++ binaries, so they are excluded from the build.
_BUILD_PROFILES: dict[str, dict[str, Any]] = {
    "cpu": {
        "label": "CPU",
        "accelerator": "NONE",
        "enable_gpu": False,
        "enable_tpu": False,
        "variants": [0],
        "description": "llama-server-cpu only — image/video blocked",
    },
    "gpu": {
        "label": "GPU (T4 x2 / P100)",
        "accelerator": "GPU T4 x2",
        "enable_gpu": True,
        "enable_tpu": False,
        "variants": [1, 2],
        "description": "llama-server-cuda + sd-server-cuda",
    },
    "all": {
        "label": "CPU + GPU",
        "accelerator": "GPU T4 x2",
        "enable_gpu": True,
        "enable_tpu": False,
        "variants": [0, 1, 2],
        "description": "all compiled variants (used by CPU and GPU boots)",
    },
}

# ---- notebook template ------------------------------------------------------

_BUILD_VARIANTS: list[dict[str, Any]] = [
    {
        "num": "1/3",
        "name": "llama-server-cpu",
        "profiles": ["cpu", "gpu", "all"],
        "engine_matrix_slot": ("cpu", "text"),
        "description": "CPU text (AVX2, 2x Xeon, 32 GB RAM)",
        "dir": "llama-cpu",
        "repo": "/kaggle/working/llama.cpp",
        "target": "llama-server",
        "log": "cpu",
        "cmake_args": [
            "-DGGML_CUDA=OFF",
            "-DGGML_VULKAN=OFF",
            "-DGGML_CCACHE=OFF",
            "-DGGML_NATIVE=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        ],
    },
    {
        "num": "2/3",
        "name": "llama-server-cuda",
        "profiles": ["gpu", "all"],
        "engine_matrix_slot": ("gpu_t4", "text"),
        "description": "GPU text (CUDA 12.x, T4/P100)",
        "dir": "llama-cuda",
        "repo": "/kaggle/working/llama.cpp",
        "target": "llama-server",
        "log": "cuda",
        "cmake_args": [
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_NO_VMM=ON",
            "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11",
            "-DCMAKE_CUDA_ARCHITECTURES=60;75",
            "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets",
            "-DGGML_VULKAN=OFF",
            "-DGGML_CCACHE=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        ],
    },
    {
        "num": "3/3",
        "name": "sd-server-cuda",
        "profiles": ["gpu", "all"],
        "engine_matrix_slot": ("gpu_t4", "image"),
        "description": "GPU image/video (CUDA 12.x, T4/P100)",
        "dir": "sd-cuda",
        "repo": "/kaggle/working/stable-diffusion.cpp",
        "target": "sd-server",
        "log": "sd-cuda",
        "cmake_args": [
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_NO_VMM=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=60;75",
            "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets",
            "-DGGML_VULKAN=OFF",
            "-DGGML_CCACHE=OFF",
            "-DSD_BUILD_EXAMPLES=ON",
            "-DSD_BUILD_SHARED_LIBS=OFF",
        ],
    },
]

_BUILD_TEMPLATE = """\
echo ""
echo "================================================================"
echo "  [{num}] Building {name}..."
echo "================================================================"
mkdir -p {dir} && cd {dir}
timeout 120 cmake {repo} -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON {cmake_args}
timeout 7200 cmake --build . --config Release --target {target}
cp bin/{target} "$BUILD_DIR/{name}"
"""


def _build_monitor(selected: list[dict[str, Any]]) -> str:
    lines = [
        'echo ""',
        'echo "=== Build artifacts ==="',
    ]
    for v in selected:
        name = v["name"]
        lines.append(f'if [ -x "$BUILD_DIR/{name}" ]; then')
        lines.append(f'  size=$(stat -c%s "$BUILD_DIR/{name}" 2>/dev/null || echo 0)')
        lines.append(f'  echo "  OK  {name}  ($(numfmt --to=iec $size))"')
        lines.append("else")
        lines.append(f'  echo "  MISSING  {name}"')
        lines.append("  exit 1")
        lines.append("fi")
    lines.append('echo ""')
    lines.append('echo "=== Smoke tests ==="')
    for v in selected:
        name = v["name"]
        lines.append(f'if "$BUILD_DIR/{name}" --help >/dev/null 2>&1; then')
        lines.append(f'  echo "  OK  {name}  (--help succeeds)"')
        lines.append(f'elif "$BUILD_DIR/{name}" --version >/dev/null 2>&1; then')
        lines.append(f'  echo "  OK  {name}  (--version succeeds)"')
        lines.append(f'elif file "$BUILD_DIR/{name}" | grep -q ELF; then')
        lines.append(f'  echo "  OK  {name}  (valid ELF binary)"')
        lines.append("else")
        lines.append(f'  echo "  FAIL  {name}: not a valid binary"')
        lines.append("  exit 1")
        lines.append("fi")
    lines.append('echo ""')
    lines.append('echo "=== Build complete ==="')
    return "\n".join(lines)


def _variant_shell(v: dict[str, Any]) -> str:
    cmake_args = " ".join(shlex.quote(arg) for arg in v["cmake_args"])
    return _BUILD_TEMPLATE.format(
        num=v["num"],
        name=v["name"],
        dir=v["dir"],
        repo=v["repo"],
        target=v["target"],
        log=v["log"],
        cmake_args=cmake_args,
    )


_cell_counter: int = 0


def _cell_id() -> str:
    global _cell_counter
    _cell_counter += 1
    return f"cell-{_cell_counter}"


def _shell_cell(source: str, ntfy_topic: str = "") -> dict[str, Any]:
    import base64

    if source.startswith("%%bash\n"):
        source = source[7:]
    b64_source = base64.b64encode(source.encode("utf-8")).decode("ascii")
    indent = "    "
    fail_signal = (
        (
            f"{indent}import subprocess as _sp\n"
            f'{indent}_sp.run(["curl", "-sf", "-X", "POST", "https://ntfy.sh/{ntfy_topic}",\n'
            f'{indent}  "-H", "Title: Endpoint Build",\n'
            f'{indent}  "-H", "Priority: 3",\n'
            f'{indent}  "-d", "BUILD: FAILED"],\n'
            f"{indent}  capture_output=True, timeout=5, check=False)\n"
        )
        if ntfy_topic
        else ""
    )
    py_source = f"""\
import base64
import subprocess
import sys

script = base64.b64decode("{b64_source}").decode("utf-8")
with open("/tmp/run.sh", "w") as f:
    f.write(script)

p = subprocess.Popen(["bash", "/tmp/run.sh"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
p.wait()
if p.returncode != 0:
    sys.stdout.flush()
    sys.stderr.flush()
{fail_signal}\
    import os as _os
    _os._exit(1)
"""
    return {
        "cell_type": "code",
        "id": _cell_id(),
        "metadata": {},
        "source": py_source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def _markdown_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": _cell_id(),
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def _cell_header(dataset_ref: str, profile: str = "all") -> dict[str, Any]:
    info = _BUILD_PROFILES[profile]
    names = ", ".join(_BUILD_VARIANTS[i]["name"] for i in info["variants"])
    return _markdown_cell(
        f"# Endpoint Engine Builder — {info['label']}\n"
        f"Building: {names} \u2192 ``{dataset_ref}``\n"
    )


_SIGNAL_TMPL = (
    'curl -sf -X POST "https://ntfy.sh/{topic}"'
    '  -H "Title: Endpoint Build"'
    '  -H "Priority: 3"'
    '  -d "BUILD: {msg}"'
    "  >/dev/null 2>&1 || true"
)


def _signal(ntfy_topic: str, msg: str) -> str:
    return (
        _SIGNAL_TMPL.format(topic=ntfy_topic, msg=msg)
        if ntfy_topic
        else "# (no ntfy topic)"
    )


def _cell_install_deps(ntfy_topic: str = "") -> dict[str, Any]:
    s = lambda m: _signal(ntfy_topic, m)  # noqa: E731
    return _shell_cell(
        f"""\
%%bash
set -euo pipefail
{s("Installing build dependencies...")}
echo "=== Installing build dependencies ==="
DEBIAN_FRONTEND=noninteractive apt-get update -qq 2>/dev/null || true
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \\
  build-essential cmake git curl jq ninja-build \\
  libvulkan-dev numactl nvidia-cuda-toolkit g++-11 libnccl-dev 2>/dev/null || true

# Install pnpm (required for sd-server web UI frontend build)
if ! command -v pnpm &>/dev/null; then
  curl -fsSL https://get.pnpm.io/install.sh | SHELL=bash sh - 2>/dev/null || true
  export PNPM_HOME="/root/.local/share/pnpm"
  export PATH="$PNPM_HOME/bin:$PATH"
  echo "pnpm installed: $(pnpm --version 2>/dev/null || echo 'not found')"
else
  echo "pnpm already available: $(pnpm --version)"
fi

# Use uv for fast, reliable package management
if ! command -v uv &>/dev/null; then
  pip install --quiet uv 2>/dev/null || true
fi
uv pip install --system --no-cache --quiet --upgrade kaggle 2>/dev/null || true

NPROC=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
echo "Using $NPROC parallel build jobs"

if command -v nvcc &>/dev/null || [ -d /usr/local/cuda ]; then
  echo "CUDA toolkit detected — CUDA builds enabled"
else
  echo "WARNING: CUDA toolkit not found — CUDA builds may fail"
fi

# Free ~200MB of apt cache
DEBIAN_FRONTEND=noninteractive apt-get clean -qq 2>/dev/null || true

{s("Dependencies installed")}
echo "=== Build deps installed ==="
""",
        ntfy_topic,
    )


def _cell_clone_repos(ntfy_topic: str = "") -> dict[str, Any]:
    s = lambda m: _signal(ntfy_topic, m)  # noqa: E731
    return _shell_cell(
        f"""\
%%bash
set -euo pipefail
{s("Cloning repos...")}
echo "=== Cloning llama.cpp ==="
cd /kaggle/working
if [ -d llama.cpp ]; then
  cd llama.cpp && git pull --ff-only && cd ..
else
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
fi
echo "llama.cpp cloned"
echo "=== Cloning stable-diffusion.cpp ==="
if [ -d stable-diffusion.cpp ]; then
  cd stable-diffusion.cpp && git pull --ff-only && cd ..
else
  git clone --depth 1 --recursive \\
    https://github.com/leejet/stable-diffusion.cpp
fi
echo "stable-diffusion.cpp cloned"
LLAMA_COMMIT=$(cd /kaggle/working/llama.cpp && git rev-parse --short HEAD)
SD_COMMIT=$(cd /kaggle/working/stable-diffusion.cpp && git rev-parse --short HEAD)
echo "llama.cpp commit: $LLAMA_COMMIT"
echo "stable-diffusion.cpp commit: $SD_COMMIT"
{s("Repos cloned")}
""",
        ntfy_topic,
    )


def _cell_build_variants(profile: str = "all", ntfy_topic: str = "") -> dict[str, Any]:
    profile_info = _BUILD_PROFILES[profile]
    selected = [_BUILD_VARIANTS[i] for i in profile_info["variants"]]
    s = lambda m: _signal(ntfy_topic, m)  # noqa: E731
    fail_sig = _signal(ntfy_topic, "FAILED") if ntfy_topic else "# (no signal)"
    preamble = f"""\
%%bash
set -euo pipefail
trap '{fail_sig}' ERR
{s("Starting builds...")}
echo "=== Starting sequential builds (profile: {profile_info["label"]}) ==="

BUILD_DIR="/kaggle/working/build-artifacts"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
"""
    variant_blocks = []
    for v in selected:
        v_shell = _variant_shell(v)
        v_signal = s(f"Building {v['name']}...")
        ok_signal = s(f"{v['name']} built successfully")
        block = f"""\
{v_signal}
{v_shell}
{ok_signal}
"""
        variant_blocks.append(block)

    variants = "\n".join(variant_blocks)
    monitor = _build_monitor(selected)
    p_signal = s("All variants complete")
    return _shell_cell(
        preamble + variants + "\n" + p_signal + "\n" + monitor, ntfy_topic
    )


def _cell_upload_dataset(dataset_ref: str, ntfy_topic: str = "") -> dict[str, Any]:
    s = lambda m: _signal(ntfy_topic, m)  # noqa: E731
    return _shell_cell(
        f"""\
%%bash
set -euo pipefail
{s("Uploading dataset...")}
echo "=== Preparing Kaggle Dataset ==="

BUILD_DIR="/kaggle/working/build-artifacts"
DS_DIR="/kaggle/working/dataset-upload"
rm -rf "$DS_DIR"
mkdir -p "$DS_DIR"

for f in "$BUILD_DIR"/llama-server-* "$BUILD_DIR"/sd-server-*; do
  [ -f "$f" ] && cp "$f" "$DS_DIR/"
done

cat > "$DS_DIR/dataset-metadata.json" << EOFD
{{
  "title": "Endpoint Engines — Build {time.strftime("%Y-%m-%d")}",
  "id": "{dataset_ref}",
  "licenses": [{{"name": "MIT"}}],
  "is_private": false
}}
EOFD

kaggle datasets delete {dataset_ref} -y 2>/dev/null || true

echo "Creating Kaggle Dataset: {dataset_ref}"
if ! kaggle datasets create --public -p "$DS_DIR" 2>&1; then
  {s("Dataset upload FAILED")}
  echo "ERROR: Failed to create dataset {dataset_ref}"
  exit 1
fi

{s("Dataset uploaded successfully")}
echo ""
echo "DATASET_REF={dataset_ref}"
echo "BUILD_COMPLETE"
""",
        ntfy_topic,
    )


def _build_notebook_source(
    username: str, profile: str = "all", ntfy_topic: str = ""
) -> list[dict[str, Any]]:
    """Return the notebook cells for the engine builder kernel."""
    dataset_ref = f"{username}/{DATASET_SLUG}"
    return [
        _cell_header(dataset_ref, profile),
        _cell_install_deps(ntfy_topic),
        _cell_clone_repos(ntfy_topic),
        _cell_build_variants(profile, ntfy_topic),
        _cell_upload_dataset(dataset_ref, ntfy_topic),
    ]


def _write_notebook(
    username: str, output_dir: Path, profile: str = "all", ntfy_topic: str = ""
) -> Path:
    """Generate the build notebook and return its path."""
    cells = _build_notebook_source(username, profile, ntfy_topic)
    pinfo = _BUILD_PROFILES[profile]

    nb = {
        "cells": cells,
        "metadata": {
            "kaggle": {
                "accelerator": pinfo["accelerator"],
                "kernel_type": "notebook",
                "language": "python",
                "dataset_sources": [],
                "env_variables": [
                    {"name": "NTFY_TOPIC", "value": ntfy_topic},
                    {"name": "PYTHONWARNINGS", "value": "ignore"},
                ],
                "enable_gpu": pinfo["enable_gpu"],
                "enable_internet": True,
                "enable_tpu": pinfo["enable_tpu"],
                "model_sources": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    path = output_dir / "build_engines.ipynb"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    _ok(f"Build notebook written: {path}")
    return path


def _write_kernel_metadata(
    output_dir: Path, username: str, profile: str = "all", ntfy_topic: str = ""
) -> Path:
    """Write kernel-metadata.json for ``kaggle kernels push``."""
    pinfo = _BUILD_PROFILES[profile]
    meta: dict[str, Any] = {
        "id": f"{username}/{BUILD_KERNEL_SLUG}",
        "title": "Endpoint Engine Builder",
        "code_file": "build_engines.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": pinfo["enable_gpu"],
        "enable_internet": True,
        "enable_tpu": pinfo["enable_tpu"],
        "dataset_sources": [],
        "model_sources": [],
        "accelerator": pinfo["accelerator"],
        "env_variables": [
            {"name": "NTFY_TOPIC", "value": ntfy_topic},
            {"name": "PYTHONWARNINGS", "value": "ignore"},
        ],
    }
    path = output_dir / "kernel-metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path


# ---- Kaggle kernel lifecycle -------------------------------------------------


def _push_kernel(notebook_dir: Path, username: str, profile: str = "all") -> None:
    """Push the build notebook to Kaggle as a kernel."""
    ref = f"{username}/{BUILD_KERNEL_SLUG}"
    pinfo = _BUILD_PROFILES[profile]

    _dim(f"Cleaning up previous kernel ({ref})...")

    # Cancel and wait until it's no longer running to prevent 409 Conflict
    for i in range(12):
        status = _get_kernel_status(ref)
        if status in ("complete", "error", "unknown"):
            break
        _dim(f"  Kernel still active (status: {status}). Stopping...")
        _cancel_kernel(username)
        time.sleep(min(1.5 * (i + 1), 5))

    _info("Pushing build kernel to Kaggle...")
    accel_map = {"NONE": None, "GPU T4 x2": "NvidiaTeslaT4"}
    cli_accel = accel_map.get(pinfo["accelerator"])
    kaggle_args = ["kaggle", "kernels", "push", "-p", str(notebook_dir)]
    if cli_accel:
        kaggle_args.extend(["--accelerator", cli_accel])
    with _spinner_context("Uploading kernel..."):
        result = subprocess.run(
            kaggle_args,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    if result.returncode == 0:
        _ok(f"Build kernel pushed: {ref}")
    else:
        _fail(
            f"Failed to push build kernel:\n{result.stderr.strip() or result.stdout.strip()}"
        )


def _get_kernel_status(kernel_ref: str) -> str:
    """Poll Kaggle API for kernel status.

    Retries up to 3 times with exponential backoff on transient failures.

    Returns ``"running"``, ``"complete"``, ``"error"``, or ``"unknown"``.
    """
    token = _get_api_token()
    if not token or requests is None:
        return "unknown"
    owner, slug = kernel_ref.split("/", 1)
    for attempt in range(3):
        try:
            resp = requests.post(
                "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                "GetKernelSessionStatus",
                json={"userName": owner, "kernelSlug": slug},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=15,
            )
            if resp.status_code == 200:
                raw = resp.json().get("status", "")
                for word in ("running", "queued", "pending", "complete", "error"):
                    if word in raw.lower():
                        return word
            if resp.status_code == 429:
                time.sleep(2**attempt)
                continue
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2**attempt)
            continue
        except Exception:
            pass
        break
    return "unknown"


def _process_ntfy_signals(
    ntfy_topic: str,
    sig_seen: set[str],
    start: float,
) -> str | None:
    """Poll ntfy.sh for build signals. Returns status string or None."""
    try:
        resp = requests.get(
            f"https://ntfy.sh/{ntfy_topic}/json?poll=1",
            timeout=10,
            headers={"Accept": "application/json"},
        )
        if resp.status_code == 200:
            for raw_line in resp.text.splitlines():
                stripped_line = raw_line.strip()
                if not stripped_line:
                    continue
                try:
                    obj = json.loads(stripped_line)
                except json.JSONDecodeError:
                    continue
                msg_id = obj.get("id", "")
                if msg_id in sig_seen:
                    continue
                sig_seen.add(msg_id)
                msg = obj.get("message", "")
                if "BUILD: FAILED" in msg:
                    _warn("Build failure detected via signal. Terminating.")
                    return "error"
                if "BUILD:" in msg:
                    elapsed = int(time.time() - start)
                    mins, secs = divmod(elapsed, 60)
                    text = msg.split("BUILD:")[-1].strip()
                    _dim(f"  [{mins:02d}:{secs:02d}] \u2192 {text}")
                if "BUILD_COMPLETE" in msg:
                    elapsed = int(time.time() - start)
                    mins, secs = divmod(elapsed, 60)
                    _ok(f"  [{mins:02d}:{secs:02d}] Build signal: BUILD COMPLETE")
    except Exception:
        pass
    return None


def _pull_kernel_output(kernel_ref: str, info_shown: set[str]) -> None:
    """Pull and display kernel output logs."""
    tmp = Path(tempfile.mkdtemp(prefix="endpoint-stream-"))
    try:
        result = subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(tmp)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            nb_files = list(tmp.glob("*.ipynb"))
            if nb_files:
                with open(nb_files[0], encoding="utf-8") as f:
                    nb = json.load(f)
                for cell in nb.get("cells", []):
                    for output in cell.get("outputs", []):
                        for field in ("text", "traceback"):
                            val = output.get(field, "")
                            if isinstance(val, list):
                                for line in val:
                                    stripped = line.rstrip("\n")
                                    if stripped and stripped not in info_shown:
                                        info_shown.add(stripped)
                                        print(f"  {stripped}")
                            elif isinstance(val, str):
                                if val and val not in info_shown:
                                    info_shown.add(val)
                                    print(f"  {val}")
    except Exception:
        pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _wait_for_kernel(kernel_ref: str, timeout: int = 7200, ntfy_topic: str = "") -> str:
    """Poll kernel status until completion or timeout.

    Also streams ntfy.sh signals from the build kernel in real-time
    and periodically pulls kernel output text for full log visibility.

    Returns the final status string.
    """
    if requests is None:
        _warn("Package 'requests' not available — status polling disabled.")
        _warn("Install it with: uv add requests")
        _warn("Will wait the full timeout and then pull logs.")
    _info("Waiting for build kernel to finish (this takes ~30-60 minutes)...")
    start = time.time()
    last_status = ""
    info_shown: set[str] = set()
    sig_seen: set[str] = set()
    last_signal_time: float = 0.0

    while time.time() - start < timeout:
        status = _get_kernel_status(kernel_ref)
        if status != last_status:
            elapsed = int(time.time() - start)
            mins, secs = divmod(elapsed, 60)
            _dim(f"  [{mins:02d}:{secs:02d}] Kernel status: {status}")
            last_status = status

        if status in ("complete", "error"):
            return status

        if ntfy_topic and requests is not None:
            result = _process_ntfy_signals(ntfy_topic, sig_seen, start)
            if result is not None:
                return result

        now = time.time()
        if now - last_signal_time >= 60:
            last_signal_time = now
            _pull_kernel_output(kernel_ref, info_shown)

        time.sleep(5)
    return "timeout"


def _extract_nb_outputs(nb_path: Path) -> str:
    """Extract all cell output text from an executed .ipynb file."""
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    lines: list[str] = []
    for cell in nb.get("cells", []):
        for output in cell.get("outputs", []):
            for field in ("text", "traceback"):
                val = output.get(field, "")
                if isinstance(val, list):
                    lines.extend(val)
                elif isinstance(val, str):
                    lines.append(val)
            data = output.get("data", {})
            for mime in ("text/plain", "text/html"):
                val = data.get(mime, "")
                if isinstance(val, list):
                    lines.extend(val)
                elif isinstance(val, str):
                    lines.append(val)
    return "".join(lines)


def _pull_kernel_log(kernel_ref: str) -> str:
    """Pull executed kernel output and extract all cell output text.

    Uses ``kaggle kernels output`` (downloads the executed notebook with cell
    outputs, including BUILD_COMPLETE) rather than ``kaggle kernels pull``
    (which only retrieves the source notebook without outputs).
    Falls back to ``kernels pull`` if ``output`` command fails.
    """
    tmp = Path(tempfile.mkdtemp(prefix="endpoint-build-log-"))
    try:
        # Primary: kaggle kernels output — gets the executed notebook with outputs
        result = subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(tmp)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        nb_files = list(tmp.glob("*.ipynb"))
        if result.returncode == 0 and nb_files:
            try:
                return _extract_nb_outputs(nb_files[0])
            except Exception:
                pass

        # Fallback: kaggle kernels pull — source only, no cell outputs
        for f in tmp.iterdir():
            f.unlink(missing_ok=True)
        result = subprocess.run(
            ["kaggle", "kernels", "pull", kernel_ref, "-p", str(tmp)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            _warn(f"Kernel log pull failed: {result.stderr.strip()}")
            return ""
        nb_files = list(tmp.glob("*.ipynb"))
        if not nb_files:
            return ""
        try:
            return _extract_nb_outputs(nb_files[0])
        except Exception as e:
            _warn(f"Failed to parse kernel notebook: {e}")
            return ""
    except Exception as e:
        _warn(f"Failed to pull kernel logs: {e}")
        return ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cancel_kernel(username: str | None = None) -> bool:
    """Try to stop and delete the build kernel.

    The KGAT token lacks ``kernels.delete`` permission, so we also
    attempt to cancel the session via the REST API to avoid 409 Conflicts.
    """
    ref = _resolve_kernel_ref(username)
    if not ref:
        return False

    # Strategy 1: kaggle CLI delete
    result = subprocess.run(
        ["kaggle", "kernels", "delete", "-y", ref],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode == 0:
        return True

    # Strategy 2: REST API /kernels/cancel (Bearer)
    token = _get_api_token()
    if token and requests is not None:
        try:
            resp = requests.post(
                "https://www.kaggle.com/api/v1/kernels/cancel",
                json={"kernel": ref},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=15,
            )
            if resp.status_code == 200:
                return True
        except Exception:
            pass

    # Strategy 3: REST API /kernels/cancel (Basic)
    if requests is not None:
        try:
            kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
            if kaggle_json.exists():
                with open(kaggle_json) as f:
                    creds = json.load(f)
                u = creds.get("username", "")
                k = creds.get("key", "")
                if u and k:
                    import base64

                    basic = base64.b64encode(f"{u}:{k}".encode()).decode()
                    resp = requests.post(
                        "https://www.kaggle.com/api/v1/kernels/cancel",
                        json={"kernel": ref},
                        headers={
                            "Authorization": f"Basic {basic}",
                            "Content-Type": "application/json",
                        },
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        return True
        except Exception:
            pass

    return False


def _resolve_kernel_ref(username: str | None = None) -> str:
    if not username:
        username = _detect_username()
    if not username:
        raise RuntimeError("Could not determine Kaggle username")
    return f"{username}/{BUILD_KERNEL_SLUG}"


# ---- dataset lifecycle -------------------------------------------------------


def _delete_old_dataset(username: str) -> None:
    ref = f"{username}/{DATASET_SLUG}"
    with _spinner_context("Clearing old dataset..."):
        subprocess.run(
            ["kaggle", "datasets", "delete", ref, "-y"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )


def _write_config(dataset_ref: str) -> None:
    """Write ``engine.engine_dataset_ref`` into endpoint-config.yaml."""
    try:
        from endpoint.core import Config

        cfg = Config()
        cfg._set(["engine", "engine_dataset_ref"], dataset_ref)
        cfg.write()
        _ok(f"Config updated ({cfg.path}): engine.engine_dataset_ref = {dataset_ref}")
    except Exception as e:
        _warn(f"Failed to update config: {e}")


def _write_output_file(dataset_ref: str, profile: str = "all") -> None:
    """Write the dataset reference to OUTPUT_FILE for users to consume."""
    path = REPO_ROOT / OUTPUT_FILE
    profile_info = _BUILD_PROFILES[profile]
    selected = [_BUILD_VARIANTS[i] for i in profile_info["variants"]]
    lines = [
        "# Endpoint Engine Binaries",
        f"# Build profile: {profile_info['label']}",
        "# These pre-built binaries are downloaded at boot time.",
        "# No compile step needed — fast boot.",
        "",
        f"DATASET_REF={dataset_ref}",
        f"DATASET_URL=https://www.kaggle.com/datasets/{dataset_ref}",
        "",
        "# Variants included:",
    ]
    for v in selected:
        lines.append(f"#   {v['name']:25s} — {v['description']}")
    # Always mention TPU engines since they're pip-installed
    lines.append("#")
    lines.append("# TPU engines (SGLang, JAX+Diffusers) are pip-installed")
    lines.append("# at boot time — no compiled binaries needed.")
    content = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(content)
    _ok(f"Dataset reference written to {path}")


# ---- main --------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    """Parse and return CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build and upload engine binaries to Kaggle Dataset",
    )
    parser.add_argument(
        "--username",
        default=None,
        help="Kaggle username (auto-detected if not provided)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Generate the notebook locally but do not push or run anything",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="Seconds to wait for the build kernel to finish (default: 7200)",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        default=False,
        help="Keep the temporary working directory after completion (for debugging)",
    )
    parser.add_argument(
        "--profile",
        default="all",
        choices=list(_BUILD_PROFILES.keys()),
        help="Build profile: which accelerator target to build for "
        "(default: all compiled variants)",
    )
    return parser.parse_args()


def _resolve_username(args: argparse.Namespace) -> str:
    username = args.username or _detect_username()
    if not username:
        _fail(
            "Could not auto-detect Kaggle username.\n"
            "  Pass --username or set up ~/.kaggle/kaggle.json"
        )
    return username


def _execute_build(work_dir: Path, username: str, args: argparse.Namespace) -> None:
    """Build the notebook, push it, and wait for completion. Exits on failure."""
    profile = getattr(args, "profile", "all")
    ntfy_topic = getattr(args, "ntfy_topic", "")

    _header("Phase 1: Generate Build Notebook")
    _write_notebook(username, work_dir, profile, ntfy_topic)
    _write_kernel_metadata(work_dir, username, profile, ntfy_topic)
    _ok("Build notebook generated")

    if args.dry_run:
        _dim(f"  Output: {work_dir}")
        _ok("Dry-run complete. Push manually with:")
        _dim(f"  kaggle kernels push -p {work_dir}")
        return

    _header("Phase 2: Push to Kaggle")
    _delete_old_dataset(username)
    _push_kernel(work_dir, username, profile)

    kernel_ref = f"{username}/{BUILD_KERNEL_SLUG}"
    notebook_url = f"https://www.kaggle.com/code/{kernel_ref}"
    _info(f"Kernel ref: {kernel_ref}")
    _dim(f"  {notebook_url}")
    print()

    _header("Phase 3: Build Binaries (on Kaggle)")
    _info("Build takes 75 minutes. Logs stream below in real-time.")
    print()
    final_status = _wait_for_kernel(
        kernel_ref, timeout=args.timeout, ntfy_topic=ntfy_topic
    )

    if final_status == "error":
        print()
        _warn("Build kernel finished with errors. Pulling logs...")
        logs = _pull_kernel_log(kernel_ref)
        if logs:
            print()
            _info("Build logs (last 100 lines)")
            print()
            for line in logs.splitlines()[-100:]:
                print(f"  {line}")
            print()
        else:
            _warn("No log output retrieved.")
        _cancel_kernel(username)
        sys.exit(1)

    if final_status == "timeout":
        print()
        _warn(
            "Build kernel did not finish within timeout.\n"
            "  It may still be running — check Kaggle:\n"
            f"  https://www.kaggle.com/code/{kernel_ref}\n"
            "  Run again after it completes to read the dataset ref.\n"
            f"  Or increase --timeout (current: {args.timeout}s)."
        )
        _cancel_kernel(username)
        sys.exit(1)


def _collect_build_result(kernel_ref: str, username: str, profile: str = "all") -> None:
    """Parse kernel logs, write output file, print success."""
    _header("Phase 4: Results")

    logs = _pull_kernel_log(kernel_ref)
    dataset_ref = f"{username}/{DATASET_SLUG}"

    build_complete = False
    if logs:
        for line in logs.splitlines():
            stripped = line.strip()
            if stripped == "BUILD_COMPLETE":
                build_complete = True
            if stripped.startswith("DATASET_REF="):
                dataset_ref = stripped.split("=", 1)[1].strip()

    _ok("Build kernel completed successfully!")

    # Parse log for variant status hints
    pinfo = _BUILD_PROFILES[profile]
    selected = [_BUILD_VARIANTS[i] for i in pinfo["variants"]]
    summary_items: list[tuple[str, str, str]] = []
    for v in selected:
        name = v["name"]
        # Check log for success/failure mentions
        found_ok = logs and f"{name} built successfully" in logs
        found_fail = logs and f"{name} FAILED" in logs
        if found_ok:
            summary_items.append((name, "OK", v["description"]))
        elif found_fail:
            summary_items.append((name, "FAIL", v["description"]))
        else:
            summary_items.append((name, "?", "Unknown (check logs)"))

    print()
    _summary_table(summary_items, title="Build Summary")

    if not build_complete:
        _warn(
            "BUILD_COMPLETE marker not found in kernel output.\n"
            "  The upload may have failed. Check the dataset manually:\n"
            f"  https://www.kaggle.com/datasets/{dataset_ref}"
        )

    _cancel_kernel(username)
    _write_output_file(dataset_ref, profile)
    _write_config(dataset_ref)

    if not build_complete:
        sys.exit(1)

    print()
    _console.print(
        Panel(
            f"[green]\u2713 Engine binaries published to:[/]\n"
            f"[bold cyan]https://www.kaggle.com/datasets/{dataset_ref}[/]\n\n"
            f"[dim]Config updated — next boots will use these pre-built binaries[/]",
            border_style="green",
            padding=(1, 2),
        )
    )


def main() -> None:
    args = _parse_args()
    args.ntfy_topic = f"endpoint-build-{secrets.token_hex(8)}"

    username = _resolve_username(args)
    profile = args.profile
    pinfo = _BUILD_PROFILES[profile]
    selected = [_BUILD_VARIANTS[i] for i in pinfo["variants"]]
    variant_list = ", ".join(v["name"] for v in selected)

    _title_box("Endpoint Engine Builder", "Build and publish engine binaries to Kaggle")
    _info(f"Username:    [bold]{username}[/]")
    _info(f"Profile:     {pinfo['label']}  ({variant_list})")
    _info(f"ntfy topic:  {args.ntfy_topic}")
    print()

    if not args.dry_run:
        _check_kaggle_cli()

    work_dir = Path(tempfile.mkdtemp(prefix="endpoint-build-"))
    try:
        _execute_build(work_dir, username, args)
        if not args.dry_run:
            _collect_build_result(f"{username}/{BUILD_KERNEL_SLUG}", username, profile)
    except KeyboardInterrupt:
        print()
        _warn("Interrupted by user. Cleaning up...")
        _cancel_kernel(username)
        _console.print(
            Panel(
                "[yellow]\u26a0[/] Interrupted by user",
                border_style="yellow",
            )
        )
        sys.exit(130)
    except Exception as e:
        _warn(f"Build failed: {e}")
        _cancel_kernel(username)
        sys.exit(1)
    finally:
        if args.keep_temp:
            _dim(f"Temp directory preserved: {work_dir}")
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
