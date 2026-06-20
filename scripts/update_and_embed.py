# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Asset Synchronization Tool

Pipeline:
    1. Regenerate endpoint_setup.ipynb from master_build_notebook.py + endpoint-config.yaml
    2. Update Base64-encoded engine/*.py payloads inside the notebook
"""

import base64
import json
import os
import re
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OS_DIR = os.path.join(REPO_ROOT, "engine")
NOTEBOOK_PATH = os.path.join(
    tempfile.gettempdir(), "endpoint-engine-output", "endpoint_setup.ipynb"
)
MASTER_BUILD = os.path.join(REPO_ROOT, "scripts", "master_build_notebook.py")
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "endpoint-config.yaml")


def _rebuild_notebook() -> None:
    config = os.environ.get("CONFIG", DEFAULT_CONFIG)
    if not os.path.exists(config):
        config = DEFAULT_CONFIG
    print(f"Step 1/2: Rebuilding notebook from {os.path.basename(config)}...")
    result = subprocess.run(
        [sys.executable, MASTER_BUILD, "--config", config],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Build failed:\n{result.stderr}")
    for line in result.stdout.strip().splitlines():
        if line.startswith("[BUILD]"):
            print(f"   {line}")


def _update_b64_payloads() -> list[str]:
    print("Step 2/2: Encoding engine/ files into notebook...")
    if not os.path.isdir(OS_DIR):
        print(f"   {OS_DIR} not found. Skipping payload update.")
        return []
    all_py_files = sorted(f for f in os.listdir(OS_DIR) if f.endswith(".py"))
    file_map = {
        "engine.py": "OS_ENGINE_B64",
        "models_config.py": "MODELS_CONFIG_B64",
    }
    unmapped = [f for f in all_py_files if f not in file_map and f != "__init__.py"]
    if unmapped:
        print(f"   Unmapped files: {unmapped}")

    with open(NOTEBOOK_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    updated = []
    for file_name, b64_key in file_map.items():
        file_path = os.path.join(OS_DIR, file_name)
        if not os.path.exists(file_path):
            print(f"   {file_name} not found. Skipping.")
            continue
        with open(file_path, "rb") as bf:
            raw = bf.read()
        b64_val = base64.b64encode(raw).decode()
        if base64.b64decode(b64_val) != raw:
            raise RuntimeError(f"Base64 round-trip failed for {file_name}")

        found = False
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                if b64_key in source:
                    pattern = rf"{b64_key} = '([^']*)'"
                    replacement = f"{b64_key} = '{b64_val}'"
                    if re.search(pattern, source):
                        new_source = re.sub(pattern, replacement, source)
                        cell["source"] = [s + "\n" for s in new_source.split("\n")]
                        found = True
                        updated.append(file_name)
                        break
        if not found:
            print(f"   Could not find {b64_key} in notebook.")

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    for fname in updated:
        fpath = os.path.join(OS_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"   {fname} ({size_kb:.1f} KB) embedded")
    return updated


def main() -> None:
    print("Synchronizing Endpoint Engine with Notebook...\n")
    _rebuild_notebook()
    print()
    _update_b64_payloads()
    print("\nSync complete.")


if __name__ == "__main__":
    main()
