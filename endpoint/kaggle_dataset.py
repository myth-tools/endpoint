# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Kaggle Dataset model storage management.

Provides functions to list, create, and delete Kaggle Datasets used as
model storage for Endpoint VPS. Models are stored in Kaggle Datasets
rather than the limited /kaggle/working/ directory.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
from typing import Any

import requests

from endpoint import __version__
from endpoint.core import console

_USER_AGENT = f"endpoint-cli/{__version__}"

KAGGLE_DATASET_PREFIX = "endpoint-"
"""All endpoint-managed Kaggle Datasets use this prefix."""

_EXCLUDED_DATASET_SLUGS: set[str] = {"endpoint-engines"}
"""Dataset slugs that match the prefix but are NOT models (e.g. engine binaries)."""

KAGGLE_INPUT_DIR = "/kaggle/input"
"""Standard Kaggle input directory where datasets are mounted."""


def _fetch_hf_base_model(model_id: str) -> str | None:
    """Fetch the canonical base model name from HuggingFace API.

    Returns the base_model from cardData if available, otherwise the
    canonical modelId from the API. Returns None on any failure.
    """
    try:
        import requests

        resp = requests.get(
            f"https://huggingface.co/api/models/{model_id}",
            timeout=10,
            headers={"User-Agent": _USER_AGENT},
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        card_data = data.get("cardData") or {}
        base = card_data.get("base_model")
        if base and isinstance(base, str):
            return base
        raw = data.get("modelId")
        if isinstance(raw, str):
            return raw
        return None
    except Exception:
        return None


def get_model_codename(model_id: str) -> str:
    """Generate a short, readable dataset codename from a HF model ID.

    Fetches the canonical model name from HuggingFace API to avoid
    hardcoded suffix-stripping logic. Falls back to the input model_id.

    Examples:
      'bartowski/Qwen2.5-Coder-3B-Instruct-abliterated-GGUF'
        → 'endpoint-qwen2.5-coder-3b'  (base_model: Qwen/Qwen2.5-Coder-3B-Instruct)
      'Qwen/Qwen2.5-1.5B-Instruct-GGUF'
        → 'endpoint-qwen2.5-1.5b'
    """
    hf_name = _fetch_hf_base_model(model_id) or model_id
    slug = hf_name.rsplit("/", 1)[-1]
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", slug).lower().strip("-")
    slug = slug[: 50 - len(KAGGLE_DATASET_PREFIX)].rstrip("-")
    return f"{KAGGLE_DATASET_PREFIX}{slug}"


def list_kaggle_models() -> list[dict[str, Any]]:
    """List all Kaggle Datasets owned by the user with the endpoint- prefix.

    Returns a list of dicts with keys: ref, title, size, status.
    Returns empty list on any failure.
    """
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "list", "--mine", "--csv"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            console.dim(
                "Kaggle CLI not authenticated or unavailable. "
                "Run: kaggle datasets list --mine"
            )
            return []
        reader = csv.DictReader(io.StringIO(result.stdout))
        datasets: list[dict[str, Any]] = []
        for row in reader:
            ref = (row.get("ref") or "").strip()
            title = (row.get("title") or "").strip()
            last_part = ref.split("/")[-1] if "/" in ref else ref
            slug_matches = last_part.startswith(
                KAGGLE_DATASET_PREFIX
            ) or title.startswith(KAGGLE_DATASET_PREFIX)
            is_excluded = last_part in _EXCLUDED_DATASET_SLUGS
            if slug_matches and not is_excluded:
                is_private = (row.get("isPrivate") or "False").strip().lower() == "true"
                if is_private:
                    continue
                size_raw = (row.get("size") or "0").strip()
                if size_raw in ("", "0", "0 GB", "0GB"):
                    size_display = "N/A"
                elif size_raw.isdigit():
                    size_gb = int(size_raw) / (1024**3)
                    size_display = f"{size_gb:.2f} GB"
                else:
                    size_display = size_raw
                datasets.append(
                    {
                        "ref": ref,
                        "title": title or ref,
                        "size": size_display,
                        "status": (row.get("status") or "available").strip(),
                    }
                )
        return datasets
    except FileNotFoundError:
        console.dim("Kaggle CLI not found. Install: pip install kaggle")
        return []
    except Exception:
        return []


def list_community_models(username: str) -> list[dict[str, Any]]:
    """List public Kaggle Datasets with the endpoint- prefix owned by *username*.

    Uses the Kaggle API directly (no CLI flag for other users' datasets).

    Returns a list of dicts with keys: ref, title, size, status.
    Returns empty list on any failure.
    """
    from requests.exceptions import RequestException

    token = os.environ.get("KAGGLE_API_TOKEN", "")
    if not token:
        kj = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.exists(kj):
            try:
                with open(kj) as f:
                    token = json.load(f).get("key", "")
            except Exception:
                pass
    if not token:
        console.dim("Kaggle token not found for listing community models.")
        return []
    try:
        r = requests.get(
            "https://www.kaggle.com/api/v1/datasets/list",
            params={"user": username},
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        datasets: list[dict[str, Any]] = []
        for ds in data if isinstance(data, list) else data.get("datasets", []):
            ref = (ds.get("ref", "") or "").strip()
            title = (ds.get("title", "") or "").strip()
            last_part = ref.split("/")[-1] if "/" in ref else ref
            slug_matches = last_part.startswith(
                KAGGLE_DATASET_PREFIX
            ) or title.startswith(KAGGLE_DATASET_PREFIX)
            is_excluded = last_part in _EXCLUDED_DATASET_SLUGS
            if slug_matches and not is_excluded:
                size_bytes = ds.get("totalBytes") or ds.get("totalBytesNullable") or 0
                if size_bytes:
                    size_gb = size_bytes / (1024**3)
                    size_display = f"{size_gb:.2f} GB"
                else:
                    size_display = "N/A"
                is_private = ds.get("isPrivate", True)
                if is_private:
                    continue
                datasets.append(
                    {
                        "ref": ref,
                        "title": title or ref,
                        "size": size_display,
                        "status": "public",
                    }
                )
        return datasets
    except RequestException as e:
        console.dim(f"Failed to fetch community models: {e}")
        return []


def delete_kaggle_dataset(dataset_ref: str) -> bool:
    """Delete a Kaggle Dataset by ref (e.g. 'username/dataset-name')."""
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "delete", dataset_ref, "-y"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            console.ok(f"Deleted Kaggle Dataset: {dataset_ref}")
            return True
        err = result.stderr.strip()
        console.err(f"Failed to delete {dataset_ref}: {err or 'unknown error'}")
        return False
    except Exception as e:
        console.err(f"Error deleting dataset: {e}")
        return False


def get_kaggle_username() -> str | None:
    """Get the current Kaggle username from the local kaggle.json."""
    try:
        kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.exists(kaggle_json):
            with open(kaggle_json) as f:
                data = json.load(f)
            return data.get("username") or None
    except Exception:
        pass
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
                if "username" in line.lower():
                    parts = line.split(":")
                    if len(parts) >= 2:
                        return parts[-1].strip()
    except Exception:
        pass
    return None
