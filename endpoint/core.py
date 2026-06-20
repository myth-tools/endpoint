# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""Core utilities: console, config, auth, signals, VPS client."""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import requests
import yaml

# ─── Console ──────────────────────────────────────────────────────

try:
    from rich import box
    from rich.console import Console as _RichConsole
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class Console:
    def __init__(self) -> None:
        self._rich: Any = None
        self._rich_err: Any = None
        if RICH_AVAILABLE:
            self._rich = _RichConsole()
            self._rich_err = _RichConsole(stderr=True)

    def info(self, text: str) -> None:
        if self._rich:
            self._rich.print(f"  [cyan]\u25c6[/] {text}")
        else:
            print(f"  \033[36m\u25c6\033[0m {text}")

    def ok(self, text: str) -> None:
        if self._rich:
            self._rich.print(f"  [green]\u2713[/] {text}")
        else:
            print(f"  \033[32m\u2713\033[0m {text}")

    def warn(self, text: str) -> None:
        if self._rich_err:
            self._rich_err.print(f"  [yellow]\u26a0[/] {text}")
        else:
            print(f"  \033[33m\u26a0\033[0m {text}", file=sys.stderr)

    def err(self, text: str) -> NoReturn:
        if self._rich_err:
            self._rich_err.print(f"  [red]\u2717[/] {text}")
        else:
            print(f"  \033[31m\u2717\033[0m {text}", file=sys.stderr)
        sys.exit(1)

    def header(self, text: str) -> None:
        if self._rich:
            self._rich.print(
                f"\n[bold blue]\u2501\u2501\u2501 {text} \u2501\u2501\u2501[/]"
            )
        else:
            print(f"\n\033[1;34m\u2501\u2501\u2501 {text} \u2501\u2501\u2501\033[0m")

    def dim(self, text: str) -> None:
        if self._rich:
            self._rich.print(f"  [dim]{text}[/]")
        else:
            print(f"  \033[2m{text}\033[0m")

    def print(self, text: str = "", style: str | None = None, **kwargs: Any) -> None:
        if self._rich and style:
            self._rich.print(f"[{style}]{text}[/]", **kwargs)
        elif self._rich:
            self._rich.print(text, **kwargs)
        else:
            print(text)

    def table(self, headers: list[str], rows: list[list[str]], title: str = "") -> None:
        if self._rich:
            t = Table(title=title, box=box.SIMPLE, header_style="bold cyan")
            for h in headers:
                t.add_column(h)
            for row in rows:
                t.add_row(*row)
            self._rich.print(t)
        else:
            if title:
                print(f"\n  {title}")
            col_widths = [
                max(len(h), max((len(r[i]) for r in rows), default=0))
                for i, h in enumerate(headers)
            ]
            sep = "  " + " | ".join(
                h.ljust(w) for h, w in zip(headers, col_widths, strict=True)
            )
            print(sep)
            print("  " + "-" * len(sep))
            for row in rows:
                print(
                    "  "
                    + " | ".join(
                        c.ljust(w) for c, w in zip(row, col_widths, strict=True)
                    )
                )

    def panel(self, text: str, title: str = "", border_style: str = "blue") -> None:
        if self._rich:
            self._rich.print(Panel(text, title=title, border_style=border_style))
        else:
            if title:
                print(f"\n--- {title} ---")
            print(f"  {text}")

    def spinner(self) -> Any:
        if self._rich:
            return Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                transient=True,
            )
        return _NullSpinner()


class _NullSpinner:
    def __enter__(self) -> "_NullSpinner":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def add_task(self, description: str, **kwargs: Any) -> int:
        return 0

    def update(self, task_id: int, description: str = "", **kwargs: Any) -> None:
        pass

    def remove_task(self, task_id: int) -> None:
        pass


console: Console = Console()

# ─── Endpoint Cache ──────────────────────────────────────────────────
# Tunnel URL is cached so `endpoint base-url` / `endpoint status` work
# instantly without a network call. Cleared on `endpoint stop`.
# Uses a private directory (mode 0o700) to prevent /tmp world-readable leaks.

_CACHE_DIR = Path(tempfile.gettempdir()) / ".endpoint_cache_dir"


def _ensure_cache_dir() -> Path:
    """Create and return the private cache directory with restricted permissions."""
    try:
        _CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    except Exception:
        pass
    return _CACHE_DIR


ENDPOINT_CACHE = _CACHE_DIR / "tunnel"
APIKEY_CACHE = _CACHE_DIR / "apikey"


def _cache_write(path: Path, data: str) -> None:
    try:
        _ensure_cache_dir()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data.strip())
        tmp.replace(path)
    except Exception as e:
        print(f"Warning: failed to write cache {path.name}: {e}", file=sys.stderr)


def _cache_read(path: Path) -> str | None:
    try:
        if path.exists():
            return path.read_text().strip() or None
    except Exception:
        pass
    return None


def save_cached_endpoint(url: str) -> None:
    _cache_write(ENDPOINT_CACHE, url)


def load_cached_endpoint() -> str | None:
    return _cache_read(ENDPOINT_CACHE)


def save_cached_apikey(api_key: str) -> None:
    _cache_write(APIKEY_CACHE, api_key)


def load_cached_apikey() -> str | None:
    return _cache_read(APIKEY_CACHE)


def clear_cached_apikey() -> None:
    try:
        APIKEY_CACHE.unlink(missing_ok=True)
    except Exception:
        pass


def register_tunnel_with_proxy(
    register_url: str, tunnel_url: str, api_key: str
) -> tuple[bool, str]:
    for attempt in range(3):
        try:
            r = requests.post(
                register_url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"tunnel_url": tunnel_url},
                timeout=10,
            )
            if r.status_code == 200:
                return True, "Registered"
            try:
                detail = r.json().get("error", {}).get("message", r.text)
            except Exception:
                detail = r.text[:200]
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            return False, f"Proxy returned {r.status_code}: {detail}"
        except requests.RequestException as e:
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            return False, f"Proxy unreachable: {e}"
    return False, "Registration failed after 3 attempts"


def unregister_tunnel_from_proxy(unregister_url: str, api_key: str) -> bool:
    for attempt in range(2):
        try:
            r = requests.post(
                unregister_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10,
            )
            if r.status_code == 200:
                return True
            if attempt < 1:
                time.sleep(1)
        except requests.RequestException:
            if attempt < 1:
                time.sleep(1)
    return False


def _parse_health_response(body: Any, health_url: str) -> tuple[bool, str]:
    """Validate health JSON response, return (healthy, detail)."""
    if not isinstance(body, dict):
        return False, "Non-JSON response"
    if body.get("status") != "ok":
        return False, f"Worker unhealthy: status={body.get('status', 'unknown')}"
    if not body.get("kv_bound", False):
        return False, "KV namespace not bound — run 'uv run cloudflare-deploy' to fix"
    workers_url = body.get("proxy", "") or health_url
    reg_count = body.get("registered_tunnels", "?")
    return True, f"{workers_url} | KV bound | {reg_count} tunnel(s) registered"


def check_proxy_health(proxy_url: str, timeout: int = 10) -> tuple[bool, str]:
    """Check whether the Cloudflare Worker proxy is operational.

    Calls GET <proxy_url>/__health and verifies:
      - status == "ok"
      - kv_bound == true  (KV namespace is wired)

    Detects Cloudflare Bot Fight Mode / WAF blocks (403 HTML pages)
    and returns a human-readable warning.

    Retries once on transient network errors (ConnectionError, Timeout).
    Returns (healthy, detail_message).
    """
    health_url = proxy_url.rstrip("/") + "/__health"
    last_error: str | None = None
    for attempt in range(2):
        try:
            r = requests.get(health_url, timeout=timeout)
        except requests.ConnectionError:
            last_error = f"Connection refused — proxy unreachable at {proxy_url}"
            if attempt == 0:
                time.sleep(1)
            continue
        except requests.Timeout:
            last_error = f"Timed out after {timeout}s — {proxy_url}/__health"
            if attempt == 0:
                time.sleep(1)
            continue
        except requests.RequestException as e:
            last_error = f"Health check failed: {e}"
            if attempt == 0:
                time.sleep(1)
            continue

        if r.status_code == 403:
            return False, (
                "Cloudflare is blocking the proxy — check Bot Fight Mode & WAF "
                "in the Cloudflare dashboard, or use the tunnel URL directly "
                "(see: endpoint base-url)"
            )
        if r.status_code != 200:
            return False, f"HTTP {r.status_code} from {health_url}"

        try:
            return _parse_health_response(r.json(), health_url)
        except (json.JSONDecodeError, KeyError) as e:
            return False, f"Invalid health response: {e}"

    return False, last_error or "Health check failed after retry"


def clear_cached_endpoint() -> None:
    try:
        ENDPOINT_CACHE.unlink(missing_ok=True)
    except Exception:
        pass


def display_endpoint(config: Any, tunnel_url: str | None = None) -> None:
    """Show the endpoint URL prominently after a successful boot."""
    url = config.display_url if hasattr(config, "display_url") else str(config)
    apikey = load_cached_apikey()
    if apikey:
        quick_test = (
            f"[dim]Quick test:[/]\n"
            f"[dim]  curl -H 'Authorization: Bearer {apikey}' {url}/models[/]"
        )
    else:
        quick_test = (
            f"[dim]Quick test:[/]\n"
            f"[dim]  Run 'endpoint register' to get your API key, then:[/]\n"
            f"[dim]  curl -H 'Authorization: Bearer <key>' {url}/models[/]"
        )
    tunnel_hint = ""
    if hasattr(config, "proxy_enabled") and config.proxy_enabled:
        tunnel = tunnel_url or resolve_tunnel_url(config)
        if tunnel:
            tunnel_hint = (
                f"\n[yellow]Cloudflare blocking?[/] Use direct tunnel as the API Endpoint:\n"
                f"[dim]  {tunnel.rstrip('/')}/v1[/]"
            )
    if RICH_AVAILABLE:
        console._rich.print()
        console._rich.print(
            Panel(
                f"[bold green]\u2713 Endpoint is online![/]\n\n"
                f"[bold]API Endpoint:[/]  [cyan]{url}[/]"
                f"{tunnel_hint}\n\n"
                f"{quick_test}\n\n"
                f"[dim]Commands:[/]\n"
                f"[dim]  endpoint base-url              Show URL anytime[/]\n"
                f"[dim]  endpoint provider-config       Show provider identity + API key[/]\n"
                f"[dim]  endpoint models                List loaded models[/]\n"
                f"[dim]  endpoint logs                  Stream engine logs[/]\n"
                f"[dim]  endpoint stop                  Terminate VPS[/]",
                border_style="green",
            )
        )
        console._rich.print()
    else:
        console.print()
        console.print("=" * 60)
        console.print("  \033[32mEndpoint is online!\033[0m")
        console.print()
        console.print(f"  API Endpoint:  {url}")
        if tunnel_hint:
            tunnel_text = (
                tunnel_hint.replace("[yellow]", "")
                .replace("[/]", "")
                .replace("[dim]", "")
            )
            console.print(f"  {tunnel_text}")
        console.print()
        console.print("  Quick test:")
        if apikey:
            console.print(f"    curl -H 'Authorization: Bearer {apikey}' {url}/models")
        else:
            console.print("    Run 'endpoint register' to get your API key, then:")
            console.print(f"    curl -H 'Authorization: Bearer <key>' {url}/models")
        console.print()
        console.print("  Commands:")
        console.print("    endpoint base-url              Show URL anytime")
        console.print("    endpoint provider-config  Show provider identity + API key")
        console.print("    endpoint models                List loaded models")
        console.print("    endpoint logs                  Stream engine logs")
        console.print("    endpoint stop                  Terminate VPS")
        console.print("=" * 60)
        console.print()


# ─── Config ────────────────────────────────────────────────────────

_script_path = Path(__file__).resolve()
PACKAGE_ROOT = _script_path.parent
REPO_ROOT = PACKAGE_ROOT.parent

CONFIG_PATHS = [
    Path.home() / ".config" / "endpoint" / "endpoint-config.yaml",
    REPO_ROOT / "endpoint-config.yaml",
    PACKAGE_ROOT / "data" / "endpoint-config.yaml",
]


def find_config() -> Path:
    for p in CONFIG_PATHS:
        if p.exists():
            return p
    return CONFIG_PATHS[-1]


class Config:
    def __init__(self, path: Path | None = None) -> None:
        if path:
            self._path = path
        else:
            self._path = find_config()
        self._data: dict[str, Any] = {}
        self._load()
        # Redirect write target to user config so we never overwrite the
        # bundled default shipped in site-packages.
        if not path and self._path == CONFIG_PATHS[-1]:
            self._path = CONFIG_PATHS[0]

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for k, v in override.items():
            if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = Config._deep_merge(merged[k], v)
            else:
                merged[k] = v
        return merged

    @staticmethod
    def _load_defaults() -> dict[str, Any]:
        for p in (CONFIG_PATHS[1], CONFIG_PATHS[2]):
            if p.exists():
                try:
                    with open(p, encoding="utf-8") as f:
                        return yaml.safe_load(f) or {}
                except Exception:
                    pass
        return {}

    def _load(self) -> None:
        try:
            with open(self._path, encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            self._data = {}
        except Exception as e:
            print(f"Error loading config: {e}", file=sys.stderr)
            self._data = {}
        # Deep-merge repo-root defaults so missing keys (e.g. engine.version)
        # are always present in user-level partial configs.
        defaults = self._load_defaults()
        self._data = self._deep_merge(defaults, self._data)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def kaggle_username(self) -> str:
        return self._get(["identity", "kaggle_username"], "")  # type: ignore[no-any-return]

    @kaggle_username.setter
    def kaggle_username(self, value: str) -> None:
        self._set(["identity", "kaggle_username"], value)

    @property
    def kernel_slug(self) -> str:
        return self._get(["identity", "kernel_slug"], "endpoint-engine")  # type: ignore[no-any-return]

    @property
    def api_key(self) -> str:
        return self._get(["identity", "api_key"], "")  # type: ignore[no-any-return]

    @api_key.setter
    def api_key(self, value: str) -> None:
        self._set(["identity", "api_key"], value)

    @property
    def hf_token(self) -> str:
        return self._get(["huggingface", "token"], "")  # type: ignore[no-any-return]

    @hf_token.setter
    def hf_token(self, value: str) -> None:
        self._set(["huggingface", "token"], value)

    @property
    def topic_prefix(self) -> str:
        return self._get(["signal", "topic_prefix"], "endpoint")  # type: ignore[no-any-return]

    @property
    def engine_port(self) -> int:
        return int(self._get(["engine", "engine_port"], "5003"))

    @property
    def llm_port(self) -> int:
        return int(self._get(["llm", "port"], "8080"))

    @property
    def version(self) -> str:
        return self._get(["engine", "version"], "0.1.2")  # type: ignore[no-any-return]

    @property
    def accelerator(self) -> str:
        return self._get(["engine", "accelerator"], "cpu")  # type: ignore[no-any-return]

    @property
    def accelerator_label(self) -> str:
        return KAGGLE_ACCELERATOR_LABEL_MAP.get(self.accelerator, "CPU")

    @property
    def kaggle_accelerator_id(self) -> str | None:
        return KAGGLE_ACCELERATOR_MAP.get(self.accelerator)

    @property
    def engine_dataset_ref(self) -> str:
        return self._get(["engine", "engine_dataset_ref"], "")  # type: ignore[no-any-return]

    @property
    def kernel_id(self) -> str:
        return f"{self.kaggle_username}/{self.kernel_slug}"

    @property
    def signal_topic(self) -> str:
        suffix = hashlib.sha256(self.kaggle_username.encode()).hexdigest()[:12]
        return f"{self.topic_prefix}-{suffix}"

    @property
    def control_topic(self) -> str:
        return f"{self.signal_topic}-control"

    @property
    def proxy_enabled(self) -> bool:
        return bool(self._get(["proxy", "enabled"], True))

    @property
    def proxy_url(self) -> str:
        val = self._get(["proxy", "url"], "")
        return val.rstrip("/") if val else ""

    @property
    def display_url(self) -> str:
        """OpenAI-compatible base URL (with /v1) for user-facing display."""
        if self.proxy_enabled:
            val = self._get(["proxy", "base_url"], "")
            if val:
                return str(val.rstrip("/"))
            if self.proxy_url:
                return self.proxy_url + "/v1"
        return self.endpoint_url

    @property
    def register_url(self) -> str:
        val = self._get(["proxy", "register_url"], "")
        return val.rstrip("/") if val else ""

    @property
    def unregister_url(self) -> str:
        val = self._get(["proxy", "unregister_url"], "")
        return val.rstrip("/") if val else ""

    @property
    def endpoint_url(self) -> str:
        if self.proxy_enabled and self.proxy_url:
            return self.proxy_url
        cached = load_cached_endpoint()
        if cached:
            return cached
        return ""

    @property
    def models_list(self) -> list[dict[str, Any]]:
        return self._data.get("models", [])  # type: ignore[no-any-return]

    @property
    def default_model(self) -> str:
        return self._get(["default_model"], "")  # type: ignore[no-any-return]

    @property
    def default_model_index(self) -> int:
        return int(self._get(["default_model_index"], 0))

    def get_model_by_index(self, idx: int) -> dict[str, Any] | None:
        models = self.models_list
        if 0 <= idx < len(models):
            return models[idx]
        return None

    _SENTINEL = object()

    def _get(self, keys: list[str], default: Any = None) -> Any:
        d: Any = self._data
        for k in keys:
            if isinstance(d, dict):
                d = d.get(k, self._SENTINEL)
                if d is self._SENTINEL:
                    return default
            else:
                return default
        return d

    def _set(self, keys: list[str], value: Any) -> None:
        d = self._data
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    def write(self, data: dict[str, Any] | None = None) -> None:
        if data is not None:
            self._data = data
        # Merge in repo-root defaults so the on-disk YAML is always
        # self-contained — critical for subprocesses that read it directly
        # (e.g. master_build_notebook.py) without going through Config.
        merged = self._deep_merge(self._load_defaults(), self._data)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.dump(merged, f, default_flow_style=False, allow_unicode=True)
        tmp.replace(self._path)


# ─── Auth ──────────────────────────────────────────────────────────


def get_kaggle_token() -> str | None:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return token
    try:
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.exists():
            data = json.loads(kaggle_json.read_text())
            return data.get("key") or None
    except Exception:
        pass
    return None


MAX_MODEL_SIZE_GB = 99
MAX_PARAMS_B_CPU = 20
MAX_PARAMS_B_GPU = 70  # T4 x2
MAX_PARAMS_B_GPU_P100 = 40
MAX_PARAMS_B_TPU = 100
MAX_MODEL_PARAMS_B = MAX_PARAMS_B_CPU  # default (CPU)

KAGGLE_ACCELERATOR_MAP: dict[str, str] = {
    "gpu_t4": "NvidiaTeslaT4",
    "gpu_p100": "NvidiaTeslaP100",
    "tpu": "TpuV5E8",
}

KAGGLE_ACCELERATOR_LABEL_MAP: dict[str, str] = {
    "cpu": "CPU",
    "gpu_t4": "GPU T4 x2",
    "gpu_p100": "GPU P100",
    "tpu": "TPU v5e-8",
}

# Kaggle weekly quota (informational)
KAGGLE_QUOTA_HOURS: dict[str, int] = {
    "gpu": 30,
    "tpu": 20,
}

# ngl (GPU layers) defaults per accelerator — 0 = CPU-only, 999 = all layers
NGL_DEFAULTS: dict[str, int] = {
    "cpu": 0,
    "gpu_t4": 999,
    "gpu_p100": 999,
    "tpu": 0,
}

# Tensor-split for multi-GPU: comma-separated fractions per device
TENSOR_SPLIT_DEFAULTS: dict[str, str] = {
    "gpu_t4": "1,1",
}


def _parse_params_b(name: str) -> float | None:
    m = re.search(r"(?<![a-z])(\d+(?:\.\d+)?)[bB]\b", name)
    if m:
        val = float(m.group(1))
        if val >= 3:
            return val
    return None


def validate_model(
    name: str,
    size_gb: float | None = None,
    accelerator: str = "cpu",
) -> str | None:
    errors: list[str] = []
    if size_gb is not None and size_gb > MAX_MODEL_SIZE_GB:
        errors.append(f"{size_gb} GB exceeds {MAX_MODEL_SIZE_GB} GB limit")
    max_params = {
        "cpu": MAX_PARAMS_B_CPU,
        "gpu_t4": MAX_PARAMS_B_GPU,
        "gpu_p100": MAX_PARAMS_B_GPU_P100,
        "tpu": MAX_PARAMS_B_TPU,
    }.get(accelerator, MAX_PARAMS_B_CPU)
    params_b = _parse_params_b(name)
    if params_b is not None and params_b > max_params:
        errors.append(
            f"{int(params_b)}B parameters exceeds {max_params}B limit "
            f"for {accelerator.upper()} mode"
        )
    return "; ".join(errors) if errors else None


def validate_models_list(
    models: list[dict[str, Any]],
    accelerator: str = "cpu",
) -> list[str]:
    errors: list[str] = []
    for i, m in enumerate(models):
        err = validate_model(
            name=m.get("name", m.get("hf_repo", "")),
            size_gb=m.get("size_gb"),
            accelerator=accelerator,
        )
        if err:
            label = m.get("name", m.get("hf_repo", f"model #{i}"))
            errors.append(f"{label}: {err}")
    return errors


def resolve_kaggle_username(token: str) -> str | None:
    # X-Kaggle-Authorization is the canonical auth header for Kaggle API
    for header, value in [
        ("X-Kaggle-Authorization", f"Bearer {token}"),
        ("Authorization", f"Bearer {token}"),
    ]:
        try:
            r = requests.get(
                "https://www.kaggle.com/api/v1/account",
                headers={header: value},
                timeout=10,
            )
            r.raise_for_status()
            username = r.json().get("userName")
            if username:
                return username  # type: ignore[no-any-return]
        except Exception:
            continue
    if env_user := os.environ.get("KAGGLE_USERNAME"):
        return env_user
    try:
        with open(Path.home() / ".kaggle" / "kaggle.json", encoding="utf-8") as f:
            return json.load(f).get("username")  # type: ignore[no-any-return]
    except Exception:
        pass
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from kaggle.api.kaggle_api_extended import KaggleApi; "
                "api = KaggleApi(); api.authenticate(); "
                "print(api.get_config_value('username'))",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            username = result.stdout.strip()
            if username:
                return username
    except Exception:
        pass
    return None


_CLI_CHECK_PATH = Path(tempfile.gettempdir()) / ".endpoint_checked"
_CLI_CHECK_TTL = 3600


def require_kaggle_cli() -> None:
    if _CLI_CHECK_PATH.exists():
        age = time.time() - _CLI_CHECK_PATH.stat().st_mtime
        if age < _CLI_CHECK_TTL:
            return
    if not _find_kaggle():
        print("Kaggle CLI not found. Install: pip install kaggle", file=sys.stderr)
        sys.exit(1)
    token = get_kaggle_token()
    if not token:
        _print_auth_help("missing")
        sys.exit(1)
    result = subprocess.run(
        ["kaggle", "kernels", "list", "--page-size", "1"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0:
        stderr_lower = result.stderr.lower()
        if any(
            w in stderr_lower
            for w in (
                "unauthorized",
                "forbidden",
                "401",
                "403",
                "invalid token",
                "not authenticated",
                "access denied",
            )
        ):
            _print_auth_help("invalid")
            sys.exit(1)
    _CLI_CHECK_PATH.write_text("1")


def _find_kaggle() -> bool:
    try:
        subprocess.run(
            ["kaggle", "--version"], capture_output=True, timeout=5, check=False
        )
        return True
    except Exception:
        return False


def _print_auth_help(reason: str) -> None:
    print(file=sys.stderr)
    print(
        "  \033[33m\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\033[0m",
        file=sys.stderr,
    )
    if reason == "invalid":
        print(
            "  \033[31mYour Kaggle API token was found but is not working.\033[0m",
            file=sys.stderr,
        )
        print(
            "  \033[2mIt may be expired, revoked, or incorrect.\033[0m",
            file=sys.stderr,
        )
    else:
        print("  \033[31mKaggle API token not found.\033[0m", file=sys.stderr)
    print(file=sys.stderr)
    print("  \033[1mTo get your API token:\033[0m", file=sys.stderr)
    print("  1. Go to \033[36mhttps://kaggle.com/settings/api\033[0m", file=sys.stderr)
    print('  2. Click \033[1m"Generate New Token"\033[0m', file=sys.stderr)
    print(
        "  3. Copy the token string \033[2m(starts with KGAT_...)\033[0m",
        file=sys.stderr,
    )
    print(file=sys.stderr)
    print("  \033[1mTo set it permanently:\033[0m", file=sys.stderr)
    print(file=sys.stderr)
    print("  \033[36mAdd to your shell profile:\033[0m", file=sys.stderr)
    print(
        "    \033[2mecho 'export KAGGLE_API_TOKEN=\"your_token_here\"' >> ~/.bashrc\033[0m",
        file=sys.stderr,
    )
    print("    \033[2msource ~/.bashrc\033[0m", file=sys.stderr)
    print(file=sys.stderr)
    print("  \033[36mOr for zsh:\033[0m", file=sys.stderr)
    print(
        "    \033[2mecho 'export KAGGLE_API_TOKEN=\"your_token_here\"' >> ~/.zshrc\033[0m",
        file=sys.stderr,
    )
    print("    \033[2msource ~/.zshrc\033[0m", file=sys.stderr)
    print(file=sys.stderr)
    print("  \033[1mTo verify:\033[0m", file=sys.stderr)
    print("    \033[2mkaggle kernels list --page-size 1\033[0m", file=sys.stderr)
    print(file=sys.stderr)
    if reason == "invalid":
        print(
            "  \033[1mYour existing token may be expired. Generate a new one at:\033[0m",
            file=sys.stderr,
        )
        print("  \033[36mhttps://kaggle.com/settings/api\033[0m", file=sys.stderr)
    print(
        "  \033[33m\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
        "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\033[0m",
        file=sys.stderr,
    )


# ─── Signals (ntfy.sh) ───────────────────────────────────────────


def get_tunnel_url(config: Config, poll: bool = False) -> str | None:
    url = f"https://ntfy.sh/{config.signal_topic}/raw"
    params = {"since": "1h"}
    if poll:
        params["poll"] = "1"
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        for line in reversed(r.text.strip().split("\n")):
            if not line or line.startswith("STATUS:"):
                continue
            if len(line) < 8:
                continue
            try:
                if (decoded := base64.b64decode(line).decode()).startswith("WS:"):
                    return decoded[3:]
            except Exception:
                continue
    except Exception as e:
        console.dim(f"Tunnel URL fallback (ntfy.sh): {e}")
    return None


def stream_signals(
    config: Config, timeout: int = 600, since: str = "1h"
) -> Iterator[str]:
    """Long-poll ntfy.sh for signals, yielding as they arrive.

    Exits after *read_timeout* seconds without data so the caller can
    check kernel status and re-call.  Connection-level errors retry up to
    3 times before giving up.
    """
    url = f"https://ntfy.sh/{config.signal_topic}/raw"
    retry_delay = 2
    retries = 0
    read_timeout = min(timeout, 120)
    while retries < 3:
        try:
            r = requests.get(
                url,
                params={"since": since},
                stream=True,
                timeout=(30, read_timeout),
            )
            r.raise_for_status()
            retries = 0
            retry_delay = 2
            start_time = time.time()
            for line in r.iter_lines(decode_unicode=True):
                # Enforce timeout manually: keepalives can prevent a socket-level timeout
                if time.time() - start_time >= read_timeout:
                    return

                if not line:
                    continue

                # Reset timer on real data
                start_time = time.time()

                if line.startswith("STATUS:"):
                    yield re.sub(r"^\s*\[[^\]]*\]\s*", "", line[len("STATUS:") :])
                elif line.startswith("KILL:"):
                    yield "KILL SIGNAL RECEIVED"
                else:
                    try:
                        decoded = base64.b64decode(line).decode()
                        if decoded.startswith("WS:"):
                            yield f"TUNNEL: {decoded[3:]}"
                    except Exception:
                        yield line
            return
        except requests.exceptions.ConnectionError as e:
            # requests raises ConnectionError for urllib3 ReadTimeoutError during iter_lines
            if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                return
            retries += 1
            if retries >= 3:
                return
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)
        except requests.exceptions.Timeout:
            # No new data within read_timeout — return so caller can
            # check kernel status and re-call with an updated since.
            return
        except requests.exceptions.RequestException:
            retries += 1
            if retries >= 3:
                return
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)


def send_kill_signal(config: Config) -> None:
    try:
        requests.post(
            f"https://ntfy.sh/{config.control_topic}",
            data=f"KILL:{int(time.time())}".encode(),
            timeout=30,
        )
    except Exception as e:
        print(f"Warning: failed to send kill signal: {e}", file=sys.stderr)


def get_kernel_status(config: Config) -> str:
    try:
        token = get_kaggle_token()
        if not token:
            return "offline"
        owner, slug = config.kernel_id.split("/", 1)
        resp = requests.post(
            "https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus",
            json={"userName": owner, "kernelSlug": slug},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        if resp.status_code == 200:
            raw = resp.json().get("status", "")
            for status_word in ("running", "queued", "pending", "complete", "error"):
                if status_word in raw.lower():
                    return status_word
    except Exception as e:
        print(f"Warning: kernel status check failed: {e}", file=sys.stderr)
    return "offline"


def get_kernel_errors(kernel_id: str) -> list[dict[str, str]]:
    temp_dir = Path(tempfile.mkdtemp(prefix="endpoint-kernel-log-"))
    try:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True)
        result = subprocess.run(
            ["kaggle", "kernels", "pull", kernel_id, "-p", str(temp_dir)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            return [
                {
                    "cell": "?",
                    "text": result.stderr.strip()
                    or result.stdout.strip()
                    or "Kaggle pull failed",
                }
            ]
        nb_files = list(temp_dir.glob("*.ipynb"))
        if not nb_files:
            return [{"cell": "?", "text": "No notebook in kernel output"}]
        with open(nb_files[0], encoding="utf-8") as f:
            nb = json.load(f)
        errors: list[dict[str, str]] = []
        for i, cell in enumerate(nb.get("cells", [])):
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    traceback = "\n".join(output.get("traceback", []))
                    errors.append({"cell": str(i), "text": traceback})
                elif output.get("output_type") == "stream":
                    text = "".join(output.get("text", []))
                    if (
                        "error" in text.lower()
                        or "traceback" in text.lower()
                        or "exception" in text.lower()
                    ):
                        errors.append({"cell": str(i), "text": text})
        if not errors:
            errors.append(
                {
                    "cell": "?",
                    "text": "Kernel failed but no errors found in notebook output.",
                }
            )
        return errors
    except Exception as e:
        return [{"cell": "?", "text": f"Failed to fetch kernel logs: {e}"}]
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def resolve_tunnel_url(config: Config) -> str | None:
    return load_cached_endpoint() or get_tunnel_url(config)


def resolve_vps_url(config: Config) -> str | None:
    """Best URL to reach the VPS: proxy first, then tunnel (cache or ntfy.sh)."""
    if config.proxy_enabled and config.proxy_url:
        return config.proxy_url
    return resolve_tunnel_url(config)


_CF_URL_PATTERN = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def extract_tunnel_url_from_log(log_path: str) -> str | None:
    try:
        # Only read the last 128KB — cloudflared logs are append-only,
        # and the tunnel URL is always printed near the end.
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if size > 131_072:
                f.seek(size - 131_072)
                # skip first partial line
                f.readline()
            content = f.read().decode("utf-8", errors="replace")
        urls: list[str] = _CF_URL_PATTERN.findall(content)
        if urls:
            return urls[-1]
    except Exception as e:
        console.dim(f"Tunnel URL from log: {e}")
    return None


# ─── VPS Client ────────────────────────────────────────────────────


class VPSClient:
    def __init__(self, base_url: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._timeout = timeout
        cached = load_cached_apikey()
        if cached:
            self._session.headers.update({"Authorization": f"Bearer {cached}"})

    def close(self) -> None:
        self._session.close()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _get(self, path: str, **kwargs: Any) -> requests.Response:
        return self._session.get(
            self._url(path), timeout=kwargs.pop("timeout", self._timeout), **kwargs
        )

    def _post(self, path: str, **kwargs: Any) -> requests.Response:
        return self._session.post(
            self._url(path), timeout=kwargs.pop("timeout", self._timeout), **kwargs
        )

    def _delete(self, path: str, **kwargs: Any) -> requests.Response:
        return self._session.delete(
            self._url(path), timeout=kwargs.pop("timeout", self._timeout), **kwargs
        )

    def health(self) -> dict[str, Any]:
        r = self._get("/health")
        r.raise_for_status()
        return r.json()  # type: ignore[no-any-return]

    def list_models(self) -> list[dict[str, Any]]:
        r = self._get("/v1/models")
        r.raise_for_status()
        return r.json().get("data", [])  # type: ignore[no-any-return]

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        try:
            r = self._get(f"/v1/models/{model_id}")
            r.raise_for_status()
            return r.json()  # type: ignore[no-any-return]

        except requests.HTTPError:
            return None

    def pull_model(self, model_id: str) -> dict[str, Any]:
        import urllib.parse as _up

        encoded = _up.quote(model_id)
        r = self._post(f"/v1/models/pull?model={encoded}")
        r.raise_for_status()
        return r.json()  # type: ignore[no-any-return]

    def remove_model(self, model_id: str) -> bool:
        import urllib.parse as _up

        encoded = _up.quote(model_id)
        try:
            r = self._delete(f"/v1/models/{encoded}")
            r.raise_for_status()
            return True
        except requests.HTTPError:
            return False

    def get_settings(self) -> dict[str, Any]:
        r = self._get("/v1/settings")
        r.raise_for_status()
        return r.json()  # type: ignore[no-any-return]

    def update_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        r = self._post("/v1/settings", json=settings)
        r.raise_for_status()
        return r.json()  # type: ignore[no-any-return]

    def get_api_key(self) -> str:
        r = self._get("/v1/apikey")
        r.raise_for_status()
        return r.json().get("key", "")  # type: ignore[no-any-return]

    def get_logs(self, lines: int = 100) -> list[str]:
        r = self._get("/v1/logs", params={"lines": min(lines, 1000)})
        r.raise_for_status()
        return r.json().get("logs", [])  # type: ignore[no-any-return]

    def stream_logs(self) -> requests.Response:
        return self._get("/v1/logs/stream", stream=True, timeout=3600)
