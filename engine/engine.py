# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Engine — OpenAI-Compatible LLM Inference Server
"""

import asyncio
import concurrent.futures
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator
from typing import Any

import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from models_config import (
    _SPLIT_SD_ARCHS,
    _fetch_hf_model_type,
    _infer_model_type_from_gguf,
    _read_gguf_architecture,
    ensure_dirs,
    find_model,
    format_chat_prompt,
    get_default_model_path,
    get_engine_args,
    list_models,
    load_settings,
    pull_model,
    pull_video_model,
    remove_model,
    save_settings,
)
from pydantic import BaseModel, Field

# --- Metrics ---
_metrics_lock = threading.Lock()
_request_count: int = 0
_request_errors: int = 0
_total_latency: float = 0.0
_latency_buckets: dict[str, int] = {
    "0.1": 0,
    "0.5": 0,
    "1.0": 0,
    "2.0": 0,
    "5.0": 0,
    "10.0": 0,
    "30.0": 0,
    "+inf": 0,
}

# --- Idle Auto-Termination ---
_IDLE_TIMEOUT = int(os.getenv("LLM_IDLE_TIMEOUT", "3600"))
_last_request_time = time.time()
_last_request_lock = threading.Lock()
_streaming_count: int = 0
_streaming_lock = threading.Lock()


def _touch_last_request() -> None:
    with _last_request_lock:
        global _last_request_time
        _last_request_time = time.time()


def _idle_elapsed() -> float:
    with _last_request_lock:
        return time.time() - _last_request_time


def _inc_streaming() -> None:
    global _streaming_count
    with _streaming_lock:
        _streaming_count += 1


def _dec_streaming() -> None:
    global _streaming_count
    with _streaming_lock:
        _streaming_count = max(0, _streaming_count - 1)


def _has_active_streams() -> bool:
    with _streaming_lock:
        return _streaming_count > 0


sys.dont_write_bytecode = True

# --- Rate Limiting ---
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT", "1").lower() in ("1", "true", "yes")
_rate_store: dict[str, list[float]] = {}
_rate_lock = threading.Lock()
_RATE_LAST_CLEANUP = time.time()


def _check_rate_limit(key: str, max_rps: float = 10.0) -> bool:
    if not RATE_LIMIT_ENABLED:
        return True
    now = time.time()
    with _rate_lock:
        times = _rate_store.get(key, [])
        # Filter out entries older than 1s
        times = [t for t in times if now - t < 1.0]
        if len(times) >= max_rps:
            return False
        times.append(now)
        _rate_store[key] = times
        # Periodic cleanup of stale keys (per-key eviction)
        global _RATE_LAST_CLEANUP
        if now - _RATE_LAST_CLEANUP > 300.0:
            cutoff = now - 1.0
            stale_keys = [
                k for k, v in _rate_store.items() if all(t < cutoff for t in v)
            ]
            for k in stale_keys:
                del _rate_store[k]
            _RATE_LAST_CLEANUP = now
    return True


# --- Native API Cache ---
# llama-server >= b3000 supports /v1/chat/completions natively.
# Detecting it once avoids a 2s HTTP timeout on every request.
_NATIVE_API_AVAILABLE: bool | None = None
_NATIVE_API_LOCK = threading.Lock()


def _try_native_api() -> bool:
    global _NATIVE_API_AVAILABLE
    if _NATIVE_API_AVAILABLE is not None:
        return _NATIVE_API_AVAILABLE
    with _NATIVE_API_LOCK:
        if _NATIVE_API_AVAILABLE is not None:
            return _NATIVE_API_AVAILABLE
        try:
            r = requests.get(
                f"http://127.0.0.1:{LLAMA_SERVER_PORT}/v1/models",
                timeout=2,
            )
            if r.status_code != 200:
                _NATIVE_API_AVAILABLE = False
            else:
                _NATIVE_API_AVAILABLE = True
        except Exception:
            _NATIVE_API_AVAILABLE = False
    return _NATIVE_API_AVAILABLE


# --- Structured Logging ---
_request_id = threading.local()


class CorrelationFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        cid = getattr(_request_id, "value", None)
        record.correlation_id = cid or "-"
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(correlation_id)s] %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("endpoint")
log.addFilter(CorrelationFilter())

SAFE_ROOT = (
    "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.expanduser("~")
)
LOG_DIR = os.path.join(SAFE_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LLAMA_SERVER_BIN = os.path.join(SAFE_ROOT, "llama-server")
LLAMA_SERVER_PORT = int(os.getenv("LLAMA_PORT", "8080"))
SD_SERVER_BIN = os.path.join(SAFE_ROOT, "sd-server")
SD_SERVER_PORT = int(os.getenv("SD_PORT", "8081"))
SIGNAL_TOPIC = os.getenv("LLM_SIGNAL_TOPIC", "")
CONTROL_TOPIC = os.getenv("LLM_CONTROL_TOPIC", "")
SESSION_ID = os.getenv("SESSION_ID", "default")
ENGINE_PORT = int(os.getenv("ENGINE_PORT", "5003"))
START_TIME = time.time()

# --- Hardware Accelerator ---
# One of: "cpu" | "gpu_t4" | "gpu_p100" | "tpu"
# Determines which backend binary/framework is selected at boot.
LLM_ACCELERATOR: str = os.getenv("LLM_ACCELERATOR", "cpu").lower()
_VALID_ACCELERATORS = {"cpu", "gpu_t4", "gpu_p100", "tpu"}
if LLM_ACCELERATOR not in _VALID_ACCELERATORS:
    log.warning(
        "Unknown LLM_ACCELERATOR=%r, falling back to 'cpu'. Valid: %s",
        LLM_ACCELERATOR,
        ", ".join(sorted(_VALID_ACCELERATORS)),
    )
    LLM_ACCELERATOR = "cpu"

SGLANG_PORT = int(os.getenv("SGLANG_PORT", "30000"))

# ---------------------------------------------------------------------------
# Engine routing table — single source of truth for backend selection.
# Maps (LLM_ACCELERATOR, model_type) → backend name.
# None = unsupported combination (request blocked with a clear error).
# ---------------------------------------------------------------------------
_ENGINE_ROUTING: dict[tuple[str, str], str | None] = {
    # ── CPU (Intel Xeon, 2x cores, 32 GB RAM) ─────────────────────────────
    ("cpu", "text"): "llama",
    ("cpu", "embeddings"): "llama",
    ("cpu", "multimodal"): "llama",
    ("cpu", "image"): None,  # blocked — GPU/TPU required
    ("cpu", "video"): None,  # blocked — GPU/TPU required
    ("cpu", "voice"): None,
    ("cpu", "other"): "llama",
    # ── GPU T4 x2 (CUDA — llama-server-cuda / sd-server-cuda) ────────────
    ("gpu_t4", "text"): "llama",
    ("gpu_t4", "embeddings"): "llama",
    ("gpu_t4", "multimodal"): "llama",
    ("gpu_t4", "image"): "sd",
    ("gpu_t4", "video"): "sd",
    ("gpu_t4", "voice"): None,
    ("gpu_t4", "other"): "llama",
    # ── GPU P100 (CUDA — same binaries as T4) ─────────────────────────────
    ("gpu_p100", "text"): "llama",
    ("gpu_p100", "embeddings"): "llama",
    ("gpu_p100", "multimodal"): "llama",
    ("gpu_p100", "image"): "sd",
    ("gpu_p100", "video"): "sd",
    ("gpu_p100", "voice"): None,
    ("gpu_p100", "other"): "llama",
    # ── TPU v3-8 (JAX/XLA — 8 cores, 128 GB HBM) ─────────────────────────
    ("tpu", "text"): "sglang",
    ("tpu", "embeddings"): "sglang",
    ("tpu", "multimodal"): "sglang",
    ("tpu", "image"): "jax_diffusers",
    ("tpu", "video"): "jax_diffusers",
    ("tpu", "voice"): None,
    ("tpu", "other"): "sglang",
}

llama_process: subprocess.Popen | None = None
llama_ready = threading.Event()
sd_process: subprocess.Popen | None = None
sd_ready = threading.Event()
sglang_process: subprocess.Popen | None = None
sglang_ready = threading.Event()

# JAX + Diffusers runs in-process (no subprocess). Thread-safe singleton.
_jax_pipeline: tuple | None = None  # (FlaxPipeline, replicated_params)
_jax_pipeline_ready = threading.Event()
_jax_pipeline_lock = threading.Lock()
_jax_pipeline_model_path: str | None = None

_model_lock = threading.Lock()
current_model_path: str | None = None
_shutdown_requested = threading.Event()


def set_current_model(path: str | None) -> None:
    with _model_lock:
        global current_model_path
        current_model_path = path


def get_current_model() -> str | None:
    with _model_lock:
        return current_model_path


_broadcast_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="bcast"
)
_broadcast_pool_fallback = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="bcast-fb"
)


def _broadcast(msg: str) -> None:
    if not SIGNAL_TOPIC:
        return
    _broadcast_pool.submit(
        lambda: requests.post(
            f"https://ntfy.sh/{SIGNAL_TOPIC}",
            data=f"STATUS: [{SESSION_ID}] {msg}".encode(),
            timeout=30,
        )
    )


def _broadcast_tunnel(url: str) -> None:
    if not SIGNAL_TOPIC:
        return
    import base64

    b64 = base64.b64encode(f"WS:{url}".encode()).decode()
    _broadcast_pool.submit(
        lambda: requests.post(
            f"https://ntfy.sh/{SIGNAL_TOPIC}", data=b64.encode(), timeout=30
        )
    )


# --- llama.cpp ---


def find_llama_server() -> str | None:
    if os.path.exists(LLAMA_SERVER_BIN):
        return LLAMA_SERVER_BIN
    for c in [
        "/usr/local/bin/llama-server",
        "/usr/bin/llama-server",
    ]:
        if os.path.exists(c):
            return c
    return shutil.which("llama-server")


def build_sd_server() -> str | None:
    return find_sd_server()


def find_sd_server() -> str | None:
    if os.path.exists(SD_SERVER_BIN):
        return SD_SERVER_BIN
    for c in [
        "/usr/local/bin/sd-server",
        "/usr/bin/sd-server",
    ]:
        if os.path.exists(c):
            return c
    return shutil.which("sd-server")


def _verify_sd_server_bin(path: str) -> bool:
    try:
        return (
            subprocess.run(
                [path, "--help"], capture_output=True, timeout=10, check=False
            ).returncode
            in (0, 1)  # --help exits 0 or 1 depending on version
        )
    except Exception:
        return False


def _build_sd_server_args(
    server_bin: str, model_path: str, settings: dict[str, Any]
) -> list[str]:
    """Build sd-server CLI arguments for monolithic or split mode."""
    args = [
        server_bin,
        "--listen-ip",
        "127.0.0.1",
        "--listen-port",
        str(SD_SERVER_PORT),
    ]

    model_arch = settings.get("gguf_arch") or ""
    model_type = settings.get("model_type", "")

    vae_path = settings.get("video_vae_path") or settings.get("image_vae_path") or ""
    t5_path = settings.get("video_t5_path") or settings.get("image_t5_path") or ""
    llm_path = settings.get("image_llm_path") or ""

    has_vae = bool(vae_path and os.path.exists(vae_path))
    has_t5 = bool(t5_path and os.path.exists(t5_path))
    has_llm = bool(llm_path and os.path.exists(llm_path))

    use_split = _decide_sd_split_mode(model_arch, model_type, has_vae, has_t5, has_llm)

    if use_split:
        args.extend(["--diffusion-model", model_path])

        if has_vae:
            args.extend(["--vae", vae_path])
        else:
            log.warning(
                "No VAE file for %s — sd-server may fail", model_arch or model_type
            )

        if (
            model_arch in ("flux", "sd3", "sd3.5", "ltx-video", "wan2.1", "wan2.2")
            or model_type == "video"
        ):
            if has_t5:
                args.extend(["--t5xxl", t5_path])
        elif model_arch in ("z-image",):
            if has_llm:
                args.extend(["--llm", llm_path])

        args.append("--diffusion-fa")
        log.info(
            "Split mode arch=%s — VAE=%s T5=%s LLM=%s",
            model_arch or model_type,
            os.path.basename(vae_path) if has_vae else "missing",
            os.path.basename(t5_path) if has_t5 else "none",
            os.path.basename(llm_path) if has_llm else "none",
        )
    else:
        args.extend(["--model", model_path])
        log.info(
            "Monolithic mode arch=%s — %s",
            model_arch or model_type,
            model_path,
        )

    return args


def _decide_sd_split_mode(
    model_arch: str,
    model_type: str,
    has_vae: bool,
    has_t5: bool,
    has_llm: bool,
) -> bool:
    """Decide whether to use split mode for sd-server."""
    monolithic = {"stable_diffusion", "sd", "sdxl"}
    if model_arch in monolithic:
        return False
    if model_arch in _SPLIT_SD_ARCHS:
        return True
    if model_type == "video":
        return True
    if has_vae or has_t5 or has_llm:
        return True
    return False


def start_sd_server() -> bool:
    global sd_process
    sd_process = None
    server_bin = find_sd_server()
    if server_bin and not _verify_sd_server_bin(server_bin):
        log.warning("sd-server binary invalid at %s — rebuilding", server_bin)
        server_bin = None
    if not server_bin:
        server_bin = build_sd_server()
    if not server_bin:
        log.error("sd-server not found")
        return False

    model_path = get_default_model_path()
    if not model_path:
        log.info("No model loaded. Use /v1/models/pull to load one")
        return False

    set_current_model(model_path)

    settings = load_settings()
    model_arch = settings.get("gguf_arch") or ""
    model_type = settings.get("model_type", "")

    # Cross-check settings against actual GGUF file metadata — settings may
    # be wrong when booting from Kaggle-sourced models (notebook builder
    # cannot read GGUF headers at build time).
    if model_path.endswith((".gguf", ".ggml")):
        actual_arch = _read_gguf_architecture(model_path)
        if actual_arch and actual_arch != model_arch:
            log.info(
                "GGUF arch from header: '%s' (settings had '%s')",
                actual_arch,
                model_arch,
            )
            model_arch = actual_arch
        actual_type = _infer_model_type_from_gguf(model_path)
        if actual_type and actual_type != model_type:
            log.info(
                "Model type from GGUF: '%s' (settings had '%s')",
                actual_type,
                model_type,
            )
            model_type = actual_type
            settings["model_type"] = actual_type

    log.info(
        "sd-server: model_arch=%s model_type=%s",
        model_arch,
        model_type,
    )

    if model_arch:
        settings["gguf_arch"] = model_arch

    args = _build_sd_server_args(server_bin, model_path, settings)

    max_attempts = 3
    for attempt in range(max_attempts):
        if attempt > 0:
            log.warning(
                "Restarting sd-server (attempt %d/%d)...",
                attempt + 1,
                max_attempts,
            )
            time.sleep(2)
        log.info("Starting sd-server: %s", os.path.basename(model_path))
        try:
            log_path = os.path.join(LOG_DIR, "sd_server.log")
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n--- START: {time.ctime()} (attempt {attempt + 1}) ---\n")
                sd_process = subprocess.Popen(
                    args,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            for _ in range(300):
                try:
                    r = requests.get(
                        f"http://127.0.0.1:{SD_SERVER_PORT}/sdcpp/v1/capabilities",
                        timeout=2,
                    )
                    if r.status_code == 200:
                        sd_ready.set()
                        log.info("sd-server ready on port %d", SD_SERVER_PORT)
                        _broadcast("MODEL READY")
                        threading.Thread(
                            target=_warmup_backend,
                            args=("sd",),
                            daemon=True,
                            name="warmup-sd",
                        ).start()
                        return True
                except Exception:
                    log.debug("sd-server health check failed, retrying...")

                if sd_process.poll() is not None:
                    log.error("sd-server exited (code %s)", sd_process.returncode)
                    try:
                        with open(log_path, encoding="utf-8") as _lf:
                            _lines = _lf.readlines()[-5:]
                        for _l in _lines:
                            log.error("  %s", _l.rstrip())
                    except Exception:
                        pass
                    break
                time.sleep(1)
            else:
                log.error("sd-server startup timed out")
                sd_process = None
                return False
        except Exception as e:
            log.error("sd-server start failed: %s", e)
            return False
    log.error("sd-server failed after %d attempts", max_attempts)
    sd_process = None
    return False


def stop_sd_server() -> None:
    global sd_process
    if sd_process:
        try:
            sd_process.terminate()
            sd_process.wait(timeout=10)
        except Exception as e:
            log.warning("sd-server terminate failed, trying kill: %s", e)
            try:
                sd_process.kill()
                sd_process.wait(timeout=5)
            except Exception as e2:
                log.warning("sd-server kill also failed: %s", e2)
        sd_process = None
    sd_ready.clear()


def restart_sd_server() -> bool:
    stop_sd_server()
    time.sleep(1)
    return start_sd_server()


def _select_backend_server() -> str | None:
    """Select the inference backend using the _ENGINE_ROUTING table.

    ┌─────────────┬─────────────┬──────────────────────────────┐
    │ Accelerator │ Model Type  │ Backend                      │
    ├─────────────┼─────────────┼──────────────────────────────┤
    │ cpu         │ text/embed  │ llama-server-cpu  (AVX2)     │
    │ cpu         │ image/video │ BLOCKED (GPU/TPU required)   │
    │ gpu_t4/p100 │ text/embed  │ llama-server-cuda            │
    │ gpu_t4/p100 │ image/video │ sd-server-cuda               │
    │ tpu         │ text/embed  │ SGLang-JAX  (8 cores)        │
    │ tpu         │ image/video │ JAX+Diffusers  (in-process)  │
    └─────────────┴─────────────┴──────────────────────────────┘

    Returns one of: ``"llama"``, ``"sd"``, ``"sglang"``,
    ``"jax_diffusers"``, or ``None`` (unsupported/no model).
    """
    model_path = get_default_model_path()
    if not model_path:
        return None

    settings = load_settings()
    mtype = settings.get("model_type", "") or "text"

    # Always cross-check against GGUF header metadata: settings may be wrong
    # when booting from a Kaggle-sourced model (e.g. image model bundled as
    # Kaggle dataset has model_type="text" because the NB builder falls back
    # to the hardcoded models list during HF API lookup).
    if model_path.endswith((".gguf", ".ggml")):
        inferred = _infer_model_type_from_gguf(model_path)
        if inferred and inferred != mtype:
            log.warning(
                "Model type mismatch: settings says '%s' but GGUF header says '%s'. "
                "Using GGUF-inferred type.",
                mtype,
                inferred,
            )
            mtype = inferred
        elif inferred is None:
            _name = os.path.basename(model_path).lower()
            if any(
                kw in _name
                for kw in ("z-image", "flux", "sd3", "sdxl", "stable-diffusion")
            ):
                mtype = "image"
                log.info("Inferred image model from filename: %s", _name)
            elif any(kw in _name for kw in ("ltx-video", "wan2")):
                mtype = "video"
                log.info("Inferred video model from filename: %s", _name)

    backend = _ENGINE_ROUTING.get((LLM_ACCELERATOR, mtype))

    # Graceful fallback: unknown model type → treat as text
    if backend is None and mtype not in ("image", "video", "voice"):
        backend = _ENGINE_ROUTING.get((LLM_ACCELERATOR, "text"))

    if backend is None:
        if mtype in ("image", "video") and LLM_ACCELERATOR == "cpu":
            log.error(
                "Image/video model (%s) requires GPU or TPU. "
                "Set LLM_ACCELERATOR=gpu_t4, gpu_p100, or tpu.",
                mtype,
            )
            _broadcast(
                f"ERROR: {mtype} models require GPU/TPU — "
                "CPU cannot serve image/video generation."
            )
        else:
            log.warning(
                "No backend for accelerator=%r model_type=%r",
                LLM_ACCELERATOR,
                mtype,
            )
    else:
        log.debug(
            "Engine routing: accel=%s type=%s → %s",
            LLM_ACCELERATOR,
            mtype,
            backend,
        )
    return backend


def build_llama_server() -> str | None:
    return find_llama_server()


def _verify_llama_server_bin(path: str) -> bool:
    try:
        return (
            subprocess.run(
                [path, "--version"], capture_output=True, timeout=10, check=False
            ).returncode
            == 0
        )
    except Exception:
        return False


def _free_port(port: int) -> None:
    """Kill any process holding the given TCP port using targeted PID kill.

    Uses ``ss`` (modern equivalent of ``netstat``) to find the owning PID,
    then sends SIGTERM. Avoids the indiscriminate ``fuser -k`` which kills
    ALL processes with open sockets on that port.
    """
    try:
        # Find PID(s) listening on the given port
        result = subprocess.run(
            ["ss", "-tlnp", f"sport = :{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for line in result.stdout.splitlines():
            # ss output: LISTEN 0 128 127.0.0.1:8080 users:(("llama-server",pid=1234,fd=3))
            import re as _re

            match = _re.search(r"pid=(\d+)", line)
            if match:
                pid = int(match.group(1))
                try:
                    os.kill(pid, 15)  # SIGTERM
                    log.info("Killed process %d on port %d", pid, port)
                except ProcessLookupError:
                    pass  # already dead
                except PermissionError:
                    log.warning("Cannot kill PID %d on port %d", pid, port)
    except FileNotFoundError:
        # ``ss`` not available — fall back to fuser
        try:
            subprocess.run(
                ["fuser", "-k", f"{port}/tcp"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
    except Exception:
        pass


def start_llama_server() -> bool:
    global llama_process
    llama_process = None
    _free_port(LLAMA_SERVER_PORT)
    server_bin = find_llama_server()
    if server_bin and not _verify_llama_server_bin(server_bin):
        log.warning(f"llama-server binary invalid at {server_bin} — rebuilding")
        server_bin = None
    if not server_bin:
        server_bin = build_llama_server()
    if not server_bin:
        log.error("llama-server not found")
        return False
    model_path = get_default_model_path()
    if not model_path:
        log.info("No model loaded. Use /v1/models/pull to load one")
        return False
    set_current_model(model_path)
    settings = load_settings()
    model_type = settings.get("model_type", "")

    args = [
        server_bin,
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(LLAMA_SERVER_PORT),
    ]
    # Only enable embeddings endpoint for embedding models (saves VRAM on text models)
    if model_type == "embeddings":
        args.append("--embeddings")

    # Add multimodal projection file (mmproj) for vision-language models
    if model_type == "multimodal":
        mmproj_path = settings.get("mmproj_path", "")
        if mmproj_path and os.path.exists(mmproj_path):
            args.extend(["--mmproj", mmproj_path])
        else:
            # Fallback: scan model directory for .mmproj files
            model_dir = os.path.dirname(model_path)
            if model_dir and os.path.isdir(model_dir):
                mmproj_files = [
                    f for f in os.listdir(model_dir) if f.endswith(".mmproj")
                ]
                if mmproj_files:
                    mmproj_path = os.path.join(model_dir, mmproj_files[0])
                    args.extend(["--mmproj", mmproj_path])
                    log.info("Auto-detected mmproj: %s", mmproj_files[0])

    args.extend(get_engine_args())
    max_attempts = 3
    for attempt in range(max_attempts):
        if attempt > 0:
            log.warning(
                f"Restarting llama-server (attempt {attempt + 1}/{max_attempts})..."
            )
            time.sleep(2)
        log.info(f"Starting llama-server: {os.path.basename(model_path)}")
        try:
            log_path = os.path.join(LOG_DIR, "llama_server.log")
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n--- START: {time.ctime()} (attempt {attempt + 1}) ---\n")
                llama_process = subprocess.Popen(
                    args,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            for _ in range(600):
                try:
                    if (
                        requests.get(
                            f"http://127.0.0.1:{LLAMA_SERVER_PORT}/health",
                            timeout=2,
                        ).status_code
                        == 200
                    ):
                        llama_ready.set()
                        log.info(f"Ready on port {LLAMA_SERVER_PORT}")
                        _broadcast("MODEL READY")
                        threading.Thread(
                            target=_warmup_backend,
                            args=("llama",),
                            daemon=True,
                            name="warmup-llama",
                        ).start()
                        return True
                except Exception:
                    log.debug("llama-server health check failed, retrying...")
                if llama_process.poll() is not None:
                    log.error(f"Exited (code {llama_process.returncode})")
                    try:
                        with open(log_path, encoding="utf-8") as _lf:
                            _lines = _lf.readlines()[-5:]
                        for _l in _lines:
                            log.error(f"  {_l.rstrip()}")
                    except Exception:
                        pass
                    break
                time.sleep(1)
            else:
                log.error("Startup timed out")
                llama_process = None
                return False
        except Exception as e:
            log.error(f"Start failed: {e}")
            return False
    log.error(f"llama-server failed after {max_attempts} attempts")
    llama_process = None
    return False


def stop_llama_server() -> None:
    global llama_process
    if llama_process:
        try:
            llama_process.terminate()
            llama_process.wait(timeout=10)
        except Exception as e:
            log.warning(f"terminate failed, trying kill: {e}")
            try:
                llama_process.kill()
                llama_process.wait(timeout=5)
            except Exception as e2:
                log.warning(f"kill also failed: {e2}")
        llama_process = None
    _free_port(LLAMA_SERVER_PORT)
    llama_ready.clear()


def restart_llama_server() -> bool:
    stop_llama_server()
    time.sleep(1)
    return start_llama_server()


# Tracks whether the post-boot warmup request has completed.
# Set by _warmup_backend(); read by /health for observability.
_warmup_done: threading.Event = threading.Event()


def _warmup_backend(backend: str) -> None:
    """Fire a tiny dummy request immediately after each backend becomes ready.

    Runs in a background daemon thread — never blocks the boot path.
    Goals:
      • Pre-fill the KV-cache / GPU execution graph on first token.
      • JIT-compile CUDA/XLA kernels so the first real user request is instant.
      • Verify end-to-end HTTP connectivity after the ready event fires.

    Retries with exponential back-off (up to 5 attempts) to cope with the
    narrow window where the process is "healthy" but not yet accepting work.
    """
    settings = load_settings()
    model_type = settings.get("model_type", "text")

    max_attempts = 5
    base_delay = 2.0  # seconds

    for attempt in range(max_attempts):
        delay = base_delay * (2**attempt)  # 2 s, 4 s, 8 s, 16 s, 32 s
        try:
            if backend == "llama":
                if model_type == "embeddings":
                    r = requests.post(
                        f"http://127.0.0.1:{LLAMA_SERVER_PORT}/embedding",
                        json={"content": "warmup"},
                        timeout=60,
                    )
                else:
                    # Text / multimodal — exercise the KV-cache with a minimal
                    # chat-formatted prompt so the first real request is instant.
                    r = requests.post(
                        f"http://127.0.0.1:{LLAMA_SERVER_PORT}/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1,
                            "temperature": 0,
                            "cache_prompt": True,
                        },
                        timeout=120,
                    )
            elif backend == "sd":
                # sd-server: hit the capabilities endpoint so the model pipeline
                # is fully initialised and warm before the first real generation.
                r = requests.get(
                    f"http://127.0.0.1:{SD_SERVER_PORT}/sdcpp/v1/capabilities",
                    timeout=30,
                )
            elif backend == "sglang":
                r = requests.post(
                    f"http://127.0.0.1:{SGLANG_PORT}/v1/chat/completions",
                    json={
                        "model": "default",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                        "temperature": 0,
                    },
                    timeout=120,
                )
            else:
                return

            if r.status_code < 500:
                log.info(
                    "[warmup] %s backend ready after %d attempt(s) (status %d)",
                    backend,
                    attempt + 1,
                    r.status_code,
                )
                _warmup_done.set()
                _broadcast("WARMUP DONE")
                return

            log.warning(
                "[warmup] %s returned %d on attempt %d — retrying in %.0fs",
                backend,
                r.status_code,
                attempt + 1,
                delay,
            )

        except requests.exceptions.ConnectionError:
            log.debug(
                "[warmup] %s not yet accepting connections on attempt %d — retrying in %.0fs",
                backend,
                attempt + 1,
                delay,
            )
        except Exception as exc:
            log.warning(
                "[warmup] %s attempt %d failed: %s — retrying in %.0fs",
                backend,
                attempt + 1,
                exc,
                delay,
            )

        time.sleep(delay)

    log.error(
        "[warmup] %s warmup failed after %d attempts — proceeding anyway",
        backend,
        max_attempts,
    )


# --- SGLang Server (TPU text inference) ---


def start_sglang_server() -> bool:
    """Start SGLang API server for TPU-backed text inference.

    SGLang serves an OpenAI-compatible API at SGLANG_PORT.
    The engine proxies /v1/chat/completions and /v1/completions to it.
    """
    global sglang_process
    sglang_process = None

    model_path = get_default_model_path()
    if not model_path:
        log.info("No model loaded. Use /v1/models/pull to load one")
        return False

    set_current_model(model_path)
    log_path = os.path.join(LOG_DIR, "sglang_server.log")

    # SGLang serves directly from HF model id or local path
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(SGLANG_PORT),
        "--tp",
        "8",  # TPU v3-8: 8 cores
        "--dtype",
        "bfloat16",
        "--disable-cuda-graph",  # not needed on TPU
    ]

    max_attempts = 3
    for attempt in range(max_attempts):
        if attempt > 0:
            log.warning(
                "Restarting SGLang (attempt %d/%d)...", attempt + 1, max_attempts
            )
            time.sleep(5)
        log.info("Starting SGLang: %s", os.path.basename(model_path))
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n--- START: {time.ctime()} (attempt {attempt + 1}) ---\n")
                sglang_process = subprocess.Popen(
                    args,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
            # SGLang can take 2-3 min to compile XLA graphs on first boot
            for _ in range(180):
                try:
                    r = requests.get(
                        f"http://127.0.0.1:{SGLANG_PORT}/v1/health", timeout=2
                    )
                    if r.status_code == 200:
                        sglang_ready.set()
                        log.info("SGLang ready on port %d", SGLANG_PORT)
                        _broadcast("SGLANG MODEL READY")
                        threading.Thread(
                            target=_warmup_backend,
                            args=("sglang",),
                            daemon=True,
                            name="warmup-sglang",
                        ).start()
                        return True
                except Exception:
                    log.debug("SGLang health check pending...")
                if sglang_process.poll() is not None:
                    log.error("SGLang exited (code %s)", sglang_process.returncode)
                    try:
                        with open(log_path, encoding="utf-8") as _lf:
                            for _l in _lf.readlines()[-10:]:
                                log.error("  %s", _l.rstrip())
                    except Exception:
                        pass
                    break
                time.sleep(2)
            else:
                log.error("SGLang startup timed out")
                sglang_process = None
                return False
        except Exception as e:
            log.error("SGLang start failed: %s", e)
            return False
    log.error("SGLang failed after %d attempts", max_attempts)
    sglang_process = None
    return False


def stop_sglang_server() -> None:
    global sglang_process
    if sglang_process:
        try:
            sglang_process.terminate()
            sglang_process.wait(timeout=15)
        except Exception as e:
            log.warning("SGLang terminate failed, trying kill: %s", e)
            try:
                sglang_process.kill()
                sglang_process.wait(timeout=5)
            except Exception as e2:
                log.warning("SGLang kill also failed: %s", e2)
        sglang_process = None
    sglang_ready.clear()


def restart_sglang_server() -> bool:
    stop_sglang_server()
    time.sleep(2)
    return start_sglang_server()


# --- JAX + Diffusers (TPU image/video — in-process, no subprocess) ---
#
# Loaded once in a background thread and reused across all requests.
# All 8 TPU v3-8 cores are utilised via flax.jax_utils.replicate.
# Inference dispatched via asyncio.to_thread() to avoid blocking the
# FastAPI event loop during XLA execution.


def _load_jax_pipeline_thread(model_path: str) -> None:
    """Background thread: load + replicate JAX+Diffusers pipeline."""
    global _jax_pipeline, _jax_pipeline_model_path
    _jax_pipeline_ready.clear()
    log_path = os.path.join(LOG_DIR, "jax_diffusers.log")
    try:
        import jax
        import jax.numpy as jnp
        from diffusers import FlaxStableDiffusionPipeline
        from flax.jax_utils import replicate

        log.info(
            "JAX devices: %s — loading: %s",
            jax.devices(),
            os.path.basename(model_path),
        )
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n--- {time.ctime()} ---\nLoading: {model_path}\n")

        dtype = jnp.bfloat16  # native on TPU v3-8 — zero precision loss
        pipeline, params = FlaxStableDiffusionPipeline.from_pretrained(
            model_path,
            dtype=dtype,
            safety_checker=None,
            feature_extractor=None,
        )
        # Replicate params across all TPU cores for max throughput
        params = replicate(params)

        with _jax_pipeline_lock:
            _jax_pipeline = (pipeline, params)
            _jax_pipeline_model_path = model_path

        _jax_pipeline_ready.set()
        msg = (
            f"JAX+Diffusers ready — "
            f"dtype=bfloat16 devices={len(jax.devices())} "
            f"model={os.path.basename(model_path)}"
        )
        log.info(msg)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")
        _broadcast("JAX DIFFUSERS READY")
    except ImportError as e:
        log.error(
            "Missing JAX/Diffusers package: %s\n"
            "  Install: pip install 'jax[tpu]' jaxlib flax diffusers transformers Pillow",
            e,
        )
    except Exception as e:
        log.error("JAX+Diffusers failed to load: %s", e, exc_info=True)


def start_jax_diffusers(model_path: str | None = None) -> bool:
    """Start loading JAX+Diffusers pipeline in a background thread.

    Non-blocking — returns immediately. Poll ``_jax_pipeline_ready`` or
    ``GET /health`` to check readiness. Idempotent if already loaded.
    """
    path = model_path or get_default_model_path()
    if not path:
        log.info("No model for JAX+Diffusers. Pull one via /v1/models/pull")
        return False
    with _jax_pipeline_lock:
        if _jax_pipeline is not None and _jax_pipeline_model_path == path:
            log.info("JAX+Diffusers already loaded: %s", os.path.basename(path))
            return True
    set_current_model(path)
    threading.Thread(
        target=_load_jax_pipeline_thread,
        args=(path,),
        daemon=True,
        name="jax-diffusers-loader",
    ).start()
    log.info("JAX+Diffusers loading started: %s", os.path.basename(path))
    return True


def stop_jax_diffusers() -> None:
    """Unload the pipeline and release TPU HBM memory."""
    global _jax_pipeline, _jax_pipeline_model_path
    with _jax_pipeline_lock:
        if _jax_pipeline is not None:
            try:
                del _jax_pipeline
            except Exception:
                pass
            _jax_pipeline = None
            _jax_pipeline_model_path = None
    _jax_pipeline_ready.clear()
    log.info("JAX+Diffusers pipeline unloaded")


def restart_jax_diffusers(model_path: str | None = None) -> bool:
    """Unload and reload the JAX+Diffusers pipeline."""
    stop_jax_diffusers()
    return start_jax_diffusers(model_path)


def _run_jax_diffusers_sync(
    prompt: str,
    negative_prompt: str = "",
    n: int = 1,
    width: int = 512,
    height: int = 512,
    guidance_scale: float = 7.5,
    num_inference_steps: int = 20,
) -> list[str]:
    """Run JAX+Diffusers inference. Returns ``n`` base64 PNG strings.

    Shards across all TPU cores via XLA pmap. Blocking — call via
    ``asyncio.to_thread()`` from async routes.

    Raises:
        RuntimeError: pipeline not loaded or Pillow missing.
    """
    import base64
    import io as _io

    import jax
    import numpy as np

    with _jax_pipeline_lock:
        if _jax_pipeline is None:
            raise RuntimeError(
                "JAX+Diffusers pipeline not loaded — call start_jax_diffusers() first"
            )
        pipeline, params = _jax_pipeline

    n_devices = jax.device_count()  # 8 on TPU v3-8
    effective_n = max(n, 1)
    # Pad to a multiple of n_devices for even sharding
    padded = ((effective_n - 1) // n_devices + 1) * n_devices

    prompts = [prompt] * padded
    neg_prompts = [negative_prompt or ""] * padded

    prompt_ids = pipeline.prepare_inputs(prompts)
    neg_ids = pipeline.prepare_inputs(neg_prompts)

    def _shard(xs: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda x: x.reshape((n_devices, padded // n_devices, *x.shape[1:])), xs
        )

    prompt_ids = _shard(prompt_ids)
    neg_ids = _shard(neg_ids)
    rng = jax.random.split(jax.random.PRNGKey(int(time.time())), n_devices)

    out = pipeline(
        prompt_ids,
        params,
        rng,
        num_inference_steps=num_inference_steps,
        neg_prompt_ids=neg_ids,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        jit=True,  # XLA-compile once, cache for all future calls
    ).images

    # Flatten (n_devices, per_dev, H, W, 3) → (total, H, W, 3) then trim
    out = out.reshape(-1, *out.shape[-3:])
    imgs = np.array(out[:effective_n])

    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Pillow not installed — pip install Pillow") from None

    results: list[str] = []
    for arr in imgs:
        uint8 = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
        pil = Image.fromarray(uint8)
        buf = _io.BytesIO()
        pil.save(buf, format="PNG")
        results.append(base64.b64encode(buf.getvalue()).decode())
    return results


# --- Cloudflare Tunnel ---

cloudflared_process: subprocess.Popen | None = None
_tunnel_url: str | None = None
_tunnel_url_lock = threading.Lock()


def get_tunnel_url() -> str | None:
    with _tunnel_url_lock:
        return _tunnel_url


def _set_tunnel_url(url: str | None) -> None:
    with _tunnel_url_lock:
        global _tunnel_url
        _tunnel_url = url


def start_tunnel() -> str | None:
    global cloudflared_process
    cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        log.info("Downloading cloudflared...")
        try:
            subprocess.run(
                [
                    "wget",
                    "-q",
                    "--retry",
                    "3",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                    "-O",
                    cf_bin,
                ],
                check=True,
                timeout=60,
            )
            os.chmod(cf_bin, 0o755)
        except Exception as e:
            log.error(f"cloudflared download failed: {e}")
            return None

    for attempt in range(3):
        log.info(f"Tunnel attempt {attempt + 1}/3...")
        try:
            log_path = os.path.join(LOG_DIR, "tunnel.log")
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(
                    f"\n--- TUNNEL START: {time.ctime()} (attempt {attempt + 1}) ---\n"
                )
                cloudflared_process = subprocess.Popen(
                    [
                        cf_bin,
                        "tunnel",
                        "--url",
                        f"http://127.0.0.1:{ENGINE_PORT}",
                        "--no-autoupdate",
                    ],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            url = None
            for _ in range(60):
                time.sleep(2)
                try:
                    with open(log_path, encoding="utf-8") as f:
                        urls = re.findall(
                            r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read()
                        )
                        if urls:
                            url = urls[-1]
                            break
                except Exception:
                    log.debug("tunnel URL not yet in log, retrying...")
                if cloudflared_process.poll() is not None:
                    log.error(
                        f"cloudflared exited (code {cloudflared_process.returncode})"
                    )
                    break

            if url:
                _set_tunnel_url(url)
                _broadcast_tunnel(url)
                log.info(f"Tunnel: {url}")
                return url

            stop_tunnel()
            log.warning(f"Tunnel attempt {attempt + 1} failed, retrying...")
        except Exception as e:
            log.error(f"Tunnel error: {e}")
            stop_tunnel()

    log.error("All tunnel attempts failed")
    _set_tunnel_url(None)
    return None


def stop_tunnel() -> None:
    global cloudflared_process
    if cloudflared_process:
        try:
            cloudflared_process.terminate()
            cloudflared_process.wait(timeout=5)
        except Exception as e:
            log.warning(f"terminate tunnel failed, trying kill: {e}")
            try:
                cloudflared_process.kill()
                cloudflared_process.wait(timeout=3)
            except Exception as e2:
                log.warning(f"kill tunnel also failed: {e2}")
        cloudflared_process = None


# --- Signal ---


def check_control_signal() -> None:
    if _shutdown_requested.is_set():
        _shutdown()
        return
    if not CONTROL_TOPIC:
        return
    try:
        r = requests.get(f"https://ntfy.sh/{CONTROL_TOPIC}/raw?since=5m", timeout=3)
        if r.status_code == 200:
            for line in r.text.strip().split("\n"):
                if line.startswith("KILL:"):
                    log.info("Kill signal received")
                    _shutdown()
                    return
    except requests.exceptions.Timeout:
        pass
    except Exception as e:
        log.debug(f"check_control_signal error: {e}")


_shutdown_lock = threading.Lock()


def _shutdown() -> None:
    if not _shutdown_lock.acquire(blocking=False):
        return  # already shutting down
    log.info("Shutting down...")
    _broadcast("SHUTTING DOWN...")
    stop_llama_server()
    stop_sd_server()
    stop_sglang_server()
    stop_jax_diffusers()
    stop_tunnel()
    os._exit(0)


def signal_handler(sig: int, frame: Any) -> None:
    _shutdown()


def telemetry_loop() -> None:
    while True:
        try:
            check_control_signal()
            _watchdog_check()
            # Background-trigger native API detection once llama is ready
            if llama_ready.is_set() and _NATIVE_API_AVAILABLE is None:
                threading.Thread(target=_try_native_api, daemon=True).start()
            elapsed = _idle_elapsed()
            if elapsed >= _IDLE_TIMEOUT and not _has_active_streams():
                log.warning(
                    "Idle timeout reached — no inference requests for "
                    f"{_IDLE_TIMEOUT}s. Shutting down."
                )
                _broadcast(
                    f"IDLE_SHUTDOWN: No requests for {_IDLE_TIMEOUT // 60} minutes"
                )
                _shutdown()
            elif elapsed >= _IDLE_TIMEOUT - 120 and elapsed < _IDLE_TIMEOUT - 110:
                remaining = int(_IDLE_TIMEOUT - elapsed)
                log.info(f"Idle warning — shutting down in {remaining}s")
                _broadcast(f"IDLE_WARNING: Shutting down in {remaining // 60} minutes")
        except Exception as e:
            log.warning(f"telemetry_loop error: {e}")
        time.sleep(10)


_restart_pending: set[str] = set()
_restart_pending_lock = threading.Lock()


def _safe_restart(name: str, target: Any) -> None:
    with _restart_pending_lock:
        if name in _restart_pending:
            return
        _restart_pending.add(name)
    try:
        target()
    finally:
        with _restart_pending_lock:
            _restart_pending.discard(name)


def _watchdog_check() -> None:
    if llama_process is not None and llama_process.poll() is not None:
        log.warning(
            "llama-server died (code %s), restarting...",
            llama_process.returncode,
        )
        threading.Thread(
            target=_safe_restart, args=("llama", start_llama_server), daemon=True
        ).start()
    if sd_process is not None and sd_process.poll() is not None:
        log.warning(
            "sd-server died (code %s), restarting...",
            sd_process.returncode,
        )
        threading.Thread(
            target=_safe_restart, args=("sd", start_sd_server), daemon=True
        ).start()
    if sglang_process is not None and sglang_process.poll() is not None:
        log.warning(
            "sglang-server died (code %s), restarting...",
            sglang_process.returncode,
        )
        threading.Thread(
            target=_safe_restart, args=("sglang", start_sglang_server), daemon=True
        ).start()
    # JAX+Diffusers is in-process; watchdog checks if pipeline was lost
    if _jax_pipeline_ready.is_set() and _jax_pipeline is None:
        log.warning("JAX+Diffusers pipeline lost, reloading...")
        threading.Thread(
            target=_safe_restart,
            args=("jax_diffusers", start_jax_diffusers),
            daemon=True,
        ).start()
    if cloudflared_process is not None and cloudflared_process.poll() is not None:
        log.warning("cloudflared died, restarting...")
        threading.Thread(
            target=_safe_restart, args=("tunnel", start_tunnel), daemon=True
        ).start()


# --- FastAPI App ---

_API_KEY: str | None = None
_API_KEY_LOCK = threading.Lock()


def _get_api_key() -> str:
    global _API_KEY
    if _API_KEY is not None:
        return _API_KEY
    with _API_KEY_LOCK:
        if _API_KEY is not None:
            return _API_KEY
        _settings_for_auth = load_settings()
        _API_KEY = _settings_for_auth.get("api_key") or ("myth-" + secrets.token_hex(8))
    return _API_KEY


def _openai_error(
    status: int, message: str, code: str | None = None, param: str | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "param": param,
                "code": code,
            }
        },
    )


app = FastAPI(
    title="Endpoint",
    version=os.getenv("ENGINE_VERSION", "0.1.2"),
    docs_url="/docs",
    redoc_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rewrite root paths to /v1/ for OpenAI client compatibility
# e.g. /chat/completions → /v1/chat/completions
_ROOT_PATHS = {"/", "/health", "/tunnel", "/metrics", "/docs", "/openapi.json"}


@app.middleware("http")
async def _route_middleware(request: Request, call_next: Any) -> Any:
    path = request.scope["path"]
    if not path.startswith("/v1/") and path not in _ROOT_PATHS:
        request.scope["path"] = "/v1" + path
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    msg = " ".join(e.get("msg", str(e)) for e in exc.errors())
    return _openai_error(422, msg, code="invalid_request_error")


@app.exception_handler(HTTPException)
async def _http_error_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})
    return _openai_error(exc.status_code, str(exc.detail) or "Unknown error")


@app.exception_handler(Exception)
async def _general_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled exception")
    msg = (
        f"{type(exc).__name__}: {exc}"
        if os.getenv("LLM_DEBUG")
        else "Internal server error"
    )
    return _openai_error(500, msg, code="server_error")


@app.middleware("http")
async def _auth_middleware(request: Request, call_next: Any) -> Any:
    bypass = {"/health", "/metrics", "/tunnel", "/docs", "/openapi.json", "/v1/apikey"}
    if request.url.path in bypass:
        return await call_next(request)
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return _openai_error(
            401,
            "Missing or malformed Authorization header — include: Authorization: Bearer <your-api-key>",
            code="invalid_api_key",
        )
    token = auth[7:]
    if not hmac.compare_digest(token, _get_api_key()):
        return _openai_error(401, "Incorrect API key provided", code="invalid_api_key")
    return await call_next(request)


@app.middleware("http")
async def _rate_limit_middleware(request: Request, call_next: Any) -> Any:
    if request.url.path not in ("/health", "/metrics", "/tunnel"):
        ip = request.client.host if request.client else "unknown"
        if not _check_rate_limit(ip):
            return _openai_error(429, "Too many requests", code="rate_limit_exceeded")
    return await call_next(request)


@app.middleware("http")
async def _telemetry_middleware(request: Request, call_next: Any) -> Any:
    import time as time_module

    _request_id.value = uuid.uuid4().hex[:12]
    start = time_module.time()
    try:
        response = await call_next(request)
        status = "ok" if response.status_code < 400 else "error"
    except Exception:
        status = "error"
        raise
    finally:
        elapsed = time_module.time() - start
        log.info(
            "%s %s → %s (%.3fs)",
            request.method,
            request.url.path,
            status,
            elapsed,
        )
        with _metrics_lock:
            global _request_count, _request_errors, _total_latency
            _request_count += 1
            if status == "error":
                _request_errors += 1
            _total_latency += elapsed
            bucket = "+inf"
            for threshold in ("0.1", "0.5", "1.0", "2.0", "5.0", "10.0", "30.0"):
                if elapsed <= float(threshold):
                    bucket = threshold
                    break
            _latency_buckets[bucket] = _latency_buckets.get(bucket, 0) + 1
        _request_id.value = None
    return response


# --- Pydantic Models ---


class ContentPart(BaseModel):
    type: str = "text"
    text: str | None = None
    image_url: dict[str, str | None] | None = None
    file: dict[str, str | None] | None = None
    input_audio: dict[str, str | None] | None = None


class ChatMessage(BaseModel):
    model_config = {"extra": "ignore"}
    role: str = Field(..., pattern="^(system|developer|user|assistant|tool|function)$")
    content: str | list[ContentPart] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class FunctionDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool | None = None


class ToolFunction(BaseModel):
    type: str = "function"
    function: FunctionDefinition


class ResponseFormat(BaseModel):
    type: str = "text"
    json_schema: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "default"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    seed: int | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    response_format: ResponseFormat | None = None
    tools: list[ToolFunction] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    n: int | None = None
    user: str | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None
    modalities: list[str] | None = None
    audio: dict[str, Any] | None = None
    store: bool | None = None
    metadata: dict[str, str] | None = None


class EmbeddingRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "default"
    input: str | list[str] | list[list[int]]
    encoding_format: str = "float"
    dimensions: int | None = None
    user: str | None = None


class CompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "default"
    prompt: str | list[int] | list[str] = Field(..., min_length=1)
    best_of: int | None = None
    echo: bool = False
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    logprobs: int | None = None
    max_tokens: int | None = None
    n: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    suffix: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None


# --- Lifecycle ---


def _auto_load_model() -> None:
    """Retry loading model every 5s until the appropriate server is ready.

    Selects backend (llama vs sd) based on model type from settings
    or GGUF metadata. Gives up after MAX_AUTO_LOAD_ATTEMPTS (roughly 5 min)
    to avoid an infinite loop on permanent failure.
    """
    max_auto_load_attempts = 60  # ~5 minutes at 5s intervals
    attempts = 0
    while attempts < max_auto_load_attempts:
        try:
            model_path = get_default_model_path()
            if not model_path:
                time.sleep(5)
                attempts += 1
                continue

            backend = _select_backend_server()
            if backend == "sd":
                if not sd_ready.is_set():
                    if get_current_model() is None:
                        log.info(
                            "Auto-loading image model: %s", os.path.basename(model_path)
                        )
                    if find_sd_server():
                        start_sd_server()
                else:
                    break
            elif backend == "llama":
                if not llama_ready.is_set():
                    if get_current_model() is None:
                        log.info("Auto-loading model: %s", os.path.basename(model_path))
                    if find_llama_server():
                        stop_llama_server()
                        start_llama_server()
                else:
                    break
            elif backend == "sglang":
                if not sglang_ready.is_set():
                    if get_current_model() is None:
                        log.info(
                            "Auto-loading SGLang (TPU) model: %s",
                            os.path.basename(model_path),
                        )
                    start_sglang_server()
                else:
                    break
            elif backend == "jax_diffusers":
                if not _jax_pipeline_ready.is_set():
                    if get_current_model() is None:
                        log.info(
                            "Auto-loading JAX+Diffusers (TPU) model: %s",
                            os.path.basename(model_path),
                        )
                    start_jax_diffusers()
                else:
                    break
            else:
                time.sleep(5)
        except Exception as e:
            log.warning("Auto-load model check failed: %s", e)
        attempts += 1
        if attempts % 6 == 0:
            log.debug("Waiting for inference server (attempt %d)...", attempts)
        time.sleep(5)


def _startup() -> None:
    _broadcast("STARTING...")
    _broadcast(f"APIKEY:{_get_api_key()}")
    ensure_dirs()
    threading.Thread(target=telemetry_loop, daemon=True).start()

    # Try to start immediately; retry every 5s if model/binary not ready yet
    threading.Thread(target=_auto_load_model, daemon=True).start()
    _broadcast("WAITING FOR MODEL...")


# --- Routes ---


@app.get("/")
async def root() -> Any:
    return {
        "status": "online",
        "service": "Endpoint",
        "docs": "/docs",
        "openai_base": "{host}/v1",
    }


@app.get("/health")
async def health() -> Any:
    backend = _select_backend_server()
    ready = False
    if backend == "sd":
        ready = sd_ready.is_set()
    elif backend == "llama":
        ready = llama_ready.is_set()
    elif backend == "sglang":
        ready = sglang_ready.is_set()
    elif backend == "jax_diffusers":
        ready = _jax_pipeline_ready.is_set()
    return {
        "status": "ok" if ready else "loading",
        "accelerator": LLM_ACCELERATOR,
        "backend": backend or "unknown",
        "llama_ready": llama_ready.is_set(),
        "sd_ready": sd_ready.is_set(),
        "sglang_ready": sglang_ready.is_set(),
        "jax_diffusers_ready": _jax_pipeline_ready.is_set(),
        "warmup_ready": _warmup_done.is_set(),
        "model_loaded": get_current_model() is not None,
        "uptime": int(time.time() - START_TIME),
    }


@app.get("/tunnel")
async def tunnel_endpoint() -> Any:
    url = get_tunnel_url()
    if url:
        return {"url": url, "status": "active"}
    return {"url": url, "status": "connecting"}


@app.get("/metrics")
async def metrics() -> Any:
    with _metrics_lock:
        avg_latency = (_total_latency / _request_count) if _request_count else 0.0
        return {
            "requests_total": _request_count,
            "requests_errors": _request_errors,
            "requests_success": _request_count - _request_errors,
            "avg_latency_seconds": round(avg_latency, 4),
            "latency_buckets": dict(_latency_buckets),
            "uptime_seconds": int(time.time() - START_TIME),
            "llama_ready": llama_ready.is_set(),
            "sd_ready": sd_ready.is_set(),
        }


@app.get("/v1/apikey")
async def apikey() -> Any:
    return {"key": _get_api_key()}


def _infer_model_reasoning(model_id: str) -> bool:
    lower = model_id.lower()
    return "deepseek-r1" in lower or "reasoner" in lower or "r1-distill" in lower


def _infer_model_type(model_id: str) -> str:
    """Infer model type from model ID.

    Simple heuristic based on model name keywords.
    For accurate type inference use ``models_config._infer_model_type()``
    which checks GGUF metadata and HF API.
    This function is kept for backwards compatibility with the /v1/models API.
    """
    lower = model_id.lower()
    if "embed" in lower:
        return "embeddings"
    return "text"


@app.get("/v1/models")
async def list_models_api() -> Any:
    settings = load_settings()
    ctx = settings.get("context_length")
    data = [
        {
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "object": "model",
            "created": m["created"],
            "owned_by": m.get("owned_by", "user"),
            "size_gb": m.get("size_gb", 0),
            "context_length": ctx,
            "type": m.get("type") or _infer_model_type(m["id"]),
            "reasoning": _infer_model_reasoning(m["id"]),
        }
        for m in list_models()
    ]
    if not data:
        data.append(
            {
                "id": "default",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "system",
                "context_length": ctx,
            }
        )
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id}")
async def get_model_api(model_id: str) -> Any:
    m = find_model(model_id)
    if not m:
        raise HTTPException(status_code=404)
    settings = load_settings()
    ctx = settings.get("context_length")
    return {
        "id": m["id"],
        "name": m.get("name", m["id"]),
        "object": "model",
        "created": m["created"],
        "owned_by": "user",
        "size_gb": m.get("size_gb", 0),
        "context_length": ctx,
        "type": m.get("type", "text"),
        "reasoning": _infer_model_reasoning(m["id"]),
    }


_pull_locks: dict[str, threading.Lock] = {}
_pull_global_lock = threading.Lock()


@app.post("/v1/models/pull")
async def pull_model_api(model: str = Query(...)) -> Any:
    _broadcast(f"PULLING {model}")
    log.info(f"Pulling {model}")

    with _pull_global_lock:
        lock = _pull_locks.setdefault(model, threading.Lock())
    if not lock.acquire(blocking=False):
        return {"status": "already_pulling", "model": model}

    def _do_pull() -> None:
        try:
            # Check if this is a video model repo (needs multi-file download)
            hf_type = _fetch_hf_model_type(model, os.getenv("HF_TOKEN"))
            is_video = hf_type == "video"

            if is_video:
                # Video model: download diffusion + VAE + T5
                paths = pull_video_model(model, token=os.getenv("HF_TOKEN"))
                log.info(
                    "Pulled video model %s — diffusion: %s, VAE: %s, T5: %s",
                    model,
                    os.path.basename(paths["diffusion"] or "?"),
                    os.path.basename(paths["vae"] or "none"),
                    os.path.basename(paths["t5"] or "none"),
                )
            else:
                pull_model(model, token=os.getenv("HF_TOKEN"))
                log.info("Pulled %s", model)
            _broadcast(f"MODEL PULLED: {model}")

            # Determine backend from the pulled model's type
            model_type = load_settings().get("model_type", "text")
            is_image = model_type in ("image", "video")

            # --- Track previous backend state for rollback ---
            _prev_llama = llama_ready.is_set()
            _prev_sd = sd_ready.is_set()
            _prev_sglang = sglang_ready.is_set()
            _prev_jax = _jax_pipeline_ready.is_set()

            try:
                if LLM_ACCELERATOR == "tpu":
                    # TPU: Python backends (SGLang for text, JAX+Diffusers for image/video)
                    if is_image:
                        if llama_ready.is_set():
                            stop_llama_server()
                        if sglang_ready.is_set():
                            stop_sglang_server()
                        if _jax_pipeline_ready.is_set():
                            restart_jax_diffusers()
                        else:
                            start_jax_diffusers()
                    else:
                        if sd_ready.is_set():
                            stop_sd_server()
                        if _jax_pipeline_ready.is_set():
                            stop_jax_diffusers()
                        if sglang_ready.is_set():
                            restart_sglang_server()
                        else:
                            start_sglang_server()
                else:
                    # CPU / GPU: route to C++ binaries
                    if is_image and llama_ready.is_set():
                        stop_llama_server()
                    elif not is_image and sd_ready.is_set():
                        stop_sd_server()
                    if is_image and not sd_ready.is_set():
                        start_sd_server()
                    elif is_image:
                        restart_sd_server()
                    elif not llama_ready.is_set():
                        start_llama_server()
                    else:
                        restart_llama_server()
            except Exception as backend_e:
                log.error(
                    "Backend switch failed after pull: %s — attempting rollback",
                    backend_e,
                )
                _broadcast("PULL BACKEND FAILED — rolling back")
                # Rollback: restart previous backend
                if _prev_llama and not llama_ready.is_set():
                    start_llama_server()
                if _prev_sd and not sd_ready.is_set():
                    start_sd_server()
                if _prev_sglang and not sglang_ready.is_set():
                    start_sglang_server()
                if _prev_jax and not _jax_pipeline_ready.is_set():
                    start_jax_diffusers()
                raise
        except Exception as e:
            log.error("Pull failed: %s", e)
            _broadcast(f"PULL FAILED: {model} — {e}")
        finally:
            lock.release()
            _pull_locks.pop(model, None)

    threading.Thread(target=_do_pull, daemon=True).start()
    return {"status": "pulling", "model": model}


@app.delete("/v1/models/{model_id}")
async def delete_model_api(model_id: str) -> Any:
    if remove_model(model_id):
        if get_current_model() and (
            get_current_model().endswith(f"/{model_id}.gguf")
            or get_current_model().endswith(f"/{model_id}.ggml")
        ):
            stop_llama_server()
        return {"status": "deleted", "model": model_id}
    raise HTTPException(status_code=404)


def _has_vision_content(messages: list[ChatMessage]) -> bool:
    """Check if any message contains structural image content or data URLs."""
    data_url_re = re.compile(r"data:image/\w+;base64,")
    for m in messages:
        if isinstance(m.content, list):
            for part in m.content:
                if part.type in ("image_url", "file", "input_audio"):
                    return True
        elif isinstance(m.content, str):
            if data_url_re.search(m.content):
                return True
    return False


def _is_multimodal_model(model_path: str) -> bool:
    lower = model_path.lower()
    for kw in ("mmproj", "vision", "vl", " multimodal", "llava", "cogvlm"):
        if kw in lower:
            return True
    return False


def _build_settings_from_request(body: Any) -> dict[str, Any]:
    settings = dict(load_settings())
    for attr in (
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "logprobs",
        "top_logprobs",
    ):
        val = getattr(body, attr, None)
        if val is not None:
            settings[attr] = val
    return settings


def _extract_reasoning_chunks(content: str) -> tuple[str, str]:
    """Split content into (reasoning, visible) by extracting think tags."""
    if "\x3cthink\x3e" not in content:
        return "", content
    reason_parts: list[str] = []
    visible_parts: list[str] = []
    in_think = False
    buffer = ""
    i = 0
    n = len(content)
    while i < n:
        if content[i : i + 7] == "\x3cthink\x3e":
            visible_parts.append(buffer.rstrip())
            buffer = ""
            in_think = True
            i += 7
        elif content[i : i + 8] == "\x3c/think\x3e" and in_think:
            reason_parts.append(buffer.lstrip())
            buffer = ""
            in_think = False
            i += 8
        else:
            buffer += content[i]
            i += 1
    if buffer:
        if in_think:
            reason_parts.append(buffer)
        else:
            visible_parts.append(buffer.strip())
    out_reason = " ".join(p for p in reason_parts if p)
    out_visible = " ".join(p for p in visible_parts if p)
    return out_reason, out_visible


def _build_chat_response(
    body: ChatRequest,
    content: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    resp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reasoning, visible = _extract_reasoning_chunks(content)
    message: dict[str, Any] = {"role": "assistant", "content": visible}
    if reasoning:
        message["reasoning_content"] = reasoning

    n_out = min(body.n or 1, 1)  # llama-server limitation: only n=1 supported
    choices: list[dict[str, Any]] = []
    for i in range(n_out):
        choice: dict[str, Any] = {
            "index": i,
            "message": dict(message),
            "finish_reason": finish_reason,
            "logprobs": None,
        }
        if resp and resp.get("completion_probabilities"):
            choice["logprobs"] = resp["completion_probabilities"]
        choices.append(choice)

    stable_fp = f"fp_endpoint_{uuid.uuid4().hex[:8]}"

    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if reasoning:
        usage["completion_tokens_details"] = {
            "reasoning_tokens": _estimate_tokens(reasoning)
        }

    result: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.model,
        "system_fingerprint": stable_fp,
        "choices": choices,
        "usage": usage,
    }
    if body.user:
        result["user"] = body.user
    return result


def _create_base_chunk(
    model: str,
    chunk_id: str,
    obj: str = "chat.completion.chunk",
    system_fingerprint: str | None = None,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": obj,
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": system_fingerprint
        or f"fp_endpoint_{uuid.uuid4().hex[:8]}",
    }


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest, request: Request) -> Any:
    _touch_last_request()

    # --- TPU path: proxy directly to SGLang's OpenAI-compatible API ---
    if LLM_ACCELERATOR == "tpu":
        if not sglang_ready.is_set():
            ready = sglang_ready.wait(timeout=360)  # XLA compile can take ~3 min
            if not ready:
                raise HTTPException(
                    status_code=503,
                    detail="SGLang not ready — XLA compilation in progress",
                )
        sglang_url = f"http://127.0.0.1:{SGLANG_PORT}/v1/chat/completions"
        return await _proxy_to_native(body, request, sglang_url)

    # --- CPU / GPU path: llama-server ---
    if not llama_ready.is_set():
        # Allow the full boot window (10 min) for GPU models loading large weights.
        # Concurrent requests queue here rather than fail immediately.
        ready = llama_ready.wait(timeout=600)
        if not ready:
            raise HTTPException(
                status_code=503, detail="Model not ready — still loading or unavailable"
            )

    model_path = get_default_model_path()
    if not model_path:
        raise HTTPException(
            status_code=503, detail="No model loaded. POST /v1/models/pull?model=<id>"
        )

    # Try proxying to llama-server's native /v1/chat/completions first.
    # Detection is cached to avoid HTTP round-trip on every request.
    # Background-trigger detection to avoid blocking the first request.
    if _try_native_api():
        native_url = f"http://127.0.0.1:{LLAMA_SERVER_PORT}/v1/chat/completions"
        return await _proxy_to_native(body, request, native_url)

    # Fallback: manual prompt formatting + /completion endpoint.
    # Strip image parts if present (non-multimodal model); the manual
    # formatter below already filters to text-only parts.
    if _has_vision_content(body.messages):
        log.warning(
            "Model does not support vision — dropping image parts in fallback path"
        )

    settings = _build_settings_from_request(body)

    if body.tools:
        settings["tools"] = [
            {"type": "function", "function": t.function.model_dump()}
            for t in body.tools
        ]

    if body.response_format and body.response_format.type == "json_object":
        settings["json_schema"] = True
        settings["grammar"] = (
            'root ::= "{" ws member (ws "," ws member)* ws "}" '
            "ws ::= [ \\t\\n]? "
            'member ::= string ":" value '
            'string ::= """ [^"]* """ '
            'value ::= string | number | object | array | "true" | "false" | "null" '
            'number ::= [0-9]+ ("." [0-9]+)? '
            'object ::= "{" ws (member (ws "," ws member)*)? ws "}" '
            'array ::= "[" ws (value (ws "," ws value)*)? ws "]"'
        )

    if body.tool_choice:
        settings["tool_choice"] = body.tool_choice

    prompt = format_chat_prompt(
        [
            {
                "role": m.role,
                "content": m.content
                if isinstance(m.content, str)
                else " ".join(p.text or "" for p in m.content if p.type == "text"),
            }
            for m in body.messages
        ],
        model_path,
    )

    if body.stream:
        return await _run_inference(prompt, settings, stream=True, request=request)

    resp = await _run_inference(prompt, settings, stream=False)
    content = resp.get("content", "")
    finish_reason = _get_finish_reason(resp)
    prompt_tokens = _estimate_tokens(prompt)
    completion_tokens = _estimate_tokens(content)
    return _build_chat_response(
        body, content, finish_reason, prompt_tokens, completion_tokens, resp
    )


async def _proxy_to_native(body: ChatRequest, request: Request, native_url: str) -> Any:
    """Proxy /v1/chat/completions to llama-server's native API."""
    # Build a clean body from the validated Pydantic model — strips fields
    # that llama-server rejects (best_of, suffix, echo:true, n>1) and
    # avoids forwarding unvalidated client JSON that our model rejected.
    clean = _sanitize_chat_body(body)
    is_stream = body.stream
    raw_body = clean

    try:
        if is_stream:
            return await _proxy_streaming(native_url, raw_body, request)
        r = await asyncio.to_thread(
            requests.post,
            native_url,
            json=raw_body,
            headers={"Content-Type": "application/json"},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503, detail="llama-server not running"
        ) from None
    except requests.HTTPError as e:
        body_sent = raw_body
        status = e.response.status_code
        resp_text = e.response.text or "(empty)"
        log.warning(
            "llama-server returned %d on %s. Request: %s. Response: %s",
            status,
            native_url,
            json.dumps(body_sent),
            resp_text[:2000],
        )
        try:
            detail = e.response.json()
        except Exception:
            detail = {"message": resp_text[:500]}
        raise HTTPException(
            status_code=status,
            detail={
                "message": detail.get("error", {}).get(
                    "message", detail.get("message", resp_text[:500])
                ),
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            },
        ) from None
    except Exception as e:
        log.exception("Proxy to llama-server failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"llama-server error: {e}",
                "type": "server_error",
                "param": None,
                "code": "proxy_error",
            },
        ) from None


def _sanitize_chat_body(body: ChatRequest) -> dict[str, Any]:
    """Build a clean request dict from validated ChatRequest, stripping
    fields that llama-server explicitly rejects or that are OpenAI-only."""
    d: dict[str, Any] = {
        "messages": [m.model_dump(exclude_none=True) for m in body.messages],
    }
    if body.temperature is not None:
        d["temperature"] = body.temperature
    if body.top_p is not None:
        d["top_p"] = body.top_p
    if body.max_tokens is not None:
        d["max_tokens"] = body.max_tokens
    elif body.max_completion_tokens is not None:
        d["max_tokens"] = body.max_completion_tokens
    if body.stream:
        d["stream"] = True
    if body.stop is not None:
        d["stop"] = body.stop
    if body.presence_penalty is not None:
        d["presence_penalty"] = body.presence_penalty
    if body.frequency_penalty is not None:
        d["frequency_penalty"] = body.frequency_penalty
    if body.seed is not None:
        d["seed"] = body.seed
    if body.logprobs:
        d["logprobs"] = True
    if body.top_logprobs is not None:
        d["top_logprobs"] = body.top_logprobs

    if body.response_format is not None:
        rf = {"type": body.response_format.type}
        if body.response_format.json_schema:
            rf["json_schema"] = body.response_format.json_schema
        d["response_format"] = rf
    if body.tools:
        tools = [t.model_dump(exclude_none=True) for t in body.tools]
        if tools:
            d["tools"] = tools
    if body.tool_choice is not None:
        d["tool_choice"] = body.tool_choice
    if body.logit_bias is not None:
        d["logit_bias"] = body.logit_bias
    # llama-server rejects n > 1 — clamp to 1; only include if > 0
    if body.n is not None and body.n > 0:
        if body.n > 1:
            log.warning(
                "n=%d requested, clamping to 1 (llama-server limitation)", body.n
            )
        d["n"] = 1
    log.debug("Sanitized chat body being sent to llama-server: %s", d)
    return d


async def _proxy_streaming(
    native_url: str, raw_body: dict[str, Any], request: Request
) -> StreamingResponse:
    """Stream passthrough from llama-server native API."""
    disconnected = threading.Event()

    async def _check_disconnect() -> None:
        try:
            while True:
                if await request.is_disconnected():
                    disconnected.set()
                    break
                await asyncio.sleep(0.5)
        except Exception:
            pass

    async def generate() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str | None] = asyncio.Queue()
        stop_event = threading.Event()
        disconnect_task = asyncio.create_task(_check_disconnect())

        def _producer() -> None:
            try:
                with requests.post(
                    native_url,
                    json=raw_body,
                    headers={"Content-Type": "application/json"},
                    stream=True,
                    timeout=(30, 300),
                ) as r:
                    r.raise_for_status()
                    for line_bytes in r.iter_lines():
                        if stop_event.is_set():
                            break
                        if line_bytes:
                            line_str = line_bytes.decode("utf-8", errors="replace")
                            loop.call_soon_threadsafe(q.put_nowait, line_str + "\n\n")
            except Exception as e:
                if not stop_event.is_set():
                    resp_text = ""
                    if isinstance(e, requests.HTTPError) and e.response is not None:
                        resp_text = e.response.text or ""
                    log.warning(
                        "Streaming proxy to llama-server failed. Request: %s. Error: %s. Response: %s",
                        json.dumps(raw_body),
                        e,
                        resp_text[:2000],
                    )
                    err_msg = resp_text[:500] or str(e)
                    err_data = json.dumps(
                        {"error": {"message": err_msg, "type": "server_error"}}
                    )
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {err_data}\n\n")
                    loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
            finally:
                if not stop_event.is_set():
                    loop.call_soon_threadsafe(q.put_nowait, None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        try:
            while True:
                try:
                    data = await asyncio.wait_for(q.get(), timeout=0.05)
                except TimeoutError:
                    if disconnected.is_set():
                        stop_event.set()
                        break
                    continue
                if data is None:
                    break
                yield data
        except asyncio.CancelledError:
            pass
        finally:
            stop_event.set()
            disconnect_task.cancel()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/v1/completions")
async def completions(body: CompletionRequest) -> Any:
    _touch_last_request()

    # --- TPU path: proxy to SGLang ---
    if LLM_ACCELERATOR == "tpu":
        if not sglang_ready.is_set():
            if not sglang_ready.wait(timeout=600):
                raise HTTPException(
                    status_code=503,
                    detail="SGLang not ready — XLA compilation in progress",
                )
        prompt = body.prompt if isinstance(body.prompt, str) else str(body.prompt)
        try:
            r = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{SGLANG_PORT}/v1/completions",
                json={
                    "model": body.model,
                    "prompt": prompt,
                    "max_tokens": body.max_tokens,
                    "temperature": body.temperature,
                    "stream": body.stream,
                },
                timeout=300,
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"SGLang error: {e}") from None

    # --- CPU / GPU path: llama-server ---
    if not llama_ready.is_set():
        # Queue concurrent requests during boot rather than failing immediately.
        if not llama_ready.wait(timeout=600):
            raise HTTPException(
                status_code=503, detail="Model not ready — still loading"
            )
    settings = _build_settings_from_request(body)
    prompt = body.prompt if isinstance(body.prompt, str) else str(body.prompt)
    if body.stream:
        return await _run_inference(prompt, settings, stream=True)
    resp = await _run_inference(prompt, settings, stream=False)
    content = resp.get("content", "")
    finish_reason = _get_finish_reason(resp)
    choices: list[dict[str, Any]] = []
    n_out = min(body.n or 1, 1)  # llama-server limitation
    for i in range(n_out):
        choices.append(
            {
                "text": content,
                "index": i,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        )
    prompt_tokens = _estimate_tokens(prompt)
    completion_tokens = _estimate_tokens(content)
    result: dict[str, Any] = {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": body.model,
        "system_fingerprint": f"fp_endpoint_{uuid.uuid4().hex[:8]}",
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if body.suffix:
        result["suffix"] = body.suffix
    if body.echo:
        choices[0]["text"] = prompt + content
    if body.user:
        result["user"] = body.user
    return result


@app.post("/v1/embeddings")
async def embeddings(body: EmbeddingRequest) -> Any:
    _touch_last_request()
    if not llama_ready.is_set():
        if not llama_ready.wait(timeout=600):
            raise HTTPException(
                status_code=503, detail="Model not ready — still loading"
            )
    try:
        inputs: list[str] = []
        if isinstance(body.input, str):
            inputs = [body.input]
        elif isinstance(body.input, list):
            if body.input and isinstance(body.input[0], int):
                inputs = [str(body.input)]
            else:
                inputs = [str(i) for i in body.input]
        else:
            inputs = [str(body.input)]

        data: list[dict[str, Any]] = []
        total_prompt_tokens = 0

        async def _fetch_embedding(inp: str, idx: int) -> tuple[int, int, list[float]]:
            r = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{LLAMA_SERVER_PORT}/embedding",
                json={"content": inp},
                timeout=30,
            )
            r.raise_for_status()
            emb = r.json().get("embedding", [])
            ptokens = _estimate_tokens(inp)
            return idx, ptokens, emb

        results = await asyncio.gather(
            *[_fetch_embedding(inp, idx) for idx, inp in enumerate(inputs)],
            return_exceptions=True,
        )

        for res in results:
            if isinstance(res, Exception):
                raise HTTPException(status_code=503, detail=str(res))
            idx, ptokens, emb = res
            if body.encoding_format == "base64":
                import base64
                import struct

                emb_bytes = struct.pack(f"<{len(emb)}f", *emb)
                emb = base64.b64encode(emb_bytes).decode()
            total_prompt_tokens += ptokens
            data.append({"object": "embedding", "index": idx, "embedding": emb})

        return {
            "object": "list",
            "data": data,
            "model": body.model,
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "total_tokens": total_prompt_tokens,
            },
        }
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503, detail="llama-server not running"
        ) from None


# --- Tokenize / Detokenize ---


class TokenizeRequest(BaseModel):
    model: str = "default"
    input: str | list[str]
    add_special_tokens: bool = True


class DetokenizeRequest(BaseModel):
    model: str = "default"
    tokens: list[int]


@app.post("/v1/tokenize")
async def tokenize_endpoint(body: TokenizeRequest) -> Any:
    _touch_last_request()
    if not llama_ready.is_set():
        if not llama_ready.wait(timeout=600):
            raise HTTPException(
                status_code=503, detail="Model not ready — still loading"
            )
    texts = [body.input] if isinstance(body.input, str) else body.input
    tokens: list[int] = []
    for text in texts:
        try:
            r = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{LLAMA_SERVER_PORT}/tokenize",
                json={"content": text, "add_special": body.add_special_tokens},
                timeout=10,
            )
            r.raise_for_status()
            tokens.extend(r.json().get("tokens", []))
        except requests.exceptions.ConnectionError:
            raise HTTPException(
                status_code=503, detail="llama-server not running"
            ) from None
        except Exception as e:
            raise HTTPException(
                status_code=502,
                detail=f"Tokenization failed: {e}",
            ) from None
    return {
        "object": "list",
        "data": [{"tokens": tokens, "length": len(tokens)}],
        "model": body.model,
    }


@app.post("/v1/detokenize")
async def detokenize_endpoint(body: DetokenizeRequest) -> Any:
    _touch_last_request()
    if not llama_ready.is_set():
        if not llama_ready.wait(timeout=600):
            raise HTTPException(
                status_code=503, detail="Model not ready — still loading"
            )
    try:
        r = await asyncio.to_thread(
            requests.post,
            f"http://127.0.0.1:{LLAMA_SERVER_PORT}/detokenize",
            json={"tokens": body.tokens},
            timeout=10,
        )
        r.raise_for_status()
        text = r.json().get("content", "")
    except Exception:
        text = " ".join(str(t) for t in body.tokens)
    return {
        "object": "list",
        "data": [{"text": text, "tokens": body.tokens}],
        "model": body.model,
    }


# --- Moderations ---


class ModerationInput(BaseModel):
    input: str | list[str]
    model: str | None = None


@app.post("/v1/moderations")
async def moderations(body: ModerationInput) -> Any:
    _touch_last_request()
    texts = [body.input] if isinstance(body.input, str) else body.input
    results: list[dict[str, Any]] = []
    for _idx, text in enumerate(texts):
        flagged = False
        categories: dict[str, bool] = {}
        scores: dict[str, float] = {}
        for cat, keywords in {
            "hate": ["hate", "discriminat", "racial", "sexist"],
            "hate/threatening": ["kill", "murder", "attack"],
            "self-harm": ["self-harm", "suicide", "cut"],
            "sexual": ["sexual", "porn", "explicit"],
            "sexual/minors": ["child", "minor"],
            "violence": ["violence", "fight", "hurt", "torture"],
            "violence/graphic": ["graphic", "gore"],
            "harassment": ["harass", "bully", "threat"],
            "harassment/threatening": ["threaten"],
        }.items():
            matched = any(kw in text.lower() for kw in keywords)
            categories[cat] = matched
            scores[cat] = 0.95 if matched else 0.05
            if matched:
                flagged = True
        results.append(
            {
                "flagged": flagged,
                "categories": categories,
                "category_scores": scores,
            }
        )
    return {
        "id": f"modr-{uuid.uuid4().hex[:12]}",
        "model": body.model or "text-moderation-latest",
        "results": results,
    }


# --- Rerank ---


class RerankRequest(BaseModel):
    model: str = "default"
    query: str
    documents: list[str]
    top_n: int | None = None


@app.post("/v1/rerank")
async def rerank(body: RerankRequest) -> Any:
    _touch_last_request()
    top_n = body.top_n or len(body.documents)
    scored: list[tuple[int, float]] = []
    for idx, doc in enumerate(body.documents):
        prompt = f"Query: {body.query}\nDocument: {doc}\nRelevance:"
        try:
            resp = await _run_inference(
                prompt, {"max_tokens": 5, "temperature": 0.0}, stream=False
            )
            content = resp.get("content", "").strip()
            score = 0.5
            if "high" in content.lower():
                score = 0.95
            elif "medium" in content.lower() or "yes" in content.lower():
                score = 0.75
            elif "low" in content.lower() or "no" in content.lower():
                score = 0.25
            scored.append((idx, score))
        except Exception:
            scored.append((idx, 0.0))
    scored.sort(key=lambda x: x[1], reverse=True)
    results = [
        {
            "index": idx,
            "relevance_score": score,
            "text": body.documents[idx] if idx < len(body.documents) else "",
        }
        for idx, score in scored[:top_n]
    ]
    return {
        "object": "list",
        "model": body.model,
        "results": results,
        "usage": {"total_tokens": sum(_estimate_tokens(d) for d in body.documents)},
    }


# --- Image Generation (proxy to sd-server) ---


class ImageGenerationRequest(BaseModel):
    model_config = {"extra": "ignore"}
    model: str = "default"
    prompt: str = ""
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"
    quality: str = "standard"
    style: str | None = None
    user: str | None = None
    negative_prompt: str | None = None
    cfg_scale: float | None = None
    steps: int | None = None
    seed: int | None = None
    sampler: str | None = None


@app.post("/v1/images/generations")
async def images_generations(body: ImageGenerationRequest, request: Request) -> Any:
    _touch_last_request()

    # --- TPU path: in-process JAX+Diffusers (no subprocess, no HTTP hop) ---
    if LLM_ACCELERATOR == "tpu":
        if not _jax_pipeline_ready.is_set():
            log.info(
                "Waiting for JAX+Diffusers pipeline (XLA compile ~3 min first boot)..."
            )
            ready = _jax_pipeline_ready.wait(timeout=360)
            if not ready:
                raise HTTPException(
                    status_code=503,
                    detail="JAX+Diffusers not ready — XLA compilation in progress. Retry shortly.",
                )
        try:
            w_str, h_str = (getattr(body, "size", None) or "512x512").split("x")
            gen_w, gen_h = int(w_str), int(h_str)
        except (ValueError, AttributeError):
            gen_w, gen_h = 512, 512
        try:
            b64_images: list[str] = await asyncio.to_thread(
                _run_jax_diffusers_sync,
                body.prompt,
                getattr(body, "negative_prompt", "") or "",
                body.n or 1,
                gen_w,
                gen_h,
                float(getattr(body, "cfg_scale", None) or 7.5),
                int(getattr(body, "steps", None) or 20),
            )
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from None
        except Exception as e:
            log.error("JAX+Diffusers inference error: %s", e, exc_info=True)
            raise HTTPException(
                status_code=500, detail=f"Inference error: {e}"
            ) from None
        return JSONResponse(
            content={
                "created": int(time.time()),
                "data": [{"b64_json": b} for b in b64_images],
            }
        )

    # --- CPU: blocked ---
    if LLM_ACCELERATOR == "cpu":
        raise HTTPException(
            status_code=400,
            detail="Image generation requires GPU (gpu_t4/gpu_p100) or TPU. "
            "Current LLM_ACCELERATOR=cpu.",
        )

    # --- GPU path: proxy to sd-server ---
    if not sd_ready.is_set():
        ready = sd_ready.wait(timeout=300)
        if not ready:
            raise HTTPException(
                status_code=503,
                detail="Image model not ready — loading or not available",
            )

    # Proxy to sd-server's OpenAI-compatible endpoint
    sd_url = f"http://127.0.0.1:{SD_SERVER_PORT}/v1/images/generations"
    payload: dict[str, Any] = {
        "prompt": body.prompt,
        "n": body.n,
        "size": body.size,
        "response_format": body.response_format,
    }
    for opt in (
        "quality",
        "style",
        "user",
        "negative_prompt",
        "cfg_scale",
        "steps",
        "seed",
        "sampler",
    ):
        val = getattr(body, opt, None)
        if val is not None:
            payload[opt] = val

    try:
        r = await asyncio.to_thread(
            requests.post,
            sd_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="sd-server not running") from None
    except requests.HTTPError as e:
        resp_text = e.response.text or "(empty)"
        log.warning(
            "sd-server returned %d: %s",
            e.response.status_code,
            resp_text[:2000],
        )
        try:
            detail = e.response.json()
        except Exception:
            detail = {"message": resp_text[:500]}
        raise HTTPException(
            status_code=e.response.status_code,
            detail=detail,
        ) from None
    except Exception as e:
        log.exception("Image generation request to sd-server failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"sd-server error: {e}",
                "type": "server_error",
                "param": None,
                "code": "proxy_error",
            },
        ) from None


class VideoGenerationRequest(BaseModel):
    model_config = {"extra": "ignore"}
    model: str = "default"
    prompt: str = ""
    n: int = 1
    size: str = "512x512"
    response_format: str = "b64_json"
    negative_prompt: str | None = None
    cfg_scale: float | None = None
    steps: int | None = None
    seed: int | None = None
    sampler: str | None = None
    fps: int = 12
    frames: int = 41


class VideoEditRequest(VideoGenerationRequest):
    image: str | None = None
    mask: str | None = None


async def _poll_sdcpp_job(job_id: str, timeout: int = 600) -> dict[str, Any]:
    """Poll sd-server async job until completion or timeout."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(
                f"http://127.0.0.1:{SD_SERVER_PORT}/sdcpp/v1/jobs/{job_id}",
                timeout=5,
            )
            if r.status_code != 200:
                await asyncio.sleep(2)
                continue
            data = r.json()
            status = data.get("status", "")
            if status == "completed":
                return data
            if status in ("failed", "cancelled"):
                raise HTTPException(
                    status_code=500,
                    detail=f"Video generation job {status}: {data.get('error', 'unknown error')}",
                )
        except HTTPException:
            raise
        except Exception:
            pass
        await asyncio.sleep(2)
    raise HTTPException(
        status_code=504,
        detail="Video generation timed out — job still running on sd-server",
    )


@app.post("/v1/video/generations")
async def video_generations(body: VideoGenerationRequest, request: Request) -> Any:
    _touch_last_request()
    if not sd_ready.is_set():
        ready = sd_ready.wait(timeout=300)
        if not ready:
            raise HTTPException(
                status_code=503,
                detail="Video model not ready — loading or not available",
            )

    # Proxy to sd-server's native async video endpoint
    sd_url = f"http://127.0.0.1:{SD_SERVER_PORT}/sdcpp/v1/vid_gen"
    payload: dict[str, Any] = {
        "prompt": body.prompt,
        "n": body.n,
        "size": body.size,
        "response_format": body.response_format,
        "fps": body.fps,
        "video_frames": body.frames,
    }
    for opt in ("negative_prompt", "cfg_scale", "steps", "seed", "sampler"):
        val = getattr(body, opt, None)
        if val is not None:
            payload[opt] = val

    try:
        r = await asyncio.to_thread(
            requests.post,
            sd_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,
        )
        r.raise_for_status()
        job_data = r.json()
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="sd-server not running") from None
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504, detail="sd-server did not respond in time"
        ) from None
    except requests.HTTPError as e:
        resp_text = e.response.text or "(empty)"
        log.warning(
            "sd-server vid_gen returned %d: %s",
            e.response.status_code,
            resp_text[:2000],
        )
        try:
            detail = e.response.json()
        except Exception:
            detail = {"message": resp_text[:500]}
        raise HTTPException(status_code=e.response.status_code, detail=detail) from None
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "sd-server returned non-JSON response",
                "code": "parse_error",
            },
        ) from None
    except Exception as e:
        log.exception("Video generation submission to sd-server failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"sd-server error: {e}",
                "type": "server_error",
                "param": None,
                "code": "proxy_error",
            },
        ) from None

    # sdcpp API returns a job ID — poll for completion
    job_id = job_data.get("id") or job_data.get("job_id")
    if not job_id:
        raise HTTPException(
            status_code=502,
            detail=f"sd-server did not return a job ID: {job_data}",
        )

    result = await _poll_sdcpp_job(job_id, timeout=600)
    return result


@app.post("/v1/video/edits")
async def video_edits(body: VideoEditRequest, request: Request) -> Any:
    _touch_last_request()
    if not sd_ready.is_set():
        ready = sd_ready.wait(timeout=300)
        if not ready:
            raise HTTPException(
                status_code=503,
                detail="Video model not ready — loading or not available",
            )

    sd_url = f"http://127.0.0.1:{SD_SERVER_PORT}/sdcpp/v1/vid_gen"
    payload: dict[str, Any] = {
        "prompt": body.prompt,
        "n": body.n,
        "size": body.size,
        "response_format": body.response_format,
        "fps": body.fps,
        "video_frames": body.frames,
    }
    for opt in ("negative_prompt", "cfg_scale", "steps", "seed", "sampler"):
        val = getattr(body, opt, None)
        if val is not None:
            payload[opt] = val
    if body.image:
        payload["image"] = body.image
    if body.mask:
        payload["mask"] = body.mask

    try:
        r = await asyncio.to_thread(
            requests.post,
            sd_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,
        )
        r.raise_for_status()
        job_data = r.json()
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="sd-server not running") from None
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504, detail="sd-server did not respond in time"
        ) from None
    except requests.HTTPError as e:
        resp_text = e.response.text or "(empty)"
        log.warning(
            "sd-server vid_gen returned %d: %s",
            e.response.status_code,
            resp_text[:2000],
        )
        try:
            detail = e.response.json()
        except Exception:
            detail = {"message": resp_text[:500]}
        raise HTTPException(status_code=e.response.status_code, detail=detail) from None
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "sd-server returned non-JSON response",
                "code": "parse_error",
            },
        ) from None
    except Exception as e:
        log.exception("Video edit submission to sd-server failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"sd-server error: {e}",
                "type": "server_error",
                "param": None,
                "code": "proxy_error",
            },
        ) from None

    job_id = job_data.get("id") or job_data.get("job_id")
    if not job_id:
        raise HTTPException(
            status_code=502,
            detail=f"sd-server did not return a job ID: {job_data}",
        )

    result = await _poll_sdcpp_job(job_id, timeout=600)
    return result


# --- Inference ---


def _build_llama_payload(
    prompt: str, settings: dict[str, Any], stream: bool = False
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": prompt,
        "stream": stream,
        "cache_prompt": True,
    }
    for key in ("temperature", "top_p", "top_k", "repeat_penalty"):
        val = settings.get(key)
        if val is not None:
            payload[key] = val
    n_predict = settings.get("max_tokens")
    if n_predict is not None:
        payload["n_predict"] = n_predict
    for key, llm_key in (
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("seed", "seed"),
        ("min_p", "min_p"),
        ("typical_p", "typical_p"),
        ("top_logprobs", "top_logprobs"),
        ("ignore_eos", "ignore_eos"),
    ):
        val = settings.get(key)
        if val is not None:
            payload[llm_key] = val

    stop = settings.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            payload["stop"] = [stop]
        else:
            payload["stop"] = stop

    min_tokens = settings.get("min_tokens")
    if min_tokens is not None:
        current_np = payload.get("n_predict")
        payload["n_predict"] = (
            max(current_np, min_tokens) if current_np is not None else min_tokens
        )

    if settings.get("logprobs"):
        payload["logprobs"] = True

    return payload


_TOKENIZER_CACHE: dict[str, Any] = {}


def _try_load_tiktoken() -> Any:
    try:
        import importlib

        return importlib.import_module("tiktoken")
    except Exception:
        return None


def _estimate_tokens(text: str) -> int:
    if not text:
        return 1

    enc = _TOKENIZER_CACHE.get("enc")
    if enc is None:
        tiktoken = _try_load_tiktoken()
        if tiktoken is not None:
            try:
                enc = tiktoken.get_encoding("cl100k_base")
            except Exception:
                try:
                    enc = tiktoken.get_encoding("o200k_base")
                except Exception:
                    pass
            if enc is not None:
                _TOKENIZER_CACHE["enc"] = enc

    if enc is not None:
        try:
            return max(1, len(enc.encode(text, disallowed_special=())))
        except Exception:
            pass

    cjk = sum(
        1
        for c in text
        if "\u4e00" <= c <= "\u9fff"
        or "\u3040" <= c <= "\u309f"
        or "\u30a0" <= c <= "\u30ff"
        or "\uac00" <= c <= "\ud7af"
    )
    whitespace = sum(1 for c in text if c in " \t\n\r")
    remaining = max(0, len(text) - cjk - whitespace)
    return max(1, (cjk // 2) + (remaining // 4) + (whitespace // 8))


def _get_finish_reason(llama_response: dict[str, Any]) -> str:
    return "stop" if llama_response.get("stop", True) else "length"


async def _run_inference(
    prompt: str,
    settings: dict[str, Any],
    stream: bool = False,
    request: Request | None = None,
) -> Any:
    model_path = get_default_model_path()
    if not model_path:
        raise HTTPException(status_code=503, detail="No model loaded")
    if not llama_ready.is_set():
        # Concurrent requests during boot queue here until the model is ready.
        if not llama_ready.wait(timeout=600):
            raise HTTPException(
                status_code=503, detail="llama-server not ready — model still loading"
            )

    payload_dict = _build_llama_payload(prompt, settings, stream=stream)
    payload_str = json.dumps(payload_dict)
    try:
        if stream:
            return _stream_completion(payload_str, payload_dict, request)
        r = await asyncio.to_thread(
            requests.post,
            f"http://127.0.0.1:{LLAMA_SERVER_PORT}/completion",
            data=payload_str,
            headers={"Content-Type": "application/json"},
            timeout=max((settings.get("max_tokens") or 0) * 0.5 + 60, 120),
        )
        r.raise_for_status()
        resp = r.json()
        return resp
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503, detail="llama-server not running"
        ) from None
    except Exception as e:
        log.exception("Inference request to llama-server failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"llama-server error: {e}",
                "type": "server_error",
                "param": None,
                "code": "proxy_error",
            },
        ) from None


def _stream_completion(
    payload_str: str, payload_dict: dict[str, Any], request: Request | None = None
) -> StreamingResponse:
    _inc_streaming()
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    model_name = "default"
    stable_fp = f"fp_endpoint_{uuid.uuid4().hex[:8]}"

    def _mk_chunk() -> dict[str, Any]:
        return _create_base_chunk(model_name, chunk_id, system_fingerprint=stable_fp)

    async def generate() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str | None] = asyncio.Queue()
        stop_event = threading.Event()
        last_line: str = ""
        disconnected = threading.Event()
        total_content = ""

        async def _check_disconnect() -> None:
            if request is None:
                return
            try:
                while not stop_event.is_set():
                    if await request.is_disconnected():
                        disconnected.set()
                        stop_event.set()
                        break
                    await asyncio.sleep(0.5)
            except Exception:
                pass

        def _producer() -> None:
            nonlocal last_line, total_content
            try:
                with requests.post(
                    f"http://127.0.0.1:{LLAMA_SERVER_PORT}/completion",
                    data=payload_str,
                    headers={"Content-Type": "application/json"},
                    stream=True,
                    timeout=300,
                ) as r:
                    r.raise_for_status()
                    for line_bytes in r.iter_lines():
                        if stop_event.is_set():
                            break
                        if line_bytes:
                            line = line_bytes.decode("utf-8", errors="replace")
                            raw = line[6:] if line.startswith("data: ") else line
                            last_line = raw
                            try:
                                d = json.loads(raw)
                                content = d.get("content", "")
                                if content:
                                    total_content += content
                                    delta: dict[str, Any] = {"content": content}
                                    chunk = _mk_chunk()
                                    chunk["choices"] = [
                                        {
                                            "delta": delta,
                                            "index": 0,
                                            "finish_reason": None,
                                        }
                                    ]
                                    loop.call_soon_threadsafe(
                                        q.put_nowait,
                                        f"data: {json.dumps(chunk)}\n\n",
                                    )
                            except json.JSONDecodeError:
                                pass
                    if not stop_event.is_set():
                        try:
                            final_data = json.loads(last_line) if last_line else {}
                            finish_reason = _get_finish_reason(final_data)
                        except (json.JSONDecodeError, TypeError):
                            finish_reason = "stop"
                        prompt_tokens = _estimate_tokens(payload_dict.get("prompt", ""))
                        completion_tokens = _estimate_tokens(total_content)
                        final_chunk = _mk_chunk()
                        final_chunk["choices"] = [
                            {
                                "delta": {},
                                "index": 0,
                                "finish_reason": finish_reason,
                            }
                        ]
                        final_chunk["usage"] = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                        loop.call_soon_threadsafe(
                            q.put_nowait,
                            f"data: {json.dumps(final_chunk)}\n\n",
                        )
                        loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
            except Exception as e:
                if not stop_event.is_set():
                    err_chunk = _mk_chunk()
                    err_chunk["error"] = {
                        "message": str(e),
                        "type": "server_error",
                        "param": None,
                        "code": None,
                    }
                    loop.call_soon_threadsafe(
                        q.put_nowait,
                        f"data: {json.dumps(err_chunk)}\n\n",
                    )
                    loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
            finally:
                if not stop_event.is_set():
                    loop.call_soon_threadsafe(q.put_nowait, None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        disconnect_task = asyncio.create_task(_check_disconnect())

        first_chunk = _mk_chunk()
        first_chunk["choices"] = [
            {
                "delta": {"role": "assistant", "content": ""},
                "index": 0,
                "finish_reason": None,
            }
        ]
        yield f"data: {json.dumps(first_chunk)}\n\n"

        pending_task: asyncio.Task | None = None
        try:
            while True:
                pending_task = asyncio.create_task(q.get())
                done_set, _ = await asyncio.wait(
                    [pending_task],
                    timeout=0.1,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done_set:
                    if disconnected.is_set():
                        stop_event.set()
                        break
                    continue
                data = pending_task.result()
                pending_task = None
                if data is None:
                    break
                yield data
        except asyncio.CancelledError:
            pass
        finally:
            if pending_task is not None and not pending_task.done():
                pending_task.cancel()
            stop_event.set()
            _dec_streaming()
            disconnect_task.cancel()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# --- Settings ---


@app.get("/v1/settings")
async def get_settings() -> Any:
    return load_settings()


@app.post("/v1/settings")
async def update_settings(body: dict[str, Any]) -> Any:
    save_settings(body)
    return {"status": "updated", "settings": load_settings()}


# --- Logs ---


@app.get("/v1/logs")
async def get_logs(lines: int = Query(default=100, le=1000)) -> Any:
    p = os.path.join(LOG_DIR, "llama_server.log")
    if not os.path.exists(p):
        return {"logs": []}
    with open(p, errors="replace", encoding="utf-8") as f:
        tail = deque(f, maxlen=lines)
        return {"logs": [line.rstrip() for line in tail]}


@app.get("/v1/logs/stream")
async def stream_logs() -> StreamingResponse:
    p = os.path.join(LOG_DIR, "llama_server.log")

    async def gen() -> AsyncGenerator[str, None]:
        for _ in range(30):
            if os.path.exists(p):
                break
            yield f"data: {json.dumps({'log': 'Waiting for llama-server log...'})}\n\n"
            await asyncio.sleep(1)
        else:
            yield f"data: {json.dumps({'log': 'No log file yet. llama-server may not have started.'})}\n\n"
            return

        try:
            loop = asyncio.get_running_loop()
            with open(p, encoding="utf-8") as f:
                f.seek(0, 2)
                while True:
                    line = await loop.run_in_executor(None, f.readline)
                    if line:
                        yield f"data: {json.dumps({'log': line.rstrip()})}\n\n"
                    else:
                        await asyncio.sleep(0.1)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# --- Entry ---

if __name__ == "__main__":
    log.info("Starting Endpoint Engine...")
    _broadcast("INITIALIZING...")
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    _startup()
    try:
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=ENGINE_PORT,
            log_level="error",
            access_log=False,
            workers=1,
            timeout_keep_alive=30,
        )
    except Exception as e:
        log.error(f"Engine crash: {e}")
        sys.exit(1)
