# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""Endpoint CLI — all command implementations."""

import concurrent.futures
import csv
import json
import os
import secrets
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import requests

from endpoint import __version__
from endpoint.core import (
    KAGGLE_ACCELERATOR_MAP,
    KAGGLE_QUOTA_HOURS,
    MAX_MODEL_SIZE_GB,
    MAX_PARAMS_B_CPU,
    MAX_PARAMS_B_GPU,
    MAX_PARAMS_B_GPU_P100,
    MAX_PARAMS_B_TPU,
    NGL_DEFAULTS,
    TENSOR_SPLIT_DEFAULTS,
    Config,
    VPSClient,
    check_proxy_health,
    clear_cached_apikey,
    clear_cached_endpoint,
    console,
    display_endpoint,
    get_kaggle_token,
    get_kernel_errors,
    get_kernel_status,
    get_tunnel_url,
    load_cached_apikey,
    load_cached_endpoint,
    register_tunnel_with_proxy,
    require_kaggle_cli,
    resolve_kaggle_username,
    resolve_tunnel_url,
    resolve_vps_url,
    save_cached_apikey,
    save_cached_endpoint,
    send_kill_signal,
    stream_signals,
    unregister_tunnel_from_proxy,
    validate_models_list,
)
from endpoint.kaggle_dataset import (
    delete_kaggle_dataset,
    get_model_codename,
    list_community_models,
    list_kaggle_models,
)

_HF_MODEL_TYPE_MAP: dict[str, str] = {
    "text-generation": "text",
    "text-generation-with-past": "text",
    "text-classification": "text",
    "token-classification": "text",
    "question-answering": "text",
    "summarization": "text",
    "translation": "text",
    "fill-mask": "text",
    "text2text-generation": "text",
    "conversational": "text",
    "sentence-similarity": "embeddings",
    "feature-extraction": "embeddings",
    "image-classification": "image",
    "image-to-text": "image",
    "text-to-image": "image",
    "image-text-to-text": "multimodal",
    "image-segmentation": "image",
    "object-detection": "image",
    "zero-shot-image-classification": "image",
    "document-question-answering": "multimodal",
    "visual-question-answering": "multimodal",
    "automatic-speech-recognition": "voice",
    "text-to-speech": "voice",
    "audio-to-audio": "voice",
    "audio-classification": "voice",
    "video-classification": "video",
    "text-to-video": "video",
    "image-to-video": "video",
    "video-to-video": "video",
    "reinforcement-learning": "other",
    "tabular-regression": "other",
    "tabular-classification": "other",
}

_USER_AGENT = f"endpoint-cli/{__version__}"


def _resolve_and_write_username(config: Config) -> None:
    token = get_kaggle_token()
    if token:
        username = resolve_kaggle_username(token)
        if username:
            config.kaggle_username = username
            config.write()
            console.ok(f"Kaggle username resolved: [cyan]{username}[/]")


def _check_proxy_before_boot(config: Config) -> None:
    """Run proxy health check before boot and display status."""
    if not config.proxy_enabled or not config.proxy_url:
        return
    console.header("PROXY HEALTH")
    healthy, detail = check_proxy_health(config.proxy_url)
    if healthy:
        console.ok(f"Proxy healthy — {detail}")
    else:
        console.warn(f"Proxy check: {detail}")
        console.dim(
            "  Boot will continue. Run 'uv run cloudflare-deploy' to fix proxy."
        )
    print()


def _fetch_raw_config_ctx(repo_id: str) -> int | None:
    """Fetch context_length from a HuggingFace repo's raw config.json.

    Downloads ``https://huggingface.co/{repo_id}/raw/main/config.json``
    and looks for ``max_position_embeddings``, ``n_positions``, or
    ``n_ctx``.

    Returns ``None`` if the file can't be read or none of those keys
    are found.
    """
    try:
        resp = requests.get(
            f"https://huggingface.co/{repo_id}/raw/main/config.json",
            timeout=10,
            headers={"User-Agent": _USER_AGENT},
        )
        if resp.status_code != 200:
            return None
        cfg = resp.json()
        if not isinstance(cfg, dict):
            return None
        ctx = (
            cfg.get("max_position_embeddings")
            or cfg.get("n_positions")
            or cfg.get("n_ctx")
        )
        return int(ctx) if ctx else None
    except Exception:
        return None


def _fetch_hf_model_info(repo_id: str) -> dict[str, Any]:
    """Fetch model metadata and GGUF file list from HuggingFace API.

    Returns a dict with optional keys:
      name            — str, user-friendly model name or repo_id
      context_length  — int, from model config (searched in order: HF gguf
                        field → HF config → raw config.json → base model
                        config.json)
      params_b        — float, parameter count in billions
      type_label      — str: text/image/embeddings/voice/video/multimodal/other
      architecture    — str, GGUF architecture (e.g. llama, qwen2, mistral)
      gguf_files      — list[dict] with filename/size/size_gb
    Returns empty dict on any failure.
    """
    result: dict[str, Any] = {}
    try:
        resp = requests.get(
            f"https://huggingface.co/api/models/{repo_id}",
            timeout=10,
            headers={"User-Agent": _USER_AGENT},
        )
        if resp.status_code != 200:
            return result
        data = resp.json()
    except Exception:
        return result

    # User-friendly display name
    card_data = data.get("cardData") or {}
    result["name"] = card_data.get("title") or data.get("modelId", repo_id)

    # ── GGUF-specific metadata (most reliable for GGUF repos) ──
    gguf_meta = data.get("gguf")
    if isinstance(gguf_meta, dict):
        ctx = gguf_meta.get("context_length")
        if ctx:
            result["context_length"] = int(ctx)
        arch = gguf_meta.get("architecture")
        if arch:
            result["architecture"] = arch
        total_params = gguf_meta.get("total")
        if total_params:
            result["params_b"] = round(total_params / 1e9, 2)

    # ── Fallback: HF API config field ──────────────────────────
    if "context_length" not in result:
        config_data = data.get("config") or {}
        if isinstance(config_data, dict):
            ctx = (
                config_data.get("max_position_embeddings")
                or config_data.get("n_positions")
                or config_data.get("n_ctx")
                or 0
            )
            if ctx:
                result["context_length"] = int(ctx)

            if "params_b" not in result:
                raw_params = config_data.get(
                    "num_parameter", config_data.get("num_parameters")
                )
                if raw_params:
                    result["params_b"] = float(raw_params)

    # ── Fallback: repo's own raw config.json ───────────────────
    if "context_length" not in result:
        raw_ctx = _fetch_raw_config_ctx(repo_id)
        if raw_ctx:
            result["context_length"] = raw_ctx

    # ── Fallback: base model's raw config.json ──────────────────
    if "context_length" not in result:
        base_model = (
            card_data.get("base_model") if isinstance(card_data, dict) else None
        )
        if base_model and isinstance(base_model, str):
            base_ctx = _fetch_raw_config_ctx(base_model)
            if base_ctx:
                result["context_length"] = base_ctx

    pipeline_tag = data.get("pipeline_tag", "")
    result["type_label"] = _HF_MODEL_TYPE_MAP.get(pipeline_tag, pipeline_tag or "text")

    siblings = data.get("siblings") or []
    gguf_files = []
    no_size: list[str] = []
    for sib in siblings:
        rfilename = sib.get("rfilename", "")
        if rfilename.endswith(".gguf"):
            size = sib.get("size", 0)
            if size:
                gguf_files.append(
                    {
                        "filename": rfilename,
                        "size": size,
                        "size_gb": round(size / (1024**3), 2),
                    }
                )
            else:
                no_size.append(rfilename)

    if no_size:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _head_size(fn: str) -> tuple[str, int]:
            try:
                r = requests.head(
                    f"https://huggingface.co/{repo_id}/resolve/main/{fn}",
                    timeout=10,
                    allow_redirects=True,
                )
                if r.status_code == 200:
                    cl = r.headers.get("Content-Length")
                    if cl:
                        return fn, int(cl)
            except Exception:
                pass
            return fn, 0

        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = {pool.submit(_head_size, fn): fn for fn in no_size}
            for fut in as_completed(futs):
                fn, size = fut.result()
                gguf_files.append(
                    {
                        "filename": fn,
                        "size": size,
                        "size_gb": round(size / (1024**3), 2) if size else 0,
                    }
                )

    gguf_files.sort(key=lambda x: x["filename"])
    result["gguf_files"] = gguf_files

    # Last-resort: parse params from repo_id
    if "params_b" not in result:
        import re as _re

        m = _re.search(r"(\d+(?:\.\d+)?)\s*[Bb]", repo_id)
        if m:
            try:
                result["params_b"] = float(m.group(1))
            except ValueError:
                pass

    return result


def _fetch_gguf_ctx_from_hf_header(repo_id: str, filename: str) -> int | None:  # noqa: PLR0911
    """Fetch context_length directly from GGUF file header on HuggingFace.

    Downloads only the first 16 KB of the GGUF file via an HTTP Range
    request and parses the binary GGUF metadata to find
    ``llama.context_length`` (or equivalent for any architecture).

    Returns ``None`` if the file can't be read, has no ``context_length``
    key, or any error occurs.
    """
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    try:
        resp = requests.get(
            url,
            headers={
                "User-Agent": _USER_AGENT,
                "Range": "bytes=0-16384",
            },
            timeout=15,
        )
        if resp.status_code not in (200, 206) or len(resp.content) < 4:
            return None

        data = resp.content
        magic = struct.unpack("<I", data[0:4])[0]
        if magic != 0x46554747:  # "GGUF" LE
            return None

        # ── Walk the GGUF metadata key-value pairs ──────────────
        t_u8, t_i8, t_u16, t_i16 = 0, 1, 3, 4
        t_i32, t_u32 = 5, 6
        t_f32, t_f64 = 2, 14
        t_bool, t_str, t_arr = 7, 8, 12

        off = 4  # skip magic
        off += 4  # version (u32)
        off += 8  # tensor_count (u64)
        metadata_count = struct.unpack("<Q", data[off : off + 8])[0]
        off += 8

        for _ in range(metadata_count):
            key_len = struct.unpack("<Q", data[off : off + 8])[0]
            off += 8
            key = data[off : off + key_len].decode("utf-8", errors="replace")
            off += key_len

            value_type = struct.unpack("<I", data[off : off + 4])[0]
            off += 4

            if value_type in (t_u32, t_i32):
                val = struct.unpack(
                    "<I" if value_type == t_u32 else "<i", data[off : off + 4]
                )[0]
                off += 4
                if "context_length" in key:
                    return int(val)

            elif value_type in (t_u16, t_i16):
                off += 2
            elif value_type in (t_u8, t_i8, t_bool):
                off += 1
            elif value_type in (t_f32,):
                off += 4
            elif value_type in (t_f64,):
                off += 8
            elif value_type == t_str:
                str_len = struct.unpack("<Q", data[off : off + 8])[0]
                off += 8 + str_len
            elif value_type == t_arr:
                element_type = struct.unpack("<I", data[off : off + 4])[0]
                arr_len = struct.unpack("<Q", data[off + 4 : off + 12])[0]
                off += 12
                if "context_length" in key:
                    return None
                for _ in range(arr_len):
                    if element_type in (t_u32, t_i32):
                        off += 4
                    elif element_type == t_str:
                        el_len = struct.unpack("<Q", data[off : off + 8])[0]
                        off += 8 + el_len
                    else:
                        return None
            else:
                return None

        return None
    except Exception:
        return None


def _prompt_in_box(
    label: str,
    key: str,
    default: Any,
    range_str: str = "",
    box_width: int = 50,
) -> Any:
    """Prompt for a value inside a cyan-bordered box with optional range.
    box_width = interior width (between vertical borders).
    Total visual width = box_width + 2 (borders) + 2 (left margin).
    """
    # ── Top border: ┌─ title ──────────────────┐ ──
    title = f" {label} " + (f"({range_str}) " if range_str else "")
    pad = box_width - len(title) - 2
    top = "\u250c\u2500" + title + "\u2500" + "\u2500" * max(0, pad) + "\u2510"
    console.print(f"  {top}", style="cyan")

    # ── Default line: │  Default: value         │ ──
    content = f"  Default: {default}"
    pad = box_width - len(content)
    console.print(f"  \u2502{content}" + " " * max(0, pad) + "\u2502", style="cyan")

    # ── Input line: │  Value [default]: _      │ ──
    prompt_text = f"  Value [{default}]: "
    padding = box_width - len(prompt_text)
    # Write directly to raw stdout to avoid Rich processing for cursor control.
    # Full line (including right border) then \r + partial prompt so input
    # appears at the right position with the right border staying visible.
    _raw = sys.__stdout__ or sys.stdout
    _cyan = "\033[36m"
    _rst = "\033[0m"
    full = f"{_cyan}  \u2502{prompt_text}" + " " * max(0, padding) + f"\u2502{_rst}"
    partial = f"\r{_cyan}  \u2502{prompt_text}{_rst}"
    _raw.write(full + partial)
    _raw.flush()
    try:
        val = input().strip()
    except EOFError:
        val = ""
    except KeyboardInterrupt:
        raise
    finally:
        bottom = "\u2514" + "\u2500" * box_width + "\u2518"
        console.print(f"  {bottom}", style="cyan")
        print()

    if val == "":
        return default
    try:
        return int(val) if isinstance(default, int) else float(val)
    except ValueError:
        console.warn(f"Invalid value for {key}, using default: {default}")
        return default


def _display_cached_datasets_section(
    community_user: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """List community/Kaggle datasets and return model lists + option offset."""
    community_models: list[dict[str, Any]] = []
    if community_user:
        community_models = list_community_models(community_user)
    kaggle_models = list_kaggle_models()

    option_offset = 1
    print()
    if community_models:
        console.dim(
            f"  Community models from [cyan]{community_user}[/] — zero download time."
        )
        print()
        for i, cm in enumerate(community_models):
            console.print(f"  [green]{i + 1}[/]) {cm['title']}  ({cm['size']})")
        option_offset += len(community_models)
        print()

    if kaggle_models:
        label = (
            "Your own Kaggle Datasets"
            if community_models
            else "Already uploaded as Kaggle Dataset"
        )
        console.dim(f"  {label} — zero download time.")
        print()
        for i, km in enumerate(kaggle_models):
            num = option_offset + i
            console.print(f"  [green]{num}[/]) {km['title']}  ({km['size']})")
        option_offset += len(kaggle_models)
        print()
    elif not community_models:
        console.dim(
            "  No Kaggle Datasets cached locally yet.\n"
            "  (First boot with a model auto-creates one — instant on subsequent boots.)"
        )
        print()

    return community_models, kaggle_models, option_offset


def _handle_cached_selection(
    k_choice: str,
    community_models: list[dict[str, Any]],
    kaggle_models: list[dict[str, Any]],
    community_user: str | None,
    config: Config,
) -> bool:
    """Handle selection of a cached Kaggle/community dataset.
    Returns True if a dataset was selected (caller should return early).
    """
    total = len(kaggle_models) + len(community_models)
    if not (k_choice.isdigit() and 0 < int(k_choice) <= total):
        return False
    idx = int(k_choice) - 1
    if community_models and idx < len(community_models):
        sel = community_models[idx]
        dataset_owner = community_user
    else:
        sel = kaggle_models[idx - len(community_models)]
        dataset_owner = None
    dataset_ref = sel["ref"]
    dataset_owner = dataset_owner or dataset_ref.split("/")[0]
    dataset_name = dataset_ref.split("/")[-1]
    size_display = sel["size"]
    if size_display not in ("N/A", "") and size_display.isdigit():
        size_gb = int(size_display) / (1024**3)
        size_display = f"{size_gb:.2f} GB"
    if dataset_owner != config.kaggle_username:
        config._set(["kaggle_dataset_ref"], dataset_ref)
    config._set(["default_model"], "")
    config._set(["kaggle_dataset"], dataset_name)
    config._set(["model_source"], "kaggle")
    config._set(["default_model_file"], "")
    config.write()
    print()
    console.header("MODEL CONFIGURATION")
    panel_lines = (
        f"  Name:   [cyan]{sel['title']}[/]\n"
        f"  Size:   [cyan]{size_display}[/]\n"
        f"  Source: [cyan]Kaggle Dataset[/] — instant boot from {dataset_ref}"
    )
    console.panel(panel_lines, title="Model Info (Kaggle Dataset)")
    print()
    console.ok("Model sourced from Kaggle Dataset — no download needed.")
    return True


def _select_gguf_interactive(gguf_files: list[dict[str, Any]]) -> str:
    """Prompt user to select a GGUF file from the list, return filename."""
    print()
    console.print("  Available GGUF files:")
    for i, gf in enumerate(gguf_files):
        gb = gf.get("size_gb", 0)
        size_str = f" ({gb} GB)" if gb else " (? GB)"
        console.print(f"    [green]{i + 1}[/]) {gf['filename']}{size_str}")
    print()

    q4km = [g for g in gguf_files if "q4_k_m" in g["filename"].lower()]
    _default_file: str = (
        str(q4km[0]["filename"]) if q4km else str(gguf_files[0]["filename"])
    )
    _default_idx = next(
        (i for i, g in enumerate(gguf_files) if g["filename"] == _default_file),
        0,
    )
    _max = len(gguf_files)
    while True:
        try:
            pick = input(f"  Enter number or filename [{_default_idx + 1}]: ").strip()
        except EOFError:
            pick = ""
        except KeyboardInterrupt:
            raise
        if not pick:
            return _default_file
        if pick.isdigit():
            idx = int(pick) - 1
            if 0 <= idx < _max:
                return str(gguf_files[idx]["filename"])
        matched = [g for g in gguf_files if g["filename"] == pick] if pick else []
        if matched:
            return str(matched[0]["filename"])
        console.warn(
            f"Invalid selection — enter a number 1-{_max} or a filename from the list."
        )
        print()


def _select_upload_gguf(info: dict[str, Any]) -> str:
    """Display HF model info and GGUF file selection filtered by size.
    Skips parameter-limit check — uses file size limit (MAX_MODEL_SIZE_GB)."""
    if not info:
        console.warn("Could not fetch model info from HuggingFace.")
        console.dim("Proceeding with the model ID you entered.")
        return ""

    type_label = info.get("type_label", "text")
    ctx = info.get("context_length")
    console.print(f"  Type:         [cyan]{type_label}[/]")
    if ctx:
        console.print(f"  Context:      [cyan]{ctx:,} tokens[/]")

    gguf_files: list[dict[str, Any]] = info.get("gguf_files", [])
    if not gguf_files:
        console.panel(
            "No GGUF files found in this repository.\n\n"
            "This system requires models in [bold]GGUF format[/].\n\n"
            "Search: [cyan]https://huggingface.co/models?search=gguf[/]",
            title="[red]No GGUF files found[/]",
            border_style="red",
        )
        sys.exit(1)

    filtered = [f for f in gguf_files if f.get("size_gb", 0) <= MAX_MODEL_SIZE_GB]
    skipped = len(gguf_files) - len(filtered)
    if skipped:
        console.dim(f"  Skipped {skipped} file(s) over {MAX_MODEL_SIZE_GB} GB limit.")
    if not filtered:
        console.err(f"All GGUF files exceed {MAX_MODEL_SIZE_GB} GB limit.")

    return _select_gguf_interactive(filtered)


def _process_hf_model_info(
    info: dict[str, Any],
    max_params: float,
    accelerator: str,
) -> str | None:
    """Display HF model info and handle GGUF file selection.
    Returns chosen_file (str) or None if boot cancelled.
    """
    if not info:
        console.warn(
            "Could not fetch model info from HuggingFace (offline or invalid ID)."
        )
        console.dim("Proceeding with the model ID you entered.")
        return ""

    type_label = info.get("type_label", "text")
    ctx = info.get("context_length")
    console.print(f"  Type:         [cyan]{type_label}[/]")
    if ctx:
        console.print(f"  Context:      [cyan]{ctx:,} tokens[/]")

    if type_label in ("image", "video") and accelerator == "cpu":
        print()
        console.panel(
            "[red]Image and video models require a GPU or TPU accelerator.[/]\n\n"
            "[bold]To boot with GPU T4:[/]  [cyan]endpoint -g boot[/]\n"
            "[bold]To boot with GPU P100:[/]  [cyan]endpoint -g boot --p100[/]\n"
            "[bold]To boot with TPU:[/]  [cyan]endpoint -t boot[/]",
            title=f"[red]Model type '{type_label}' not supported in CPU mode[/]",
            border_style="red",
        )
        sys.exit(1)

    if type_label not in ("image", "video", "text"):
        console.warn(
            f"  Model type '{type_label}' may not be supported by pre-built "
            "llama-server binaries.\n"
            "  Requires a bleeding-edge llama.cpp build with the matching backend."
        )

    params_b = info.get("params_b")
    if params_b is not None and params_b > max_params:
        console.warn(
            f"Model has {params_b:.1f}B parameters — exceeds "
            f"{max_params}B limit for {accelerator.upper()} mode."
        )
        try:
            confirm = input("  Proceed anyway? [y/N]: ").strip().lower()
        except EOFError:
            confirm = "n"
        except KeyboardInterrupt:
            raise
        if confirm not in ("y", "yes"):
            print()
            console.warn("Boot cancelled.")
            return None

    gguf_files = info.get("gguf_files", [])
    if gguf_files:
        return _select_gguf_interactive(gguf_files)

    print()
    console.panel(
        "No GGUF files found in this repository.\n\n"
        "This system requires models in [bold]GGUF format[/].\n\n"
        "[bold]Search for GGUF versions at:[/]\n"
        "  [cyan]https://huggingface.co/models?search=gguf[/]\n\n"
        "Common quantizers prefix: [cyan]bartowski/[/], [cyan]mradermacher/[/], etc.",
        title="[red]No GGUF files found[/]",
        border_style="red",
    )
    sys.exit(1)


def _build_and_save_model_config(
    config: Config,
    info: dict[str, Any],
    model_id: str,
    raw: str,
    entry: dict[str, Any] | None,
    accelerator: str,
    chosen_file: str,
) -> None:
    """Display model info panel, build per-model settings, and persist config."""
    print()
    console.header("MODEL CONFIGURATION")

    hf_ctx = info.get("context_length")
    gguf_ctx = None
    if not hf_ctx and chosen_file:
        with console.spinner() as p:
            p.add_task("Reading context length from GGUF header...")
            gguf_ctx = _fetch_gguf_ctx_from_hf_header(model_id, chosen_file)
    ctx = hf_ctx or gguf_ctx
    type_label = info.get("type_label", "unknown")

    model_label = info.get("name", model_id)
    panel_lines = f"  Model: [cyan]{model_label}[/]\n  Type:  [cyan]{type_label}[/]"
    arch = info.get("architecture")
    if arch:
        panel_lines += f"\n  Architecture: [cyan]{arch}[/]"
    if hf_ctx and type_label in ("text", "multimodal", "embeddings"):
        panel_lines += f"\n  Context: [cyan]{hf_ctx:,} tokens[/]"
    elif gguf_ctx and type_label in ("text", "multimodal", "embeddings"):
        panel_lines += f"\n  Context: [cyan]{gguf_ctx:,} tokens[/] (from GGUF header)"
    elif type_label in ("text", "multimodal", "embeddings"):
        panel_lines += "\n  Context: [yellow]auto-detected from GGUF metadata[/]"
    console.panel(panel_lines, title="Model Info (HuggingFace)")
    print()

    new_settings: dict[str, Any] = {}

    if type_label in ("image", "video"):
        if type_label == "video":
            console.dim("  Video generation model detected — showing video parameters.")
        else:
            console.dim("  Image generation model detected — showing image parameters.")
        print()

        new_settings["steps"] = _prompt_in_box(
            "steps",
            "steps",
            20,
            range_str="1 - 150",
        )
        new_settings["cfg_scale"] = _prompt_in_box(
            "cfg_scale",
            "cfg_scale",
            7.0,
            range_str="1.0 - 30.0",
        )
        new_settings["width"] = _prompt_in_box(
            "width",
            "width",
            1024,
            range_str="256 - 2048",
        )
        new_settings["height"] = _prompt_in_box(
            "height",
            "height",
            1024,
            range_str="256 - 2048",
        )

        if type_label == "video":
            new_settings["fps"] = _prompt_in_box(
                "fps",
                "fps",
                12,
                range_str="1 - 60",
            )
            new_settings["frames"] = _prompt_in_box(
                "frames",
                "video_frames",
                41,
                range_str="1 - 500",
            )
            for key, val in new_settings.items():
                config._set(["video", key], val)
            if "sampler" not in new_settings:
                config._set(["video", "sampler"], "euler")
        else:
            for key, val in new_settings.items():
                config._set(["image", key], val)
            config._set(["image", "sampler"], "euler")
    else:
        ctx_default = ctx if ctx else 0
        ctx_label = "context_length"
        ctx_range = f"512 - {ctx_default}" if ctx else "0 = auto-detect from GGUF"
        new_settings["context_length"] = _prompt_in_box(
            ctx_label,
            "context_length",
            ctx_default,
            range_str=ctx_range,
        )

        ctx_val = new_settings["context_length"]
        max_range = f"1 - {ctx_val}" if ctx_val else "0 = same as context_length"
        new_settings["max_tokens"] = _prompt_in_box(
            "max_tokens",
            "max_tokens",
            ctx_val,
            range_str=max_range,
        )

        if not raw and entry is not None:
            _pm_temp = entry.get("temperature")
        else:
            _pm_temp = None
        _cfg_temp = config._get(["llm", "temperature"])
        new_settings["temperature"] = _prompt_in_box(
            "temperature",
            "temperature",
            _pm_temp
            if _pm_temp is not None
            else (_cfg_temp if _cfg_temp is not None else 0.7),
            range_str="0.0 - 2.0",
        )

        if not raw and entry is not None:
            _pm_topp = entry.get("top_p")
        else:
            _pm_topp = None
        _cfg_topp = config._get(["llm", "top_p"])
        new_settings["top_p"] = _prompt_in_box(
            "top_p",
            "top_p",
            _pm_topp
            if _pm_topp is not None
            else (_cfg_topp if _cfg_topp is not None else 0.95),
            range_str="0.0 - 1.0",
        )

        new_settings["batch_size"] = max(128, min((ctx_val or 8192) // 16, 2048))
        new_settings["ngl"] = NGL_DEFAULTS.get(accelerator, 0)

        ts = TENSOR_SPLIT_DEFAULTS.get(accelerator, "")
        if ts:
            new_settings["tensor_split"] = ts

        for key, val in new_settings.items():
            config._set(["llm", key], val)

    config.write()

    codename = get_model_codename(model_id)
    config._set(["kaggle_dataset"], codename)
    config._set(["model_source"], "upload")
    config.write()
    console.ok(f"Model will be uploaded to Kaggle Dataset: [cyan]{codename}[/]")
    console.dim("  The notebook downloads from HF on first boot,")
    console.dim("  uploads to Kaggle Dataset, then removes the local copy.")
    console.dim("  Future boots are instant — zero download.")

    console.ok("Model and configuration saved.")
    console.dim(f"  Model:  {model_id}  ({type_label})")
    if chosen_file:
        console.dim(f"  File:   {chosen_file}")
    for key, val in new_settings.items():
        console.dim(f"  {key}: {val}")


def _interactive_boot_prompt(
    config: Config, accelerator: str = "cpu", community_user: str | None = None
) -> None:
    """Prompt user for model selection and config overrides before boot.

    When *community_user* is provided, also list that user's public
    endpoint- Kaggle Datasets as instant-boot options.
    """
    max_params = {
        "cpu": MAX_PARAMS_B_CPU,
        "gpu_t4": MAX_PARAMS_B_GPU,
        "gpu_p100": MAX_PARAMS_B_GPU_P100,
        "tpu": MAX_PARAMS_B_TPU,
    }.get(accelerator, MAX_PARAMS_B_CPU)
    mode_label = {
        "cpu": "CPU",
        "gpu_t4": "GPU T4 x2",
        "gpu_p100": "GPU P100",
        "tpu": "TPU v5e-8",
    }.get(accelerator, accelerator.upper())
    console.header(f"MODEL SELECTION  [{mode_label} mode — max {max_params}B params]")

    # ── Community / own Kaggle Datasets ──
    community_models, kaggle_models, _option_offset = _display_cached_datasets_section(
        community_user,
    )

    console.print("  [green]0[/]) Select a new model from HuggingFace")
    print()
    try:
        k_choice = input("  Choice [0]: ").strip()
    except EOFError:
        k_choice = ""
    except KeyboardInterrupt:
        raise
    if _handle_cached_selection(
        k_choice, community_models, kaggle_models, community_user, config
    ):
        return

    # ── Existing: HuggingFace model selection ──
    models = config.models_list
    idx = config.default_model_index
    entry = None
    if 0 <= idx < len(models):
        entry = models[idx]
        current_default = entry.get("hf_repo", "")
        _preset_file = entry.get("hf_file", "")
    else:
        current_default = config.default_model or ""
        _preset_file = config._get(["default_model_file"], "")

    if current_default:
        console.print(f"  Current default: [cyan]{current_default}[/]")
    else:
        console.warn("No model configured and no built-in models found.")
        console.dim("Run: endpoint init")
        return

    console.dim(
        "  Enter a different HuggingFace GGUF model ID or press Enter to accept."
    )
    print()

    try:
        prompt = f"  Model ID [{current_default}]: "
        raw = input(prompt).strip()
    except EOFError:
        print()
        return
    except KeyboardInterrupt:
        raise

    model_id = raw if raw else current_default
    chosen_file = _preset_file if not raw else ""

    print()
    with console.spinner() as p:
        p.add_task("Fetching model info from HuggingFace...")
        info = _fetch_hf_model_info(model_id)
    print()

    chf = _process_hf_model_info(info, max_params, accelerator)
    if chf is None:
        return
    chosen_file = chf

    # Write model selection to config
    config._set(["default_model"], model_id)
    if chosen_file:
        config._set(["default_model_file"], chosen_file)
    else:
        config._set(["default_model_file"], "")

    _build_and_save_model_config(
        config,
        info,
        model_id,
        raw,
        entry,
        accelerator,
        chosen_file,
    )


def _signal_color(s: str) -> str:
    if "warn" in s.lower() or "\u26a0" in s:
        return "yellow"
    if "error" in s.lower() or "fail" in s.lower() or "\u2717" in s or "\u2718" in s:
        return "red"
    return "cyan"


def _wait_for_model_ready(tunnel_url: str) -> None:
    """Poll /health until the backend reports ready.

    The warmup dummy query runs entirely in a background daemon thread on
    the Kaggle kernel — it never blocks this function or the CLI.
    We return the moment *llama_ready / sd_ready* is true; warmup_ready is
    informational only and visible in /health.

    Cloudflare tunnels take 30-60 s to propagate DNS after the URL is first
    announced.  We stay calm during that window and only warn after sustained
    unreachability beyond 60 s.
    """
    client = VPSClient(tunnel_url)
    unreachable_count = 0
    # 60 s / 2 s per iteration = 30 iterations of grace before we warn
    dns_grace_iters = 30
    # After the grace window, warn every ~30 s (15 iterations x 2 s)
    warn_every = 15
    for i in range(180):
        try:
            health = client.health()
            if unreachable_count > 0:
                print("\033[2K", end="\r")  # clear the "Connecting..." line
            unreachable_count = 0
            backend = health.get("backend", "llama")
            if backend == "sd":
                ready = health.get("sd_ready", False)
            else:
                ready = health.get("llama_ready", False)
            if ready or health.get("model_loaded"):
                console.print("  [green]\u2192 Model loaded and ready[/]")
                return
            status = health.get("status", "loading")
            print(
                f"  \033[2m\u2192 Waiting for model ({status}){'.' * ((i % 3) + 1)}\033[0m",
                end="\r",
            )
        except Exception:
            unreachable_count += 1
            if (
                unreachable_count > dns_grace_iters
                and unreachable_count % warn_every == 0
            ):
                # Only warn after the DNS propagation grace window
                elapsed_s = unreachable_count * 2
                console.warn(
                    f"Tunnel unreachable for {elapsed_s}s \u2014 "
                    "Cloudflare may still be propagating or the kernel may have died."
                )
            else:
                print(
                    f"  \033[2m\u2192 Connecting to tunnel{'.' * ((i % 3) + 1)}\033[0m",
                    end="\r",
                )
        time.sleep(2)
    print()
    console.warn("Model ready check timed out \u2014 kernel may have died.")


def _monitor_kaggle_upload(config: Config, since_offset: str) -> None:
    """Monitor Kaggle Dataset upload progress after boot is complete."""
    _kaggle_seen: set[str] = set()
    start = time.time()
    console.dim("  \u2192 Uploading model to Kaggle Dataset for future boots...")
    # Backfill from when the main loop left off to avoid missing signals
    since = (
        since_offset
        if since_offset and since_offset.isdigit()
        else str(int(time.time() - 60))
    )
    while time.time() - start < 600:
        _received_upload = False
        for signal in stream_signals(config, timeout=30, since=since):
            if not signal.startswith("KAGGLE"):
                continue
            _received_upload = True
            sig_key = signal.strip()
            if sig_key in _kaggle_seen:
                continue
            _kaggle_seen.add(sig_key)
            if signal.startswith("KAGGLE UPLOAD SUCCEEDED"):
                print()
                console.print(f"  [green]\u2192[/] {signal}")
                return
            if signal.startswith("KAGGLE UPLOAD FAILED"):
                print()
                console.print(f"  [red]\u2717[/] {signal}")
                return
            if signal.startswith("KAGGLE UPLOAD PROGRESS:"):
                sys.stdout.write(f"\r  \u2192 {signal}")
                sys.stdout.flush()
        if _received_upload:
            since = str(int(time.time() - 15))
        time.sleep(5)
    console.dim("  (Kaggle upload timed out)")


def run_boot(args: dict[str, Any]) -> None:  # noqa: PLR0912
    no_watch = args.get("no_watch", False)
    require_kaggle_cli()
    config = Config()

    # Determine accelerator mode
    if args.get("tpu"):
        accelerator = "tpu"
    elif args.get("gpu") and args.get("p100"):
        accelerator = "gpu_p100"
    elif args.get("gpu"):
        accelerator = "gpu_t4"
    else:
        accelerator = "cpu"

    # Auto-save HF_TOKEN from env to config (optional, for faster downloads)
    hf_token_env = os.environ.get("HF_TOKEN", "")
    if hf_token_env and not config.hf_token:
        config.hf_token = hf_token_env
        config.write()
        console.dim("HF_TOKEN saved to config for authenticated HuggingFace downloads.")

    if not config.kaggle_username:
        _resolve_and_write_username(config)
    if not config.kaggle_username:
        console.err(
            "Kaggle username not found.\n\n"
            "Set your Kaggle API token and it will be auto-detected:\n"
            "  export KAGGLE_API_TOKEN='kgat_xxxx'\n\n"
            "Or set it manually via:\n  endpoint init"
        )

    community_user = args.get("community")
    if community_user is True:
        community_user = "mohammadhasanulislam"
        console.dim(f"Browsing community models from [cyan]{community_user}[/]")
    if community_user:
        console.print("  [dim]Developed by [cyan]@mohammadhasanulislam[/][/]")

    _interactive_boot_prompt(
        config, accelerator=accelerator, community_user=community_user
    )
    # Reload config after prompt wrote changes
    config = Config()

    # Save accelerator to config
    config._set(["engine", "accelerator"], accelerator)
    config.write()

    model_errors = validate_models_list(config.models_list, accelerator=accelerator)
    if model_errors:
        console.err(
            "Model validation failed:\n"
            + "\n".join(f"  \u2717 {e}" for e in model_errors)
        )

    # Persistent API key provisioning
    if not config.api_key:
        config.api_key = "myth-" + secrets.token_hex(8)
        config.write()
        console.ok("Provisioned persistent API key for user.")

    # ── Proxy health check (non-blocking) ──────────────────────────
    _check_proxy_before_boot(config)

    # Unregister stale tunnel from proxy before boot (best-effort)
    # Clear cached keys from prior sessions to avoid using stale credentials
    clear_cached_apikey()
    clear_cached_endpoint()

    console.header("DEPLOYMENT")
    console.info("Sending kill pulse to stale sessions...")
    send_kill_signal(config)
    console.info("Clearing old kernel...")
    for i in range(12):
        status = get_kernel_status(config)
        if status in ("offline", "complete", "error"):
            console.ok("Old kernel cleared.")
            break
        console.warn("Kernel still active. Stopping...")
        _cancel_kernel_session(config.kernel_id)
        time.sleep(min(1.5 * (i + 1), 5))

    with console.spinner() as p:
        p.add_task("Building notebook...")
        build_script = (
            Path(__file__).resolve().parent.parent
            / "scripts"
            / "master_build_notebook.py"
        )
        if not build_script.exists():
            console.err("master_build_notebook.py not found — is the project intact?")

        env = os.environ.copy()
        env["ENDPOINT_API_KEY"] = config.api_key

        result = subprocess.run(
            [sys.executable, str(build_script), "--config", str(config.path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )
        if result.returncode != 0:
            console.err(
                f"Notebook build failed (exit {result.returncode}):\n"
                f"[stderr]\n{result.stderr}\n"
                f"[stdout]\n{result.stdout}"
            )
    console.ok("Notebook built from config.")

    with console.spinner() as p:
        p.add_task("Pushing to Kaggle...")
        engine_dir = Path(tempfile.gettempdir()) / "endpoint-engine-output"
        if not engine_dir.exists():
            console.err("engine_output/ directory not found")
        kaggle_args = ["kaggle", "kernels", "push", "-p", str(engine_dir)]
        kaggle_accel_id = KAGGLE_ACCELERATOR_MAP.get(accelerator)
        if kaggle_accel_id:
            kaggle_args.extend(["--accelerator", kaggle_accel_id])
        result = subprocess.run(
            kaggle_args,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            stderr_lower = result.stderr.lower()
            if accelerator != "cpu" and any(
                w in stderr_lower
                for w in ("quota", "exceeded", "limit", "not available", "unavailable")
            ):
                quota_label = "GPU" if "gpu" in accelerator else "TPU"
                hours = KAGGLE_QUOTA_HOURS.get(
                    "gpu" if "gpu" in accelerator else "tpu", 30
                )
                console.err(
                    f"{quota_label} quota may be exhausted.\n\n"
                    f"Kaggle provides ~{hours}h/week of free {quota_label} compute "
                    f"(resets weekly).\n\n"
                    f"Options:\n"
                    f"  • Retry with CPU (no accelerator flags):  endpoint boot\n"
                    f"  • Wait for the weekly quota reset\n"
                    f"  • Check your quota at:  https://kaggle.com/settings\n"
                )
            console.err(
                f"Kaggle push failed (exit {result.returncode}):\n"
                f"[stderr]\n{result.stderr}\n"
                f"[stdout]\n{result.stdout}"
            )
    console.ok("Notebook deployed!")
    notebook_url = f"https://www.kaggle.com/code/{config.kernel_id}"
    console.print(f"  [cyan]Live Kernel:[/] {notebook_url}")
    if no_watch:
        console.dim("Use 'endpoint watch' to monitor boot progress.")
        return
    console.header("BOOT PROGRESS")
    print()
    start = time.time()
    since = str(int(start - 60))
    success = False
    fatal_error = False
    fatal_message = ""
    kernel_status = "queued"
    _seen_signals: set[str] = set()
    _last_was_progress = False
    _kaggle_done = False
    tunnel_url: str = ""
    _hf_download_phase = False

    try:
        _consecutive_empty = 0
        _last_status_print = 0.0
        while time.time() - start < 600:
            _received_signals = False
            for signal in stream_signals(config, timeout=15, since=since):
                _received_signals = True
                # Deduplicate: ntfy.sh streaming may redeliver on reconnect
                sig_key = signal.strip()
                if not signal.startswith("HF PROGRESS:") and not signal.startswith(
                    "KAGGLE UPLOAD PROGRESS:"
                ):
                    if sig_key in _seen_signals:
                        continue
                    _seen_signals.add(sig_key)
                if signal.startswith("APIKEY:"):
                    _, _, key = signal.partition(":")
                    key = key.strip()
                    if key:
                        save_cached_apikey(key)
                        console.print("  [dim]\u2192 API key registered with engine[/]")
                    continue
                if signal.startswith("TUNNEL:") or signal.startswith(
                    "TUNNEL ACQUIRED:"
                ):
                    _, _, url_part = signal.partition("https://")
                    tunnel_url = "https://" + url_part.strip()
                    save_cached_endpoint(tunnel_url)
                    console.print(f"  [dim]\u2192 Tunnel:[/] {tunnel_url}")
                    success = True
                    break
                if signal.startswith("Endpoint IS ONLINE"):
                    console.print(f"  [green]\u2192[/] {signal}")
                    continue  # tunnel follows after engine online
                if signal.startswith("FATAL:"):
                    console.print(f"  [red]\u2717[/] {signal}")
                    fatal_error = True
                    fatal_message = signal
                    break
                if signal.startswith("KAGGLE UPLOAD SUCCEEDED") or signal.startswith(
                    "KAGGLE UPLOAD FAILED"
                ):
                    _kaggle_done = True
                    color = _signal_color(signal)
                    if _last_was_progress:
                        print()
                        _last_was_progress = False
                    console.print(f"  [{color}]\u2192[/] {signal}")
                    continue
                if signal.startswith("HF PROGRESS:") or signal.startswith(
                    "KAGGLE UPLOAD PROGRESS:"
                ):
                    print(f"\033[2K\r  \u2192 {signal}", end="", flush=True)
                    _last_was_progress = True
                    continue
                if _last_was_progress:
                    print()
                    _last_was_progress = False
                color = _signal_color(signal)
                console.print(f"  [{color}]\u2192[/] {signal}")

                if signal == "HF DOWNLOAD STARTED":
                    _hf_download_phase = True
                elif signal in ("HF DOWNLOADED",) or signal.startswith(
                    "HF DOWNLOAD FAILED"
                ):
                    _hf_download_phase = False

            if success or fatal_error:
                break

            kernel_status = get_kernel_status(config)
            if kernel_status in ("error", "complete"):
                break

            if _received_signals:
                _consecutive_empty = 0
                since = str(int(time.time() - 5))
            else:
                _consecutive_empty += 1
                elapsed = int(time.time() - start)
                if _hf_download_phase:
                    with console.spinner() as _sp:
                        _sp.add_task("Downloading model from HuggingFace...")
                        time.sleep(5)
                elif time.time() - _last_status_print >= 10:
                    _last_status_print = time.time()
                    if _consecutive_empty >= 3:
                        console.warn(
                            f"ntfy.sh is slow/unreachable ({_consecutive_empty} empty polls). "
                            f"Boot is continuing on Kaggle \u2014 signals will appear when ntfy.sh responds. "
                            f"({elapsed}s elapsed, kernel: {kernel_status})"
                        )
                    else:
                        console.dim(
                            f"  \u2192 Waiting for boot signals... ({elapsed}s elapsed, kernel: {kernel_status})"
                        )
    except KeyboardInterrupt:
        print()
        console.warn("Shutting down notebook...")
        send_kill_signal(config)
        _cancel_kernel_session(config.kernel_id)
        console.dim("Kernel stopped.")
        console.panel(
            "[yellow]\u26a0[/] Interrupted by user",
            border_style="yellow",
        )
        sys.exit(130)
    except Exception:
        console.err("Boot monitoring failed unexpectedly.")

    # --- Post-boot: register with proxy ---
    # The tunnel was just established (notebook polls cloudflared up to 180s).
    # Edge connection is ready; registration should succeed immediately.
    if success:
        _wait_for_model_ready(tunnel_url)

        if config.proxy_enabled:
            _register_with_proxy(config, tunnel_url)
        display_endpoint(config, tunnel_url)
        # Continue monitoring Kaggle upload if still in progress
        if not _kaggle_done and config._get(["model_source"], "") != "kaggle":
            _monitor_kaggle_upload(config, since)
    elif kernel_status == "running":
        with console.spinner() as p:
            p.add_task("Waiting for tunnel URL...")
            for _attempt in range(5):
                url = get_tunnel_url(config, poll=True)
                if url is not None:
                    save_cached_endpoint(url)
                    if config.proxy_enabled:
                        _register_with_proxy(config, url)
                    display_endpoint(config, url)
                    success = True
                    break
                time.sleep(5)

    if not success:
        notebook_url = f"https://www.kaggle.com/code/{config.kernel_id}"
        console.warn(f"Kernel {kernel_status}. Boot failed.")
        errors: list[dict[str, str]] | None = None
        for _delay in (0, 2, 5):
            if _delay:
                time.sleep(_delay)
            errors = get_kernel_errors(config.kernel_id)
            if (
                errors
                and len(errors) == 1
                and "no errors found" in errors[0]["text"].lower()
            ):
                continue
            if errors:
                break
        if errors:
            # Check if it's the fallback "no errors found" message
            is_empty = (
                len(errors) == 1 and "no errors found" in errors[0]["text"].lower()
            )
            if not is_empty:
                console.header("NOTEBOOK ERRORS")
                for err in errors:
                    print(f"  [cell {err['cell']}]", file=sys.stderr)
                    for line in err["text"].splitlines():
                        print(f"    {line}", file=sys.stderr)
            elif fatal_message:
                console.header("FATAL ERROR")
                console.print(f"  [red]\u2717[/] {fatal_message}")
            else:
                print(
                    f"  [dim]Check the notebook manually:[/] {notebook_url}",
                    file=sys.stderr,
                )
        elif fatal_message:
            console.header("FATAL ERROR")
            console.print(f"  [red]\u2717[/] {fatal_message}")
        else:
            console.warn("Could not fetch notebook error log.")
            print(
                f"  [dim]Check the notebook manually:[/] {notebook_url}",
                file=sys.stderr,
            )
        sys.exit(1)


def _register_with_proxy(config: Config, tunnel_url: str) -> str:
    if not config.proxy_enabled:
        return tunnel_url
    # Try cached API key first (broadcast by engine via ntfy.sh during startup).
    # This avoids DNS-resolution failures on the dynamically-assigned
    # trycloudflare.com tunnel hostname from the user's machine.
    api_key = load_cached_apikey()
    if not api_key:
        # Fallback: fetch from engine via tunnel URL (4 retries, exp backoff)
        for attempt in range(4):
            try:
                client = VPSClient(tunnel_url, timeout=5)
                api_key = client.get_api_key()
                break
            except Exception as e:
                if attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                console.warn(f"Proxy registration: could not reach engine ({e})")
                console.dim("Run 'endpoint register' once the VPS is online.")
                return config.proxy_url if config.proxy_url else tunnel_url
    if not api_key:
        return config.proxy_url if config.proxy_url else tunnel_url
    save_cached_apikey(api_key)
    ok, msg = register_tunnel_with_proxy(config.register_url, tunnel_url, api_key)
    if ok:
        console.ok(f"Registered with proxy: [cyan]{config.proxy_url}[/]")
    else:
        console.warn(f"Proxy registration: {msg}")
        console.dim("Run 'endpoint register' to retry.")
    return config.proxy_url if config.proxy_url else tunnel_url


def run_stop(args: dict[str, Any]) -> None:
    config = Config()
    if not config.kaggle_username:
        console.err("Not configured. Run: endpoint init")
    status = get_kernel_status(config)
    if status in ("offline", "complete", "error"):
        console.dim("No running kernel found.")
        clear_cached_endpoint()
        clear_cached_apikey()
        return
    # Unregister from proxy using cached API key (tunnel may be down)
    if config.proxy_enabled and config.unregister_url:
        api_key = load_cached_apikey()
        if api_key:
            if unregister_tunnel_from_proxy(config.unregister_url, api_key):
                console.dim("Unregistered from proxy.")
            else:
                console.dim("Proxy unregister failed. TTL will auto-expire.")
    console.info("Sending shutdown signal...")
    send_kill_signal(config)
    ok, msg = _cancel_kernel_session(config.kernel_id)
    if not ok:
        console.warn(f"Stop signal sent, but Kaggle API reported: {msg}")
    else:
        console.ok("Instance terminated.")
    clear_cached_endpoint()
    clear_cached_apikey()


def run_status(args: dict[str, Any]) -> None:
    config = Config()
    if not config.kaggle_username:
        console.err("Not configured. Run: endpoint init")
    console.header("KERNEL")
    raw = get_kernel_status(config)
    label = {
        "running": "running",
        "queued": "queued",
        "pending": "pending",
        "complete": "completed",
        "error": "stopped",
        "offline": "offline",
    }.get(raw, raw)
    color = {
        "running": "green",
        "queued": "yellow",
        "pending": "yellow",
        "complete": "dim",
        "error": "yellow",
        "offline": "red",
    }.get(raw, "red")
    console.print(f"  [cyan]{config.kernel_id}[/]  [{color}]{label}[/]")
    url = resolve_vps_url(config)
    if url:
        label = "Endpoint" if config.proxy_enabled else "Tunnel"
        shown = config.display_url if config.proxy_enabled else url
        console.print(f"  [green]{label}:[/] [cyan]{shown}[/]")
    else:
        console.print("  [red]Tunnel: offline[/]")
    if raw == "running" and url:
        console.header("MODELS")
        try:
            client = VPSClient(url)
            api_key = load_cached_apikey()
            if api_key:
                client._session.headers.update({"Authorization": f"Bearer {api_key}"})
            models = client.list_models()
            if models:
                for m in models:
                    console.print(f"  {m['id']}")
            else:
                console.dim("  No models deployed yet.")
                console.dim("  Upload a model: endpoint upload --model <hf-model-id>")
        except Exception:
            console.warn("Could not fetch models (VPS may still be loading)")
    console.header("QUICK LINKS")
    console.dim("endpoint base-url    Show API URL")
    console.dim("endpoint logs        Stream engine logs")
    console.dim("endpoint stop        Terminate")


def run_watch(args: dict[str, Any]) -> None:
    config = Config()
    if not config.kaggle_username:
        console.err("Not configured. Run: endpoint init")
    console.header(f"WATCHING {config.signal_topic}")
    console.dim("Streaming status updates... Press Ctrl+C to stop.")
    print()
    try:
        for signal in stream_signals(config):
            if signal.startswith("TUNNEL:") or signal.startswith("TUNNEL ACQUIRED:"):
                _, _, url_part = signal.partition("https://")
                url = "https://" + url_part.strip()
                console.print(f"  [green]Tunnel:[/] {url}")
            else:
                console.print(f"  [cyan]\u2192[/] {signal}")
    except KeyboardInterrupt:
        console.print()
        raise


def run_base_url(args: dict[str, Any]) -> None:
    config = Config()
    url = resolve_vps_url(config)
    if not url:
        console.warn("VPS is not ready yet.")
        console.dim("Deploy first: endpoint boot")
        return
    print()
    display_url = config.display_url
    console.ok(f"API Endpoint: [green]{display_url}[/]")
    if config.proxy_enabled:
        tunnel = load_cached_endpoint() or get_tunnel_url(config)
        if tunnel:
            console.dim(f"  Proxied via: [dim]{tunnel}[/]")
            console.print()
            console.dim(
                "  [yellow]Tip:[/] If Cloudflare blocks your requests (403), use the "
                "tunnel URL directly."
            )
            console.dim(f"  [cyan]Direct endpoint: {tunnel.rstrip('/')}/v1[/]")
    print()
    console.print("  [bold]List models:[/]")
    console.dim(f"  curl {display_url}/models")
    print()
    console.print("  [bold]Chat completion:[/]")
    console.dim(f"  curl -X POST {display_url}/chat/completions \\")
    console.dim('    -H "Content-Type: application/json" \\')
    console.dim(
        '    -d \'{"model":"default","messages":[{"role":"user","content":"Hello"}]}\''
    )
    print()
    console.print("  [bold]Embeddings:[/]")
    console.dim(f"  curl -X POST {display_url}/embeddings \\")
    console.dim('    -H "Content-Type: application/json" \\')
    console.dim('    -d \'{"model":"default","input":"Hello world"}\'')


def run_connect(args: dict[str, Any]) -> None:
    config = Config()
    url = resolve_vps_url(config)
    if not url:
        console.err("VPS is not running. Deploy with: endpoint boot")
    console.header("CONNECTIVITY TEST")
    console.info(f"Testing [cyan]{config.display_url}/models[/] ...")
    client = VPSClient(url)
    api_key = load_cached_apikey()
    if api_key:
        client._session.headers.update({"Authorization": f"Bearer {api_key}"})
    try:
        models = client.list_models()
        console.ok("API is responding!")
        print(json.dumps({"object": "list", "data": models}, indent=2))
    except Exception as e:
        console.warn(f"Not ready: {e}")


def run_logs(args: dict[str, Any]) -> None:
    url = resolve_vps_url(Config())
    if not url:
        console.err("VPS is not running. Deploy with: endpoint boot")
    console.header("ENGINE LOGS")
    console.dim("Press Ctrl+C to stop.")
    print()
    client = VPSClient(url)
    api_key = load_cached_apikey()
    if api_key:
        client._session.headers.update({"Authorization": f"Bearer {api_key}"})
    try:
        r = client.stream_logs()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = (
                    json.loads(line[len("data: ") :])
                    if line.startswith("data: ")
                    else {}
                )
                log_line = data.get("log", line)
                print(f"  {log_line}")
            except Exception:
                print(f"  {line}")
    except KeyboardInterrupt:
        print()
        raise
    except Exception as e:
        console.warn(f"Log stream ended: {e}")


def _show_builtin(config: Config) -> None:
    console.header("BUILT-IN MODELS")
    rows = []
    for i, m in enumerate(config.models_list):
        name = m.get("name", "?")
        hf_repo = m.get("hf_repo", "")
        rows.append([str(i), name, hf_repo])
    if rows:
        console.table(["#", "Model", "HF Repo"], rows)
    print()
    console.dim("Set as default: edit default_model in endpoint-config.yaml")
    console.dim("Deploy with:    endpoint boot")
    console.dim("Upload any HF model: endpoint upload --model <hf-user/model-name>")


def run_models(args: dict[str, Any]) -> None:
    config = Config()
    if args.get("builtin"):
        _show_builtin(config)
        return
    if args.get("kaggle"):
        kaggle_models = list_kaggle_models()
        if not kaggle_models:
            console.dim("No models found in Kaggle Datasets.")
            console.dim("Boot with a model first: endpoint boot")
            return
        console.header("PUSHED MODELS (Kaggle Datasets)")
        for km in kaggle_models:
            console.print(f"  [cyan]{km['ref']}[/]  ({km['size']})")
        print()
        console.dim("Delete: endpoint remove --kaggle <ref>")
        return
    url = resolve_vps_url(config)
    if not url:
        console.err("VPS is not running. Deploy with: endpoint boot")
        return
    client = VPSClient(url)
    try:
        models = client.list_models()
        console.header("DEPLOYED MODELS")
        if models:
            for m in models:
                console.print(f"  {m['id']}")
        else:
            console.dim("  No models deployed yet.")
            console.dim("  Upload a model: endpoint upload --model <hf-model-id>")
        print()
        console.dim("See built-in: endpoint models --builtin")
        console.dim("See Kaggle datasets: endpoint models --kaggle")
    except Exception:
        console.warn("Failed to fetch models.")
        console.dim("See available: endpoint models --builtin")
        console.dim("See Kaggle datasets: endpoint models --kaggle")


def run_remove(args: dict[str, Any]) -> None:
    model = (args.get("model") or "").strip()
    if args.get("kaggle"):
        if not model:
            console.err(
                "Usage: endpoint remove --kaggle <dataset-ref>\n"
                "  Example: endpoint remove --kaggle username/endpoint-qwen2-5-coder-3b"
            )
            return
        require_kaggle_cli()
        console.info(f"Deleting Kaggle Dataset: [cyan]{model}[/]")
        delete_kaggle_dataset(model)
        return
    if not model:
        console.err(
            "Usage: endpoint remove <model-id>\n  Example: endpoint remove qwen2.5-1.5b-instruct-q4_k_m\n"
            "  Kaggle Dataset: endpoint remove --kaggle <ref>"
        )
    url = resolve_vps_url(Config())
    if not url:
        console.err("VPS is not running. Deploy with: endpoint boot")
    console.info(f"Removing model: [cyan]{model}[/]")
    client = VPSClient(url)
    try:
        if client.remove_model(model):
            console.ok("Model removed.")
        else:
            console.warn(f"Model '{model}' not found.")
    except Exception as e:
        console.warn(f"Failed to remove model: {e}")


def run_settings(args: dict[str, Any]) -> None:
    url = resolve_vps_url(Config())
    if not url:
        console.err("VPS is not running. Deploy with: endpoint boot")
    client = VPSClient(url)
    action = args.get("action", "")
    key = args.get("key", "")
    value = args.get("value", "")
    if action == "update" and key and value:
        console.header("UPDATE SETTING")
        console.info(f"Setting {key} = {value}")
        try:
            parsed_value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            parsed_value = value
        result = client.update_settings({key: parsed_value})
        print(json.dumps(result, indent=2))
        print()
        console.ok(f"Updated {key}.")
    elif action == "update":
        console.err(
            "Usage: endpoint settings update <key> <value>\n  Example: endpoint settings update temperature 0.3"
        )
    else:
        console.header("CURRENT SETTINGS")
        settings = client.get_settings()
        print(json.dumps(settings, indent=2))
        print()
        console.dim("Update: endpoint settings update <key> <value>")
        console.dim("Example: endpoint settings update temperature 0.3")


def run_init(args: dict[str, Any]) -> None:
    console.header("ENDPOINT SETUP WIZARD")
    console.dim("This will configure your Kaggle credentials.")
    print()
    config = Config()
    # Auto-save HF_TOKEN from env to config (optional, for faster downloads)
    hf_token_env = os.environ.get("HF_TOKEN", "")
    if hf_token_env and not config.hf_token:
        config.hf_token = hf_token_env
        config.write()
        console.dim("HF_TOKEN saved to config for authenticated HuggingFace downloads.")
    cfg_path = config.path
    current_user = config.kaggle_username
    prompt = (
        f"Kaggle username [{current_user}]: " if current_user else "Kaggle username: "
    )
    new_user = input(f"  {prompt}").strip() or current_user
    if not new_user:
        console.err("Kaggle username is required.")
        return
    current_slug = config.kernel_slug
    prompt = f"Kernel slug [{current_slug}]: "
    new_slug = input(f"  {prompt}").strip() or current_slug
    print()
    console.print("  Available built-in models:")
    models = config.models_list
    for i, m in enumerate(models):
        console.print(f"  [green]{i}[/]) {m.get('name', '?')}")
    console.dim("  or enter any HuggingFace model ID")
    print()
    default_idx = config.default_model_index
    default_model_name = models[default_idx].get("name", "?") if models else "?"
    prompt = f"Select model by number or enter HF repo [{default_model_name}]: "
    model_input = input(f"  {prompt}").strip()
    new_model = ""
    new_model_file = ""
    selected_idx = default_idx
    if model_input.isdigit() and (idx := int(model_input)) < len(models):
        m = models[idx]
        new_model = m.get("hf_repo", "")
        new_model_file = m.get("hf_file", "")
        selected_idx = idx
    elif model_input:
        new_model = model_input
        new_model_file = ""
        selected_idx = 0
    elif models:
        m = models[default_idx]
        new_model = m.get("hf_repo", "")
        new_model_file = m.get("hf_file", "")
    config._set(["identity", "kaggle_username"], new_user)
    config._set(["identity", "kernel_slug"], new_slug)
    config._set(["default_model"], new_model)
    config._set(["default_model_file"], new_model_file)
    config._set(["default_model_index"], selected_idx)
    console.info("Writing configuration...")
    config.write()
    console.ok(f"Configuration written to {cfg_path}")
    print()
    console.dim("Next steps:")
    console.print("  1. [green]endpoint doctor[/]    — Verify dependencies")
    console.print("  2. [green]endpoint boot[/]      — Deploy to Kaggle")
    console.print("  3. [green]endpoint status[/]    — Check deployment")


def run_doctor(args: dict[str, Any]) -> None:
    import importlib.util as _iu
    import shutil as _sh

    console.header("SYSTEM DIAGNOSTICS")
    all_ok = True
    checks = [
        ("Kaggle CLI", "kaggle", "pip install kaggle"),
        ("curl", "curl", "apt install curl"),
        ("jq", "jq", "apt install jq"),
        ("git", "git", "apt install git"),
    ]
    for name, cmd, hint in checks:
        if _sh.which(cmd):
            console.ok(name)
        else:
            console.print(f"  [red]\u2717[/] {name}  [dim]({hint})[/]")
            all_ok = False
    if _iu.find_spec("yaml") is not None:
        console.ok("Python yaml module")
    else:
        console.print(
            "  [red]\u2717[/] Python yaml module  [dim](pip install pyyaml)[/]"
        )
        all_ok = False
    print()
    auth_source = "env" if get_kaggle_token() else ""
    if auth_source:
        try:
            result = subprocess.run(
                ["kaggle", "kernels", "list", "--page-size", "1"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0:
                console.ok(f"Kaggle API token  [dim]({auth_source})[/]")
            else:
                stderr_lower = result.stderr.lower()
                if any(
                    w in stderr_lower
                    for w in ("unauthorized", "forbidden", "401", "403")
                ):
                    console.print(
                        f"  [red]\u2717[/] Kaggle API token  "
                        f"[dim](found via {auth_source} but not working — "
                        f"regenerate at kaggle.com/settings/api)[/]"
                    )
                    all_ok = False
                else:
                    console.print(
                        f"  [yellow]\u26a0[/] Kaggle API token  "
                        f"[dim](found via {auth_source} but API unreachable: "
                        f"{result.stderr.strip()})[/]"
                    )
        except subprocess.TimeoutExpired:
            console.print(
                f"  [yellow]\u26a0[/] Kaggle API token  "
                f"[dim](found via {auth_source} but API timed out — "
                f"check your network)[/]"
            )
        except Exception as e:
            console.print(f"  [yellow]\u26a0[/] Kaggle API token  [dim]({e})[/]")
    else:
        console.print(
            "  [red]\u2717[/] Kaggle API token  [dim](run: endpoint boot for setup help)[/]"
        )
        all_ok = False
    print()
    config = Config()
    hf_token = os.environ.get("HF_TOKEN", "") or config.hf_token
    if hf_token:
        console.ok("HuggingFace token  [dim](env or config)[/]")
    else:
        console.print(
            "  [dim]\u2713[/] HuggingFace token  [dim](not set — "
            "public models still work; set $HF_TOKEN for higher rate limits)[/]"
        )
    if config.kaggle_username:
        console.ok("Configuration")
        console.dim(f"Username: {config.kaggle_username}")
        console.dim(f"Kernel:   {config.kernel_id}")
        console.dim(f"Config:   {config.path}")
    else:
        console.print("  [yellow]\u26a0[/] Configuration")
        console.dim("  Not configured. Run: endpoint init")
        all_ok = False
    print()
    if config.proxy_enabled and config.proxy_url:
        healthy, detail = check_proxy_health(config.proxy_url)
        if healthy:
            console.ok("Proxy connectivity")
        else:
            console.print(f"  [yellow]\u26a0[/] Proxy connectivity  [dim]({detail})[/]")
    print()
    if all_ok:
        console.ok("All checks passed.")
    else:
        console.warn("Some checks failed. Install missing dependencies.")


def run_version(args: dict[str, Any]) -> None:
    from endpoint import __version__

    config = Config()
    console.print(f"[bold]Endpoint CLI[/]  [cyan]v{__version__}[/]")
    console.dim("License: GPLv3")
    console.dim(f"Engine:  {config.version}")
    console.dim(f"Config:  {config.path}")
    console.dim(f"Kernel:  {config.kernel_id}")


def _truncate_id(model_id: str, max_len: int = 48) -> str:
    if len(model_id) <= max_len:
        return model_id
    return model_id[: max_len - 3] + "..."


def _format_context(ctx: int) -> str:
    if ctx >= 1_000_000:
        return f"{ctx / 1_000_000:.1f}M"
    if ctx >= 1_000:
        return f"{ctx // 1_000}K"
    return str(ctx)


def _format_model_type(t: str) -> str:
    labels = {
        "text": "text",
        "multimodal": "multi",
        "embedding": "embed",
        "image": "image",
    }
    return labels.get(t, t)


def _show_usage_examples(base_url: str, sample_model: str, api_key: str = "") -> None:
    key_value = api_key or "not-needed"
    auth_curl = f'      -H "Authorization: Bearer {api_key}" \\' if api_key else ""

    print()
    console.print("  [bold]Usage Examples:[/]")
    print()
    console.dim("  curl:")
    console.dim(f"    curl {base_url}/chat/completions \\")
    console.dim('      -H "Content-Type: application/json" \\')
    if auth_curl:
        console.dim(auth_curl)
    console.dim("      -d '{")
    console.dim(f'        "model": "{sample_model}",')
    console.dim('        "messages": [{"role": "user", "content": "Hello"}]')
    console.dim("      }'")
    print()
    console.dim("  Python (OpenAI SDK):")
    base_display = base_url.rstrip("/")
    console.dim("    from openai import OpenAI")
    console.dim("")
    console.dim("    client = OpenAI(")
    console.dim(f'        base_url="{base_display}",   # <-- must include https://')
    console.dim(f'        api_key="{key_value}",')
    console.dim("    )")
    console.dim("")
    console.dim("    response = client.chat.completions.create(")
    console.dim(f'        model="{sample_model}",')
    console.dim('        messages=[{"role": "user", "content": "Hello"}],')
    console.dim("    )")
    console.dim("    print(response.choices[0].message.content)")
    print()
    console.dim("  Python (LangChain):")
    console.dim("    from langchain_openai import ChatOpenAI")
    console.dim("")
    console.dim("    llm = ChatOpenAI(")
    console.dim(f'        model="{sample_model}",')
    console.dim(f'        base_url="{base_display}",   # <-- must include https://')
    console.dim(f'        api_key="{key_value}",')
    console.dim("    )")
    console.dim("")
    console.dim('    response = llm.invoke("Hello")')
    console.dim("    print(response.content)")
    print()


def _report_vps_offline(error: Exception, api_key: str) -> None:
    console.header("PROVIDER CONFIGURATION")
    print()
    console.err(f"VPS is offline: [red]{error}[/]")
    if api_key:
        console.print(f"  [bold]API Key:[/]       [yellow]{api_key}[/]")
        console.dim("  [dim]Cached from last registration.[/]")
    print()
    console.dim("  Boot the VPS: [bold cyan]endpoint boot[/]")
    print()


def run_provider_config(args: dict[str, Any]) -> None:
    config = Config()
    model_filter = (args.get("model") or "").strip()

    # ── VPS endpoint ────────────────────────────────────────────────────
    url = resolve_vps_url(config)
    if not url:
        console.header("PROVIDER CONFIGURATION")
        print()
        console.err("VPS is not running. Deploy with: [bold cyan]endpoint boot[/]")
        return

    client = VPSClient(url)

    # Use cached key from boot signal first (avoids proxy 401 from missing auth)
    api_key = load_cached_apikey() or ""
    if api_key:
        client._session.headers.update({"Authorization": f"Bearer {api_key}"})
    else:
        console.warn("No cached API key — boot may have failed to broadcast it.")

    # Models (required — VPS must respond)
    try:
        vps_models = client.list_models()
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 401:
            console.warn(
                "Authentication denied by proxy — run 'endpoint register' for a fresh key."
            )
        _report_vps_offline(e, api_key)
    except Exception as e:
        _report_vps_offline(e, api_key)

    # ── Filter by --model ───────────────────────────────────────────────
    model_filter_lower = model_filter.lower()
    matched: list[dict[str, Any]] = []
    if model_filter:
        seen: set[str] = set()
        for m in vps_models:
            mid = (m.get("id") or "").lower()
            if (
                mid == model_filter_lower
                or mid.startswith(model_filter_lower)
                or model_filter_lower in mid
            ):
                if mid not in seen:
                    seen.add(mid)
                    matched.append(m) if mid != model_filter_lower else matched.insert(
                        0, m
                    )
        if not matched:
            console.header("PROVIDER CONFIGURATION")
            print()
            console.err(f"Model '[red]{model_filter}[/]' not found on VPS.")
    else:
        matched = list(vps_models)

    # ── Display ────────────────────────────────────────────────────────
    console.header("PROVIDER CONFIGURATION")
    print()
    console.print("  [bold]Provider ID:[/]    [cyan]myth[/]")
    console.print("  [bold]Display Name:[/]   [cyan]MYTH Org[/]")
    console.print(f"  [bold]Base URL:[/]      [cyan]{config.display_url}[/]")
    if api_key:
        console.print(f"  [bold]API Key:[/]       [yellow]{api_key}[/]")
        console.dim("  [dim]Keep this key secret — regenerated each VPS boot.[/]")
    else:
        console.print(
            r"  [bold]API Key:[/]       [yellow]${ENDPOINT_API_KEY}[/] [dim](not configured)[/]"
        )
    print()

    # ── Model table ────────────────────────────────────────────────────
    if matched:
        count = len(matched)
        total = len(vps_models)
        label = f"[bold]{count}[/] model(s) deployed"
        if count < total:
            label += f" (showing [bold]{count}[/] of [bold]{total}[/])"
        console.info(label)
        print()
        model_rows: list[list[str]] = []
        for m in matched:
            mid = m.get("id", "")
            display_name = m.get("name", mid)
            ctx = _format_context(m.get("context_length") or 0)
            mtype = _format_model_type(m.get("type", "text"))
            reasoning = "[green]Yes[/]" if m.get("reasoning") else "[dim]\u2014[/]"
            model_rows.append(
                [_truncate_id(mid), _truncate_id(display_name), ctx, mtype, reasoning]
            )
        console.table(
            ["Model ID", "Display Name", "Context", "Type", "Reasoning"],
            model_rows,
        )
        print()
    else:
        console.warn("No models deployed on this VPS.")
        print()
        console.dim(
            "  Upload a model with: [bold cyan]endpoint upload --model <model-id>[/]"
        )
        console.dim("  Reboot the VPS with: [bold cyan]endpoint boot[/]")
        print()
        return

    # ── Usage examples (when --model filter is active) ─────────────────
    if model_filter and matched:
        _show_usage_examples(config.display_url, matched[0].get("id", ""), api_key)


def _resolve_upload_model(args: dict[str, Any], config: Config) -> tuple[str, Config]:
    """Resolve the model to upload: from --model/--file flags or interactive HF prompt.
    Returns (model_id, updated_config)."""
    model_arg = (args.get("model") or "").strip()
    file_arg = (args.get("file") or "").strip()

    if model_arg:
        config._set(["default_model"], model_arg)
        if file_arg:
            config._set(["default_model_file"], file_arg)
        config.write()
        codename = get_model_codename(model_arg)
        config._set(["kaggle_dataset"], codename)
        config._set(["model_source"], "upload")
        config.write()
        return model_arg, config

    console.header("HUGGINGFACE MODEL")
    console.dim("  Enter a HuggingFace GGUF model repo ID.")
    print()
    try:
        raw = input("  Model ID: ").strip()
    except EOFError:
        print()
        sys.exit(130)
    except KeyboardInterrupt:
        raise
    if not raw:
        console.err("Model ID is required.")
    print()
    with console.spinner() as p:
        p.add_task("Fetching model info from HuggingFace...")
        info = _fetch_hf_model_info(raw)
    print()
    chf = _select_upload_gguf(info)
    cfg = Config()
    cfg._set(["default_model"], raw)
    cfg._set(["default_model_file"], chf if chf else "")
    cfg.write()
    codename = get_model_codename(raw)
    cfg._set(["kaggle_dataset"], codename)
    cfg._set(["model_source"], "upload")
    cfg.write()
    return raw, cfg


def run_upload(args: dict[str, Any]) -> None:
    """Upload a GGUF model to Kaggle Dataset via a minimal CPU kernel.

    Robust, industry-grade implementation with retries, adaptive polling,
    parallel signal monitoring, and comprehensive error handling.
    """
    require_kaggle_cli()
    config = Config()

    if not config.kaggle_username:
        _resolve_and_write_username(config)
    if not config.kaggle_username:
        console.err(
            "Kaggle username not found.\n\n"
            "Set your Kaggle API token and it will be auto-detected:\n"
            "  export KAGGLE_API_TOKEN='kgat_xxxx'\n\n"
            "Or set it manually via:\n  endpoint init"
        )

    model_id, config = _resolve_upload_model(args, config)
    dataset_slug = config._get(["kaggle_dataset"], "")
    upload_slug = f"{config.kaggle_username}/endpoint-upload"

    if not model_id:
        console.err("No model configured. Use --model or run interactively.")

    console.header("UPLOAD")
    console.info(f"Model: [cyan]{model_id}[/]")
    console.dim(f"  Dataset: [cyan]{config.kaggle_username}/{dataset_slug}[/]")
    console.dim(f"  Kernel:  [cyan]{upload_slug}[/]")
    print()

    # ── Build upload notebook ──────────────────────────────────────────
    build_script = (
        Path(__file__).resolve().parent.parent / "scripts" / "master_build_notebook.py"
    )
    if not build_script.exists():
        console.err(f"Build script not found: {build_script}")

    with console.spinner() as p:
        p.add_task("Building upload notebook...")
        result = subprocess.run(
            [
                sys.executable,
                str(build_script),
                "--config",
                str(config.path),
                "--upload-only",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            console.err(
                f"Upload notebook build failed (exit {result.returncode}):\n"
                f"[stderr]\n{result.stderr}\n"
                f"[stdout]\n{result.stdout}"
            )
    console.ok("Upload notebook built.")
    print()

    # ── Clean up any previous upload kernel ───────────────────────────
    _cancel_kernel_session(upload_slug)

    # ── Push to Kaggle with retries ───────────────────────────────────
    engine_dir = Path(tempfile.gettempdir()) / "endpoint-engine-output"
    if not engine_dir.exists():
        console.err("engine_output/ directory not found — rebuild the notebook first")

    _push_ok = False
    max_timeout = args.get("timeout", 1800)
    _push_deadline = time.time() + 120

    for attempt in range(3):
        with console.spinner() as p:
            p.add_task(f"Pushing upload kernel to Kaggle (attempt {attempt + 1}/3)...")
            result = subprocess.run(
                ["kaggle", "kernels", "push", "-p", str(engine_dir)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        if result.returncode == 0:
            _push_ok = True
            break
        stderr_lower = result.stderr.lower()
        if "not found" in stderr_lower and attempt < 2:
            console.warn(
                f"Kaggle push failed (attempt {attempt + 1}): "
                f"kernel not found yet — retrying..."
            )
            time.sleep(5)
            continue
        if attempt < 2:
            console.warn(
                f"Kaggle push failed (attempt {attempt + 1}): "
                f"{result.stderr.strip() or result.stdout.strip()[:200]} — retrying..."
            )
            time.sleep(10)
            continue
        console.err(
            f"Kaggle push failed after {attempt + 1} attempts:\n"
            f"[stderr]\n{result.stderr}\n"
            f"[stdout]\n{result.stdout}"
        )

    console.ok("Upload kernel deployed!")
    notebook_url = f"https://www.kaggle.com/code/{upload_slug}"
    console.print(f"  [cyan]Live Kernel:[/] {notebook_url}")
    print()

    # ── Monitor progress via ntfy.sh signals ──────────────────────────
    console.header("UPLOAD PROGRESS")
    print()
    start = time.time()
    since = str(int(start - 60))
    success = False
    _seen_signals: set[str] = set()
    _last_was_progress = False

    def _flush_progress() -> None:
        nonlocal _last_was_progress
        if _last_was_progress:
            print()
            _last_was_progress = False

    _terminal_handlers = {
        "UPLOAD COMPLETE": (True, "green", "\u2192"),
        "KAGGLE UPLOAD SUCCEEDED": (True, "green", "\u2192"),
        "KAGGLE UPLOAD FAILED": (False, "red", "\u2717"),
        "HF DOWNLOAD FAILED": (False, "red", "\u2717"),
    }

    try:
        _consecutive_empty = 0
        _last_status_print = 0.0
        _hf_download_phase = False
        while time.time() - start < max_timeout:
            _received_signals = False
            for signal in stream_signals(config, timeout=25, since=since):
                _received_signals = True
                sig_key = signal.strip()
                if not signal.startswith("HF PROGRESS:") and not signal.startswith(
                    "KAGGLE UPLOAD PROGRESS:"
                ):
                    if sig_key in _seen_signals:
                        continue
                    _seen_signals.add(sig_key)

                handled = False
                for prefix, (s_val, color, icon) in _terminal_handlers.items():
                    if signal.startswith(prefix):
                        _flush_progress()
                        console.print(f"  [{color}]{icon}[/] {signal}")
                        success = s_val
                        handled = True
                        break
                if handled:
                    break

                if signal.startswith("HF PROGRESS:") or signal.startswith(
                    "KAGGLE UPLOAD PROGRESS:"
                ):
                    print(f"\033[2K\r  \u2192 {signal}", end="", flush=True)
                    _last_was_progress = True
                    continue
                _flush_progress()
                color = _signal_color(signal)
                console.print(f"  [{color}]\u2192[/] {signal}")

                if signal == "HF DOWNLOAD STARTED":
                    _hf_download_phase = True
                elif signal in ("HF DOWNLOADED",) or signal.startswith(
                    "HF DOWNLOAD FAILED"
                ):
                    _hf_download_phase = False

            if success:
                break

            if _received_signals:
                _consecutive_empty = 0
                since = str(int(time.time() - 5))
            else:
                _consecutive_empty += 1
                elapsed = int(time.time() - start)
                if _hf_download_phase:
                    with console.spinner() as _sp:
                        _sp.add_task("Downloading model from HuggingFace...")
                        time.sleep(5)
                else:
                    if time.time() - _last_status_print >= 10:
                        _last_status_print = time.time()
                        if _consecutive_empty >= 3:
                            console.warn(
                                f"ntfy.sh is slow/unreachable ({_consecutive_empty} empty polls). "
                                f"Upload is continuing on Kaggle \u2014 signals will appear when ntfy.sh responds."
                            )
                        else:
                            remaining = max_timeout - elapsed
                            console.dim(
                                f"  \u2192 Waiting for upload signals... "
                                f"({elapsed // 60}m{elapsed % 60:02d}s elapsed, "
                                f"{remaining // 60}m{remaining % 60:02d}s remaining)"
                            )
                    time.sleep(5)
    except KeyboardInterrupt:
        print()
        console.warn("Upload interrupted by user.")
        _cancel_kernel_session(upload_slug)
        console.panel(
            "[yellow]\u26a0[/] Interrupted by user",
            border_style="yellow",
        )
        sys.exit(130)

    # ── Final result ───────────────────────────────────────────────────
    print()
    if success:
        _cancel_kernel_session(upload_slug)
        console.ok(f"Model uploaded: [cyan]{config.kaggle_username}/{dataset_slug}[/]")
        console.dim(
            "  Future boots will use this cached dataset instantly — zero download."
        )
        print()
        sys.exit(0)

    console.warn(f"Upload did not complete within {max_timeout // 60} minutes.")
    console.dim(f"  Check progress at: {notebook_url}")
    console.dim(f"  Re-run: endpoint upload --model {model_id}")
    sys.exit(1)


def _cancel_kernel_session(ref: str) -> tuple[bool, str]:
    """Stop a running kernel session.
    Strategy: kaggle CLI delete → REST API cancel → ntfy.sh kill signal.
    Returns (success: bool, message: str)
    """
    # Strategy 1: kaggle CLI delete
    try:
        r = subprocess.run(
            ["kaggle", "kernels", "delete", "-y", ref],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if r.returncode == 0:
            return True, "Deleted successfully"
        if "not found" in (r.stderr + r.stdout).lower():
            return False, "No active session (already stopped?)"
    except Exception:
        pass

    # Strategy 2: REST API /kernels/cancel with Bearer token
    token = get_kaggle_token()
    if token:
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
                return True, "Cancelled via REST API"
        except Exception:
            pass

    # Strategy 3: REST API cancel with Basic auth from kaggle.json
    try:
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.exists():
            creds = json.loads(kaggle_json.read_text())
            username = creds.get("username", "")
            key = creds.get("key", "")
            if username and key:
                import base64

                basic = base64.b64encode(f"{username}:{key}".encode()).decode()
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
                    return True, "Cancelled via Basic auth"
    except Exception:
        pass

    return (
        False,
        "All stop strategies failed — the kernel may need manual cancellation from kaggle.com",
    )


def run_register(args: dict[str, Any]) -> None:
    config = Config()
    if not config.proxy_enabled:
        console.err(
            "Proxy not configured. Set proxy.enabled: true in endpoint-config.yaml"
        )
        return
    if not config.register_url:
        console.err("Proxy register_url not configured.")
        return

    # ── Proxy health check ─────────────────────────────────────────
    console.header("PROXY HEALTH")
    healthy, detail = check_proxy_health(config.proxy_url)
    if healthy:
        console.ok(f"Proxy healthy — {detail}")
    else:
        console.warn(f"Proxy issue: {detail}")
        console.dim("  Run 'uv run cloudflare-deploy' to fix.")
        if not args.get("force"):
            console.dim("  Pass --force to register anyway.")
            return
    print()

    tunnel_url = resolve_tunnel_url(config)
    if not tunnel_url:
        console.err("No tunnel URL found. Boot the VPS first: endpoint boot")
        return
    try:
        client = VPSClient(tunnel_url)
        api_key = client.get_api_key()
    except Exception as e:
        console.err(f"Could not fetch API key from VPS: {e}")
        return
    save_cached_apikey(api_key)
    ok, msg = register_tunnel_with_proxy(config.register_url, tunnel_url, api_key)
    if ok:
        console.ok(f"Registered at {config.proxy_url}")
        console.dim(f"  API Key: [yellow]{api_key}[/]")
        console.dim(
            f'  Test: curl -H "Authorization: Bearer {api_key}" {config.display_url}/models'
        )
    else:
        console.err(f"Registration failed: {msg}")


def run_kill_all(args: dict[str, Any]) -> None:  # noqa: PLR0911
    require_kaggle_cli()

    # ── List kernels ────────────────────────────────────────────────
    try:
        result = subprocess.run(
            ["kaggle", "kernels", "list", "--mine", "--csv"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as e:
        console.err(f"Failed to list kernels: [red]{e}[/]")
        return

    if result.returncode != 0:
        console.err(
            "Kaggle CLI error: [red]" + (result.stderr.strip() or "unknown") + "[/]"
        )
        return

    # ── Parse CSV (ref,title,author,lastRunTime,totalVotes — no status) ──
    reader = csv.reader(result.stdout.strip().splitlines())
    rows = [row for row in reader if row]
    if len(rows) < 2:
        console.ok("No kernels found.")
        return
    header = [h.strip().lower() for h in rows[0]]
    try:
        ref_idx = header.index("ref")
    except ValueError:
        console.err("Unexpected Kaggle CLI output format.")
        return

    refs: list[str] = []
    for row in rows[1:]:
        if len(row) > ref_idx:
            ref = row[ref_idx].strip()
            if ref:
                refs.append(ref)

    if not refs:
        console.ok("No kernels found.")
        return

    # ── Check status of each kernel (via fast REST API) ─────────────
    force = args.get("yes", False)
    active: list[str] = []
    inactive: list[str] = []
    token = get_kaggle_token()
    with console.spinner() as p:
        t = p.add_task("Checking kernel statuses...")
        active_lock = threading.Lock()

        def _check_kernel(ref: str) -> None:
            nonlocal active, inactive
            try:
                owner, slug = ref.split("/", 1)
                resp = requests.post(
                    "https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus",
                    json={"userName": owner, "kernelSlug": slug},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    timeout=10,
                )
                raw = resp.json().get("status", "").lower()
                with active_lock:
                    if "running" in raw or "queued" in raw:
                        active.append(ref)
                    else:
                        inactive.append(ref)
            except Exception:
                with active_lock:
                    inactive.append(ref)

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for _ in ex.map(_check_kernel, refs):
                pass

    if not active:
        console.ok("No active (running/queued) kernels to stop.")
        if inactive:
            console.dim(f"Found {len(inactive)} inactive kernel(s).")
        return

    # ── Confirm ────────────────────────────────────────────────────
    console.warn(f"Found [bold]{len(active)}[/] active kernel(s):")
    for ref in active:
        console.print(f"  [cyan]\u2022 {ref}[/]")
    print()

    if not force:
        try:
            response = input("  Stop these kernels? [y/N] ").strip().lower()
            if response != "y":
                console.dim("Aborted.")
                return
        except EOFError:
            print()
            console.dim("Aborted.")
            return
        except KeyboardInterrupt:
            raise

    # ── Stop each active kernel (parallel) ─────────────────────────
    stopped = 0
    errors: list[str] = []
    stop_lock = threading.Lock()

    def _stop_one(ref: str) -> None:
        nonlocal stopped
        ok, msg = _cancel_kernel_session(ref)
        with stop_lock:
            if ok:
                stopped += 1
            elif "already stopped" in msg.lower() or "not found" in msg.lower():
                stopped += 1
            else:
                errors.append(f"{ref}: {msg}")

    with console.spinner() as p:
        t = p.add_task("Stopping kernels...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futures = [ex.submit(_stop_one, ref) for ref in active]
            for _ in concurrent.futures.as_completed(futures):
                with stop_lock:
                    p.update(
                        t,
                        description=f"Stopped {stopped}/{len(active)} kernels",
                    )
        p.update(t, description="Done")

    print()
    if stopped:
        console.ok(f"Stopped [bold]{stopped}[/] active kernel(s).")

    # ── Optional: --all removes inactive ────────────────────────────
    if args.get("all", False) and inactive:
        console.header("INACTIVE")
        deleted = 0
        del_lock = threading.Lock()

        def _delete_one(ref: str) -> None:
            nonlocal deleted
            r = subprocess.run(
                ["kaggle", "kernels", "delete", ref, "-y"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if r.returncode == 0:
                with del_lock:
                    deleted += 1
                    console.print(f"  [red]\u2717 {ref}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            ex.map(_delete_one, sorted(inactive))
        if deleted:
            console.ok(f"Deleted [bold]{deleted}[/] inactive kernel(s).")

    if errors:
        console.err(f"[red]{len(errors)}[/] error(s):")
        for err in errors:
            console.warn(err)


_ZSH_DESCRIPTIONS: dict[str, str] = {
    "boot": "Deploy LLM VPS to Kaggle and stream status",
    "stop": "Stop the running VPS instance",
    "status": "Show kernel status and tunnel URL",
    "watch": "Stream boot/log status",
    "base-url": "Show the API endpoint URL",
    "connect": "Test API connectivity",
    "logs": "Stream real-time engine logs",
    "models": "List deployed models",
    "remove": "Remove a deployed model",
    "settings": "View or update engine parameters",
    "upload": "Upload a GGUF model to Kaggle Dataset",
    "init": "Interactive setup wizard",
    "doctor": "Run system diagnostics",
    "autocomplete": "Install shell completion",
    "provider-config": "Show provider identity + API key",
    "kill-all": "Delete (stop+remove) all Kaggle kernels",
    "register": "Register tunnel URL with proxy",
    "version": "Show version information",
    "help": "Show help",
}


def _build_bash_completion() -> str:
    cmds = " ".join(sorted(COMMANDS.keys()))
    return f'''_endpoint_completions() {{
    local cur prev opts
    COMPREPLY=()
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"
    opts="{cmds} help"

    case "${{prev}}" in
        provider-config) COMPREPLY=( $(compgen -W "--model" -- "${{cur}}") ); return 0 ;;
        kill-all) COMPREPLY=( $(compgen -W "-y" -- "${{cur}}") ); return 0 ;;
        remove) return 0 ;;
        help) COMPREPLY=( $(compgen -W "${{opts}}" -- "${{cur}}") ); return 0 ;;
        settings) COMPREPLY=( $(compgen -W "update" -- "${{cur}}") ); return 0 ;;
        *) COMPREPLY=( $(compgen -W "${{opts}}" -- "${{cur}}") ); return 0 ;;
    esac
}}
complete -F _endpoint_completions endpoint'''


def _build_zsh_completion() -> str:
    opts = "\n".join(f'        "{k}:{v}"' for k, v in sorted(_ZSH_DESCRIPTIONS.items()))
    return f"""#compdef endpoint
_endpoint_completions() {{
    local -a opts
    opts=(
{opts}
    )
    _describe "endpoint commands" opts
}}
compdef _endpoint_completions endpoint"""


def run_autocomplete(args: dict[str, Any]) -> None:
    shell = args.get("shell", "bash")
    if shell == "bash":
        content = _build_bash_completion()
        bashrc = Path.home() / ".bashrc"
        if bashrc.exists() and "_endpoint_completions" in bashrc.read_text():
            console.warn("Completion already installed.")
            return
        with open(bashrc, "a", encoding="utf-8") as f:
            f.write("\n" + content + "\n")
        console.ok("Bash completion installed. Restart shell or run: source ~/.bashrc")
    elif shell == "zsh":
        content = _build_zsh_completion()
        zshrc = Path.home() / ".zshrc"
        if zshrc.exists() and "_endpoint_completions" in zshrc.read_text():
            console.warn("Completion already installed.")
            return
        with open(zshrc, "a", encoding="utf-8") as f:
            f.write("\n" + content + "\n")
        console.ok("Zsh completion installed. Restart shell or run: source ~/.zshrc")
    else:
        console.err("Supported shells: bash, zsh")


COMMANDS: dict[str, str] = {
    "boot": "run_boot",
    "stop": "run_stop",
    "status": "run_status",
    "watch": "run_watch",
    "base-url": "run_base_url",
    "connect": "run_connect",
    "logs": "run_logs",
    "models": "run_models",
    "remove": "run_remove",
    "settings": "run_settings",
    "upload": "run_upload",
    "init": "run_init",
    "doctor": "run_doctor",
    "version": "run_version",
    "provider-config": "run_provider_config",
    "kill-all": "run_kill_all",
    "register": "run_register",
    "autocomplete": "run_autocomplete",
}
