# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Model Configuration & Management
"""

import json
import os
import re
import struct
import subprocess
import threading
import time
from typing import Any

MODELS_DIR = os.path.join("/", "kaggle", "working", "models")
CONFIG_FILE = os.path.join("/", "kaggle", "working", "engine_settings.json")

SUPPORTED_EXTENSIONS = (".gguf", ".ggml", ".safetensors", ".ckpt")

# HuggingFace pipeline_tag → model type mapping (mirrors endpoint/commands.py)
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

# GGUF general.architecture → model type mapping
# Covers all known architectures from llama.cpp and stable-diffusion.cpp
_GGUF_ARCH_TYPE_MAP: dict[str, str] = {
    # LLM architectures (llama.cpp)
    "llama": "text",
    "mistral": "text",
    "mixtral": "text",
    "qwen2": "text",
    "qwen2.5": "text",
    "phi3": "text",
    "gemma": "text",
    "gemma2": "text",
    "deepseek2": "text",
    "deepseek3": "text",
    "command-r": "text",
    "dbrx": "text",
    "falcon": "text",
    "bert": "text",
    "nomic-bert": "text",
    "roberta": "text",
    "nomic-embed": "embeddings",
    "bge": "embeddings",
    "starcoder": "text",
    "gpt2": "text",
    "gptj": "text",
    "gptneox": "text",
    "mpt": "text",
    "bloom": "text",
    "olmo": "text",
    "granite": "text",
    "solar": "text",
    "nemotron": "text",
    "aya": "text",
    "exaone": "text",
    "minicpm": "text",
    "internlm2": "text",
    "stablelm": "text",
    "codestral": "text",
    "phi": "text",
    "llava": "multimodal",
    "llava-llama": "multimodal",
    "cogvlm": "multimodal",
    "minicpmv": "multimodal",
    "qwen2-vl": "multimodal",
    "qwen2.5-vl": "multimodal",
    "flux": "image",
    "stable_diffusion": "image",
    "sd": "image",
    "sdxl": "image",
    "sd3": "image",
    "sd3.5": "image",
    "ltx-video": "video",
    "wan2.1": "video",
    "wan2.2": "video",
    "z-image": "image",
}


def ensure_dirs() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)


_settings_lock = threading.Lock()
_settings_cache: dict[str, Any] | None = None
_settings_cache_time: float = 0
_SETTINGS_CACHE_TTL = 60.0


def _read_settings_from_disk() -> dict[str, Any]:
    ensure_dirs()
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            saved = json.load(f)
        return saved
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def load_settings() -> dict[str, Any]:
    global _settings_cache, _settings_cache_time
    now = time.time()
    with _settings_lock:
        if (
            _settings_cache is not None
            and now - _settings_cache_time < _SETTINGS_CACHE_TTL
        ):
            return _settings_cache
        result = _read_settings_from_disk()
        # Don't cache fallback defaults if the config file exists (may be a read race)
        if result or not os.path.exists(CONFIG_FILE):
            _settings_cache = result
            _settings_cache_time = now
        return result


def save_settings(settings: dict[str, Any]) -> None:
    with _settings_lock:
        ensure_dirs()
        current = _read_settings_from_disk()
        current.update(settings)
        tmp = CONFIG_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(current, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, CONFIG_FILE)
        _settings_cache = current
        _settings_cache_time = time.time()


_models_cache: list[dict[str, Any]] | None = None
_models_cache_time: float = 0
_models_cache_lock = threading.Lock()
_MODELS_CACHE_TTL = 60.0


_QUANT_SUFFIX = re.compile(
    r"-[QKqk]\d+(?:_[A-Z0-9]+)*$"
    r"|\.(?:gguf|ggml)$"
    r"|-[iI][Mm][Ll]\d+$"
)

_KNOWN_BRANDS: set[str] = {
    "qwen",
    "llama",
    "gpt",
    "phi",
    "gemma",
    "mistral",
    "deepseek",
    "codestral",
    "dbrx",
    "command",
    "nemotron",
    "mixtral",
    "olmo",
    "granite",
    "aya",
    "bloom",
    "falcon",
    "solar",
    "starcoder",
}


def _generate_display_name(model_id: str) -> str:
    raw = re.sub(_QUANT_SUFFIX, "", model_id)
    segments = [s for s in raw.split("-") if s]
    if not segments:
        return model_id

    result: list[str] = []
    for s in segments:
        if re.match(r"^\d+\.?\d*[bB]$", s):
            result.append(s.upper())
        elif re.match(r"^\d+\.?\d*$", s):
            result.append(s)
        elif s.lower() in _KNOWN_BRANDS:
            result.append(s[0].upper() + s[1:])
        elif s.startswith("(") and s.endswith(")"):
            inner = s[1:-1]
            result.append("(" + (inner[0].upper() + inner[1:] if inner else "") + ")")
        else:
            result.append(s.capitalize())

    return " ".join(result) if result else model_id


def list_models() -> list[dict[str, Any]]:
    global _models_cache, _models_cache_time
    now = time.time()
    with _models_cache_lock:
        if _models_cache is not None and (now - _models_cache_time) < _MODELS_CACHE_TTL:
            return list(_models_cache)
    ensure_dirs()
    models: list[dict[str, Any]] = []
    try:
        for f in os.listdir(MODELS_DIR):
            if f.endswith(SUPPORTED_EXTENSIONS):
                path = os.path.join(MODELS_DIR, f)
                try:
                    size_bytes = os.path.getsize(path)
                    mtime = os.path.getmtime(path)
                except FileNotFoundError:
                    continue
                size_gb = size_bytes / (1024**3)
                model_id = f
                for ext in SUPPORTED_EXTENSIONS:
                    if model_id.endswith(ext):
                        model_id = model_id[: -len(ext)]
                        break
                mtype = _infer_model_type_from_gguf(path)
                models.append(
                    {
                        "id": model_id,
                        "name": _generate_display_name(model_id),
                        "object": "model",
                        "created": int(mtime),
                        "owned_by": "user",
                        "file": f,
                        "size_gb": round(size_gb, 2),
                        "path": path,
                        "type": mtype or "text",
                    }
                )
    except FileNotFoundError:
        pass
    with _models_cache_lock:
        if models:
            _models_cache = models
            _models_cache_time = now
    return models


def find_model(model_id: str) -> dict[str, Any] | None:
    models = list_models()
    for m in models:
        if m["id"] == model_id or m["file"] == model_id:
            return m
    return None


def get_default_model_path() -> str | None:
    settings = load_settings()
    model_id = settings.get("default_model")
    if model_id:
        m = find_model(model_id)
        if m:
            return m["path"]

    models = list_models()
    if models:
        return models[0]["path"]
    return None


def _find_gguf_in_repo(repo_id: str, token: str | None = None) -> str:
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id, repo_type="model", token=token)
    model_files = [
        f for f in files if f.endswith(SUPPORTED_EXTENSIONS) and not f.startswith(".")
    ]
    if not model_files:
        raise FileNotFoundError(
            f"No supported model files found in {repo_id}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Separate GGUF files (quantized) from safetensors/ckpt (raw)
    gguf_files = [f for f in model_files if f.endswith((".gguf", ".ggml"))]
    raw_files = [f for f in model_files if f.endswith((".safetensors", ".ckpt"))]

    # Prefer GGUF: Q4_K_M or Q5_K_M (best quality/speed tradeoff),
    # then any Q4/Q5, then fall back to first GGUF, then first raw.
    def _quant_priority(name: str) -> int:
        lower = name.lower()
        if "q4_k_m" in lower or "q5_k_m" in lower or "q4km" in lower:
            return 0
        if "q4" in lower or "q5" in lower:
            return 1
        if "q8" in lower:
            return 2
        if "q3" in lower or "q2" in lower:
            return 3
        if "q6" in lower:
            return 4
        return 5

    if gguf_files:
        gguf_files.sort(key=_quant_priority)
        return gguf_files[0]
    # No GGUF — return first safetensors file (sd-server loads these natively)
    raw_files.sort()
    return raw_files[0]


# Patterns for video model auxiliary files (VAE, T5 text encoder)
_VIDEO_VAE_PATTERNS = re.compile(r"(vae|wan_vae|ltx_vae|ltx-video-vae)", re.IGNORECASE)
_VIDEO_T5_PATTERNS = re.compile(r"(t5|umt5|t5xxl|t5-xl|text_encoder)", re.IGNORECASE)


def _find_video_model_files(
    repo_id: str, token: str | None = None
) -> dict[str, str | None]:
    """Scan a HF repo for video model components: diffusion, VAE, T5 encoder.

    Returns ``{"diffusion": str, "vae": str | None, "t5": str | None}``
    with filenames relative to repo root. The diffusion model is selected
    with the same GGUF-preference logic as ``_find_gguf_in_repo``.
    """
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id, repo_type="model", token=token)
    model_files = [
        f for f in files if f.endswith(SUPPORTED_EXTENSIONS) and not f.startswith(".")
    ]

    diffusion: str | None = None
    vae: str | None = None
    t5: str | None = None

    gguf_candidates: list[str] = []
    raw_candidates: list[str] = []

    for f in model_files:
        lower = f.lower()
        # Categorise by component type
        if _VIDEO_VAE_PATTERNS.search(lower):
            vae = f
        elif _VIDEO_T5_PATTERNS.search(lower):
            t5 = f
        elif f.endswith((".gguf", ".ggml")):
            gguf_candidates.append(f)
        else:
            raw_candidates.append(f)

    if gguf_candidates:

        def _qprio(n: str) -> int:
            lower = n.lower()
            if "q4_k_m" in lower or "q5_k_m" in lower:
                return 0
            if "q4" in lower or "q5" in lower:
                return 1
            if "q8" in lower:
                return 2
            if "q3" in lower or "q2" in lower:
                return 3
            if "q6" in lower:
                return 4
            return 5

        gguf_candidates.sort(key=_qprio)
        diffusion = gguf_candidates[0]
    elif raw_candidates:
        raw_candidates.sort()
        diffusion = raw_candidates[0]

    if not diffusion:
        raise FileNotFoundError(
            f"No supported model files found in {repo_id}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return {"diffusion": diffusion, "vae": vae, "t5": t5}


def pull_video_model(model_id: str, token: str | None = None) -> dict[str, str | None]:
    """Download a video model (diffusion + optional VAE + optional T5).

    Returns ``{"diffusion": str, "vae": str | None, "t5": str | None}``
    with absolute local paths. Saves metadata to ``engine_settings.json``.
    """
    from huggingface_hub import hf_hub_download

    ensure_dirs()
    os.makedirs(MODELS_DIR, exist_ok=True)

    repo_id = model_id
    filename = ""
    if "/" in model_id:
        parts = model_id.rsplit("/", 1)
        if "." in parts[1]:
            repo_id = parts[0]
            filename = parts[1]
    if filename:
        components = {"diffusion": filename, "vae": None, "t5": None}
    else:
        components = _find_video_model_files(repo_id, token)

    result: dict[str, str | None] = {"diffusion": None, "vae": None, "t5": None}
    for key in ("diffusion", "vae", "t5"):
        fname = components.get(key)
        if not fname:
            continue
        local_path = os.path.join(MODELS_DIR, os.path.basename(fname))
        if os.path.exists(local_path):
            try:
                size = os.path.getsize(local_path)
                if size < 1024:
                    os.remove(local_path)
                else:
                    result[key] = local_path
                    continue
            except OSError:
                pass
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            token=token,
            local_dir=MODELS_DIR,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        result[key] = local_path

    # Save metadata to engine_settings.json
    settings = load_settings()
    model_name = os.path.basename(result["diffusion"] or "")
    for ext in SUPPORTED_EXTENSIONS:
        if model_name.endswith(ext):
            model_name = model_name[: -len(ext)]
            break
    settings["default_model"] = model_name
    settings["model_type"] = "video"

    vae_path = result.get("vae")
    t5_path = result.get("t5")
    if vae_path:
        settings["video_vae_path"] = vae_path
    if t5_path:
        settings["video_t5_path"] = t5_path

    save_settings(settings)

    # Invalidate models cache
    global _models_cache_time
    with _models_cache_lock:
        _models_cache_time = 0

    return result


def _fetch_hf_context_length(repo_id: str) -> int | None:
    """Fetch model context_length from HuggingFace API config.json."""
    try:
        import json
        import urllib.request

        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "endpoint-engine/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode())
        config_data = data.get("config") or {}
        if not isinstance(config_data, dict):
            return None
        ctx = (
            config_data.get("max_position_embeddings")
            or config_data.get("n_positions")
            or config_data.get("n_ctx")
        )
        return int(ctx) if ctx else None
    except Exception:
        return None


def _read_gguf_context_length(path: str) -> int | None:
    """Read context_length from GGUF file metadata.

    The GGUF metadata stores context length under architecture-specific keys
    like ``llama.context_length``, ``bert.context_length``, etc. We scan all
    metadata key-value pairs and return the first matching ``context_length``.
    """
    try:
        with open(path, "rb") as f:
            magic = struct.unpack("<I", f.read(4))[0]
            if magic != 0x46554747:  # "GGUF" LE
                return None
            f.read(4)  # version (uint32)
            f.read(8)  # tensor_count (uint64)
            metadata_count = struct.unpack("<Q", f.read(8))[0]

            for _ in range(metadata_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key = f.read(key_len).decode("utf-8", errors="replace")
                value_type = struct.unpack("<I", f.read(4))[0]

                # GGUF value type constants
                t_u8 = 0
                t_i8 = 1
                t_u16 = 3
                t_i16 = 4
                t_i32 = 5
                t_u32 = 6
                t_f32 = 2
                t_f64 = 14
                t_bool = 7
                t_str = 8
                t_arr = 12

                if value_type in (t_u32, t_i32):
                    val = struct.unpack(
                        "<I" if value_type == t_u32 else "<i", f.read(4)
                    )[0]
                    if "context_length" in key:
                        return int(val)
                elif value_type in (t_u16, t_i16):
                    f.read(2)
                elif value_type in (t_u8, t_i8, t_bool):
                    f.read(1)
                elif value_type in (t_f32,):
                    f.read(4)
                elif value_type in (t_f64,):
                    f.read(8)
                elif value_type == t_str:
                    str_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(str_len)
                elif value_type == t_arr:
                    element_type = struct.unpack("<I", f.read(4))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    # Scan all elements for a context_length array colliding with key name
                    if "context_length" in key:
                        f.seek(-12, 1)  # rewind header
                        return None  # complex type for context_length — skip
                    for _ in range(arr_len):
                        if element_type in (t_u32, t_i32):
                            f.read(4)
                        elif element_type == t_str:
                            el_len = struct.unpack("<Q", f.read(8))[0]
                            f.read(el_len)
                        else:
                            return None
                else:
                    return None
            return None
    except Exception:
        return None


def _read_gguf_metadata_value(path: str, target_key: str) -> str | None:
    """Read a string metadata value from a GGUF file header.

    Scans metadata key-value pairs and returns the value for ``target_key``
    if found and of string type. Returns None if key is absent, value is
    not a string, or any parsing error occurs.
    """
    try:
        with open(path, "rb") as f:
            magic = struct.unpack("<I", f.read(4))[0]
            if magic != 0x46554747:
                return None
            f.read(4)  # version
            f.read(8)  # tensor_count
            metadata_count = struct.unpack("<Q", f.read(8))[0]

            for _ in range(metadata_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key = f.read(key_len).decode("utf-8", errors="replace")
                value_type = struct.unpack("<I", f.read(4))[0]

                if value_type == 8:  # t_str
                    str_len = struct.unpack("<Q", f.read(8))[0]
                    val = f.read(str_len).decode("utf-8", errors="replace")
                    if key == target_key:
                        return val
                elif value_type in (0, 1, 7):  # t_u8, t_i8, t_bool
                    f.read(1)
                elif value_type in (2,):  # t_f32
                    f.read(4)
                elif value_type in (3, 4):  # t_u16, t_i16
                    f.read(2)
                elif value_type in (5, 6):  # t_i32, t_u32
                    f.read(4)
                elif value_type in (14,):  # t_f64
                    f.read(8)
                elif value_type == 12:  # t_arr
                    # Array — not relevant for scalar string lookups
                    return None
                else:
                    return None  # unknown type — cannot skip safely
            return None
    except Exception:
        return None


def _read_gguf_architecture(path: str) -> str | None:
    """Read the ``general.architecture`` field from a GGUF file header.

    Returns the architecture name (e.g. ``llama``, ``flux``, ``qwen2``)
    or None if the file is not a valid GGUF or the key is absent.
    """
    val = _read_gguf_metadata_value(path, "general.architecture")
    return val.lower() if val else None


def _infer_model_type_from_gguf(path: str) -> str | None:
    """Infer model type from a GGUF file's architecture metadata.

    Returns one of ``text``, ``image``, ``multimodal``, ``video``,
    ``voice``, ``embeddings``, or None if undetermined.
    """
    arch = _read_gguf_architecture(path)
    if arch:
        return _GGUF_ARCH_TYPE_MAP.get(arch)
    return None


def _fetch_hf_model_type(repo_id: str, token: str | None = None) -> str | None:
    """Fetch model type from HuggingFace API pipeline_tag.

    Returns mapped type string (``text``, ``image``, etc.) or None.
    """
    try:
        import json
        import urllib.request

        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "endpoint-engine/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode())
        pipeline_tag = data.get("pipeline_tag", "")
        return _HF_MODEL_TYPE_MAP.get(pipeline_tag) if pipeline_tag else None
    except Exception:
        return None


def _infer_model_type(repo_id: str, model_path: str | None = None) -> str:
    """Determine model type from best available source.

    Priority:
    1. GGUF metadata (``general.architecture``) — accurate for all GGUF models
    2. HF API ``pipeline_tag`` — available pre-download
    3. Fallback: ``text`` for backwards compatibility
    """
    if model_path and model_path.endswith((".gguf", ".ggml")):
        gguf_type = _infer_model_type_from_gguf(model_path)
        if gguf_type:
            return gguf_type

    hf_type = _fetch_hf_model_type(repo_id)
    if hf_type:
        return hf_type

    return "text"


def pull_model(model_id: str, token: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    ensure_dirs()

    os.makedirs(MODELS_DIR, exist_ok=True)

    repo_id = model_id
    filename = ""

    if "/" in model_id:
        parts = model_id.rsplit("/", 1)
        if "." in parts[1]:
            repo_id = parts[0]
            filename = parts[1]
        else:
            repo_id = model_id
            try:
                filename = _find_gguf_in_repo(repo_id, token)
            except Exception as e:
                raise ValueError(f"Cannot find GGUF file in {repo_id}: {e}") from None
    else:
        filename = _find_gguf_in_repo(repo_id, token)

    local_path = os.path.join(MODELS_DIR, os.path.basename(filename))

    if os.path.exists(local_path):
        try:
            size = os.path.getsize(local_path)
            if size < 1024:  # < 1KB = truncated
                os.remove(local_path)
            else:
                return local_path
        except OSError:
            pass

    download_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        token=token,
        local_dir=MODELS_DIR,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    settings = load_settings()
    model_name = os.path.basename(download_path)
    for ext in SUPPORTED_EXTENSIONS:
        if model_name.endswith(ext):
            model_name = model_name[: -len(ext)]
            break
    settings["default_model"] = model_name

    # Auto-detect model_type — GGUF metadata first, HF API second, text fallback
    model_type = _infer_model_type_from_gguf(download_path)
    if not model_type:
        model_type = _fetch_hf_model_type(repo_id, token)
    if model_type:
        settings["model_type"] = model_type

    # Auto-detect context_length — prefer GGUF metadata (accurate for all model
    # types including Flux, vision, etc.), fall back to HuggingFace API config.
    ctx = _read_gguf_context_length(download_path)
    if not ctx or ctx < 128:
        ctx = _fetch_hf_context_length(repo_id)
    if ctx and ctx >= 128:
        settings["context_length"] = ctx
        existing_max = settings.get("max_tokens", 0)
        if existing_max is None or existing_max <= 0 or existing_max > ctx:
            settings["max_tokens"] = ctx

    save_settings(settings)

    # Invalidate models cache so list_models picks up the new file immediately
    global _models_cache_time
    with _models_cache_lock:
        _models_cache_time = 0

    return download_path


def remove_model(model_id: str) -> bool:
    model = find_model(model_id)
    if not model:
        return False
    path = model.get("path")
    if path and os.path.exists(path):
        os.remove(path)
        global _models_cache_time
        with _models_cache_lock:
            _models_cache_time = 0
        return True
    return False


def detect_gpu_count() -> int:
    """Detect number of CUDA GPUs available via nvidia-smi.

    Returns 0 if no CUDA runtime is available (no NVIDIA driver, no GPUs).
    Safe to call on CPU-only and TPU instances — all exceptions are caught.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            gpu_lines = [
                ln.strip() for ln in result.stdout.strip().split("\n") if ln.strip()
            ]
            return len(gpu_lines)
    except Exception:
        pass
    return 0


def get_engine_args() -> list[str]:
    settings = load_settings()
    args = []

    ctx = settings.get("context_length")
    if ctx is not None and ctx >= 128:
        args.extend(["-c", str(ctx)])

    batch = settings.get("batch_size") or max(128, min((ctx or 8192) // 16, 2048))
    args.extend(["-b", str(batch)])

    # Thread tuning: GPU mode uses fewer CPU threads (GPU handles most compute)
    cpu_count = os.cpu_count() or 4
    gpu_count = detect_gpu_count()
    threads = settings.get("threads")
    if threads is None:
        if gpu_count > 0:
            threads = max(4, cpu_count // 2)
        else:
            threads = cpu_count
    threads = min(threads, cpu_count)
    args.extend(["-t", str(threads)])
    args.extend(["-tb", str(max(1, threads // 2))])

    if settings.get("flash_attn"):
        args.extend(["--flash-attn", "on"])

    args.append("--cont-batching")

    # ngl (GPU layers): auto-detect GPU if not configured, then verify
    # CUDA runtime is actually available before passing -ngl.
    # This protects against CPU-only binaries with ngl configured.
    ngl = settings.get("ngl")
    if ngl is None or ngl <= 0:
        if gpu_count > 0:
            ngl = 999  # Auto-detect: offload all layers to available GPU(s)
    if ngl is not None and ngl > 0:
        if gpu_count > 0:
            args.extend(["-ngl", str(ngl)])
            # Multi-GPU tensor split: distribute layers across all GPUs
            tensor_split = settings.get("tensor_split")
            if not tensor_split and gpu_count > 1:
                tensor_split = ",".join(["1"] * gpu_count)
            if tensor_split:
                args.extend(["--tensor-split", tensor_split])
        # else: CUDA runtime unavailable but ngl was set — silently drop
        # (defense in depth: CPU-only binary, TPU instance, or CUDA build failed)

    if settings.get("mlock"):
        args.append("--mlock")

    if settings.get("no_mmap"):
        args.append("--no-mmap")

    cache_size = settings.get("cache_size")
    if cache_size is not None and cache_size > 0:
        args.extend(["--cache-size", str(cache_size)])

    chat_template = settings.get("chat_template")
    if chat_template:
        args.extend(["--chat-template", chat_template])

    return args


_PROMPT_FORMATTER_CACHE: dict[str, Any] = {}
_PROMPT_FORMATTER_LOCK = threading.Lock()


def format_chat_prompt(messages: list[dict[str, str]], model_path: str) -> str:
    lower = model_path.lower()
    with _PROMPT_FORMATTER_LOCK:
        formatter = _PROMPT_FORMATTER_CACHE.get(lower)
        if formatter is None:
            if "qwen" in lower or "qwq" in lower:
                formatter = _format_qwen
            elif "llama" in lower or "mistral" in lower:
                formatter = _format_llama
            elif "phi" in lower:
                formatter = _format_phi
            elif "gemma" in lower:
                formatter = _format_gemma
            elif "deepseek" in lower:
                formatter = _format_deepseek
            elif "command-r" in lower or "c4ai" in lower:
                formatter = _format_command
            elif "dbrx" in lower:
                formatter = _format_dbrx
            else:
                formatter = _format_llama
            _PROMPT_FORMATTER_CACHE[lower] = formatter
    return formatter(messages)


def _format_qwen(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    has_system = any(m["role"] == "system" for m in messages)
    if not has_system:
        parts.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        elif role == "tool":
            parts.append(f"<|im_start|>tool\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _format_llama(messages: list[dict[str, str]]) -> str:
    parts: list[str] = ["<|begin_of_text|>"]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(
                f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
            )
        elif role == "user":
            parts.append(
                f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            )
        elif role == "assistant":
            parts.append(
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
            )
        elif role == "tool":
            parts.append(
                f"<|start_header_id|>tool<|end_header_id|>\n\n{content}<|eot_id|>"
            )
    parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(parts)


def _format_phi(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|system|>\n{content}<|end|>\n")
        elif role == "user":
            parts.append(f"<|user|>\n{content}<|end|>\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}<|end|>\n")
        elif role == "tool":
            parts.append(f"<|tool|>\n{content}<|end|>\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def _format_gemma(messages: list[dict[str, str]]) -> str:
    parts: list[str] = ["<bos>"]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<start_of_turn>system\n{content}<end_of_turn>\n")
        elif role == "user":
            parts.append(f"<start_of_turn>user\n{content}<end_of_turn>\n")
        elif role == "assistant":
            parts.append(f"<start_of_turn>model\n{content}<end_of_turn>\n")
        elif role == "tool":
            parts.append(f"<start_of_turn>tool\n{content}<end_of_turn>\n")
    parts.append("<start_of_turn>model\n")
    return "".join(parts)


def _format_deepseek(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|begin_of_sentence|>System: {content}<|end_of_sentence|>\n")
        elif role == "user":
            parts.append(f"<|begin_of_sentence|>User: {content}<|end_of_sentence|>\n")
        elif role == "assistant":
            parts.append(
                f"<|begin_of_sentence|>Assistant: {content}<|end_of_sentence|>\n"
            )
        elif role == "tool":
            parts.append(f"<|begin_of_sentence|>Tool: {content}<|end_of_sentence|>\n")
    parts.append("<|begin_of_sentence|>Assistant: ")
    return "".join(parts)


def _format_command(messages: list[dict[str, str]]) -> str:
    parts: list[str] = ["<BOS_TOKEN>"]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(
                f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{content}<|END_OF_TURN_TOKEN|>"
            )
        elif role == "user":
            parts.append(
                f"<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{content}<|END_OF_TURN_TOKEN|>"
            )
        elif role == "assistant":
            parts.append(
                f"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>{content}<|END_OF_TURN_TOKEN|>"
            )
        elif role == "tool":
            parts.append(
                f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{content}<|END_OF_TURN_TOKEN|>"
            )
    parts.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>")
    return "".join(parts)


def _format_dbrx(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        elif role == "tool":
            parts.append(f"<|im_start|>tool\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)
