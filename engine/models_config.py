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
import logging
import os
import re
import struct
import subprocess
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

MODELS_DIR = os.path.join("/", "kaggle", "working", "models")
CONFIG_FILE = os.path.join("/", "kaggle", "working", "engine_settings.json")

KAGGLE_INPUT_DIR = os.path.join("/", "kaggle", "input")
"""Standard Kaggle input directory where datasets are mounted."""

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
    "lumina2": "image",
    # ── Additional LLM architectures ──────────────────────────
    "llama3": "text",
    "llama4": "text",
    "phi4": "text",
    "qwen3": "text",
    "qwen2-audio": "multimodal",
    "deepseek2-lite": "text",
    "deepseek-v2": "text",
    "deepseek-v3": "text",
    "glm4": "text",
    "chatglm": "text",
    "yi": "text",
    "yi-vl": "multimodal",
    "rwkv": "text",
    "command-r7b": "text",
    "command-r-plus": "text",
    "olmo2": "text",
    "smollm": "text",
    "smollm2": "text",
    "reader-lm": "text",
    "granitemoe": "text",
    "granite3": "text",
    "granite4": "text",
    "dbrx": "text",
    "nemotron-mini": "text",
    # ── Embedding architectures ───────────────────────────────
    "jina-embed": "embeddings",
    "jina-embeddings-v2": "embeddings",
    "gte": "embeddings",
    "e5": "embeddings",
    "snowflake-arctic-embed": "embeddings",
    "mxbai-embed": "embeddings",
    # ── Multimodal architectures ──────────────────────────────
    "paligemma": "multimodal",
    "paligemma2": "multimodal",
    "florence2": "multimodal",
    "pixtral": "multimodal",
    "pixtral-large": "multimodal",
    "internvl": "multimodal",
    "internvl2": "multimodal",
    "internvl3": "multimodal",
    "idefics2": "multimodal",
    "idefics3": "multimodal",
    "mllama": "multimodal",
    "llama3-vl": "multimodal",
    "llama-vl": "multimodal",
    "phi-vision": "multimodal",
    # ── Image diffusion architectures ─────────────────────────
    "pixart": "image",
    "pixart-sigma": "image",
    "kolors": "image",
    "playground": "image",
    "playground-v2": "image",
    "sana": "image",
    "hunyuan-image": "image",
    "cogview": "image",
    # ── Video architectures ───────────────────────────────────
    "cogvideo": "video",
    "hunyuan-video": "video",
    "svd": "video",
    # ── Voice / Audio architectures ───────────────────────────
    "whisper": "voice",
    "bark": "voice",
    "parler": "voice",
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


def _scan_dir_for_models(directory: str) -> list[dict[str, Any]]:
    """Recursively scan a directory for GGUF/GGML model files and return model info."""
    models: list[dict[str, Any]] = []
    try:
        if not os.path.isdir(directory):
            return models
        for root, _dirs, files in os.walk(directory):
            # Skip hidden directories (starting with '.')
            rel = os.path.relpath(root, directory)
            if rel != "." and any(p.startswith(".") for p in rel.split(os.sep)):
                continue
            for f in files:
                if f.endswith(SUPPORTED_EXTENSIONS):
                    path = os.path.join(root, f)
                    try:
                        size_bytes = os.path.getsize(path)
                        mtime = os.path.getmtime(path)
                    except FileNotFoundError:
                        continue
                    size_gb = size_bytes / (1024**3)
                    display_name = _generate_display_name(f)
                    models.append(
                        {
                            "id": display_name,
                            "name": display_name,
                            "path": path,
                            "size_bytes": size_bytes,
                            "size_gb": round(size_gb, 2),
                            "created": int(mtime),
                            "type": _infer_model_type_from_gguf(path) or "text",
                            "owned_by": "user",
                        }
                    )
    except OSError:
        pass
    return models


def _scan_kaggle_input() -> list[dict[str, Any]]:
    """Scan all Kaggle Dataset inputs for model files."""
    models: list[dict[str, Any]] = []
    try:
        if not os.path.isdir(KAGGLE_INPUT_DIR):
            return models
        for dataset_dir in os.listdir(KAGGLE_INPUT_DIR):
            ds_path = os.path.join(KAGGLE_INPUT_DIR, dataset_dir)
            if os.path.isdir(ds_path):
                models.extend(_scan_dir_for_models(ds_path))
    except OSError:
        pass
    return models


def list_models() -> list[dict[str, Any]]:
    global _models_cache, _models_cache_time
    now = time.time()
    with _models_cache_lock:
        if _models_cache is not None and (now - _models_cache_time) < _MODELS_CACHE_TTL:
            return list(_models_cache)
    ensure_dirs()
    models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for m in _scan_dir_for_models(MODELS_DIR):
        if m["id"] not in seen_ids:
            seen_ids.add(m["id"])
            models.append(m)
    for m in _scan_kaggle_input():
        if m["id"] not in seen_ids:
            seen_ids.add(m["id"])
            models.append(m)
    with _models_cache_lock:
        if models:
            _models_cache = models
            _models_cache_time = now
    return models


def find_model(model_id: str) -> dict[str, Any] | None:
    models = list_models()
    for m in models:
        if m["id"] == model_id or m["name"] == model_id:
            return m
        file_name = os.path.basename(m.get("path", ""))
        if file_name == model_id:
            return m
        # Also try matching with supported extensions stripped
        # (notebook convention stores default_model without .gguf)
        stripped = model_id
        for ext in SUPPORTED_EXTENSIONS:
            if stripped.endswith(ext):
                stripped = stripped[: -len(ext)]
                break
        if file_name == stripped:
            return m
        if m["id"] == stripped or m["name"] == stripped:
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


def _find_gguf_in_repo(
    repo_id: str,
    token: str | None = None,
    prefer_safetensors: bool = False,
) -> str:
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

    if gguf_files and not prefer_safetensors:
        gguf_files.sort(key=_quant_priority)
        return gguf_files[0]
    # No GGUF (or TPU backend prefers safetensors) — return first safetensors file
    raw_files.sort()
    return raw_files[0]


# Patterns for video model auxiliary files (VAE, T5 text encoder)
_VIDEO_VAE_PATTERNS = re.compile(r"(vae|wan_vae|ltx_vae|ltx-video-vae)", re.IGNORECASE)
_VIDEO_T5_PATTERNS = re.compile(r"(t5|umt5|t5xxl|t5-xl|text_encoder)", re.IGNORECASE)

# Patterns for image model auxiliary files (VAE, T5 encoder, LLM encoder)
# VAE is typically named ae.sft, ae.safetensors, or contains "vae"
# T5 is used by FLUX/SD3; LLM is used by Z-Image/lumina2
_IMAGE_VAE_PATTERNS = re.compile(r"(^ae\.|vae)", re.IGNORECASE)
_IMAGE_T5_PATTERNS = re.compile(r"(t5|t5xxl|t5-xl)", re.IGNORECASE)
_IMAGE_LLM_PATTERNS = re.compile(r"(llm|text_encoder|qwen)", re.IGNORECASE)

# GGUF architectures that are standalone diffusion models (need --diffusion-model + VAE + text encoder)
# rather than monolithic checkpoints (--model)
_SPLIT_SD_ARCHS = {
    "flux",
    "sd3",
    "sd3.5",
    "z-image",
    "lumina2",
    "ltx-video",
    "wan2.1",
    "wan2.2",
}
_MONOLITHIC_SD_ARCHS = {"stable_diffusion", "sd", "sdxl"}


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


def _find_image_model_files(
    repo_id: str, token: str | None = None
) -> dict[str, str | None]:
    """Scan a HF repo for image model auxiliary files: VAE, T5, LLM.

    Returns ``{"vae": str | None, "t5": str | None, "llm": str | None}``
    with filenames relative to repo root. The main diffusion model is
    already selected by ``_find_gguf_in_repo``.
    """
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id, repo_type="model", token=token)
    model_files = [
        f for f in files if f.endswith(SUPPORTED_EXTENSIONS) and not f.startswith(".")
    ]

    vae: str | None = None
    t5: str | None = None
    llm: str | None = None

    for f in model_files:
        lower = f.lower()
        if _IMAGE_VAE_PATTERNS.search(lower):
            if vae is None or "ae." in lower:
                vae = f
        elif _IMAGE_T5_PATTERNS.search(lower):
            if t5 is None or "t5xxl" in lower:
                t5 = f
        elif _IMAGE_LLM_PATTERNS.search(lower):
            if llm is None:
                llm = f

    return {"vae": vae, "t5": t5, "llm": llm}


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
        cache_path = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            token=token,
        )
        # Manual symlink to avoid double disk
        os.makedirs(MODELS_DIR, exist_ok=True)
        local_path = os.path.join(MODELS_DIR, os.path.basename(cache_path))
        if os.path.lexists(local_path):
            os.remove(local_path)
        os.symlink(cache_path, local_path)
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

    # Store GGUF architecture for backend routing (e.g. "ltx-video", "wan2.1")
    diffusion_path = result.get("diffusion")
    if diffusion_path and diffusion_path.endswith((".gguf", ".ggml")):
        video_arch = _read_gguf_architecture(diffusion_path)
        if video_arch:
            settings["gguf_arch"] = video_arch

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
    # GGUF v3 type sizes (string=8 and array=9 handled separately)
    _fixed_sizes: dict[int, int] = {
        0: 1,
        1: 1,
        2: 2,
        3: 2,
        4: 4,
        5: 4,
        6: 4,
        7: 1,
        10: 8,
        11: 8,
        12: 8,
    }

    def _skip_array(f, elem_type: int, count: int) -> None:
        esize = _fixed_sizes.get(elem_type)
        if esize is not None:
            f.read(count * esize)
        elif elem_type == 8:
            for _ in range(count):
                sl = struct.unpack("<Q", f.read(8))[0]
                f.read(sl)
        elif elem_type == 9:
            for _ in range(count):
                et = struct.unpack("<I", f.read(4))[0]
                al = struct.unpack("<Q", f.read(8))[0]
                _skip_array(f, et, al)
        else:
            f.read(count)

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
                elif value_type == 9:  # t_arr — skip and continue
                    elem_type = struct.unpack("<I", f.read(4))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    _skip_array(f, elem_type, arr_len)
                else:
                    size = _fixed_sizes.get(value_type)
                    if size is not None:
                        f.read(size)
                    else:
                        # Unknown type — skip 1 byte and hope for the best
                        f.read(1)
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


def _pull_model_aux_files(
    repo_id: str,
    model_path: str,
    settings: dict[str, Any],
    token: str | None = None,
) -> None:
    """Download auxiliary files (VAE, T5, LLM) for split image/video architectures.

    Scans the same HF repo for VAE/T5/LLM files when the model type is
    ``"image"`` or ``"video"`` and the GGUF architecture is known to
    require split components.  Also runs for safetensors models where
    the architecture can't be read from a GGUF header: if auxiliary
    files happen to live in the same repo they are downloaded so the
    startup code can try split mode.
    """
    from huggingface_hub import hf_hub_download

    model_type = settings.get("model_type", "")
    if model_type not in ("image", "video"):
        return

    # Video models already handled by pull_video_model — skip here if VAE paths exist
    if model_type == "video" and (
        settings.get("video_vae_path") or settings.get("video_t5_path")
    ):
        return

    try:
        extras = _find_image_model_files(repo_id, token)
    except Exception as exc:
        log.warning("Could not scan %s for auxiliary files: %s", repo_id, exc)
        return

    for key in ("vae", "t5", "llm"):
        fname = extras.get(key)
        if not fname:
            continue
        local_path = os.path.join(MODELS_DIR, os.path.basename(fname))
        if os.path.exists(local_path):
            try:
                size = os.path.getsize(local_path)
                if size < 1024:
                    os.remove(local_path)
                else:
                    settings[f"image_{key}_path"] = local_path
                    continue
            except OSError:
                pass
        try:
            cache_path = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type="model",
                token=token,
            )
            os.makedirs(MODELS_DIR, exist_ok=True)
            local_path = os.path.join(MODELS_DIR, os.path.basename(cache_path))
            if os.path.lexists(local_path):
                os.remove(local_path)
            os.symlink(cache_path, local_path)
            settings[f"image_{key}_path"] = local_path
            log.info("Downloaded %s auxiliary file: %s", key, fname)
        except Exception as exc:
            log.warning("Could not download %s (%s): %s", key, fname, exc)

    save_settings(settings)


def _post_pull_metadata(
    download_path: str,
    repo_id: str,
    token: str | None = None,
) -> str:
    """Save model metadata (type, architecture, context length) to settings
    and download any auxiliary files needed by the model.
    """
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

    # Store GGUF architecture for backend routing (e.g. "z-image", "flux")
    gguf_arch = _read_gguf_architecture(download_path)
    if gguf_arch:
        settings["gguf_arch"] = gguf_arch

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

    # Download auxiliary files (VAE, T5, LLM) for split architectures
    _pull_model_aux_files(repo_id, download_path, settings, token)

    # Invalidate models cache so list_models picks up the new file immediately
    global _models_cache_time
    with _models_cache_lock:
        _models_cache_time = 0

    return download_path


def pull_model(model_id: str, token: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    ensure_dirs()

    repo_id = model_id
    filename = ""

    # TPU backends (SGLang, JAX/Diffusers) need safetensors, not GGUF
    _accelerator = os.getenv("LLM_ACCELERATOR", "cpu").lower()
    _prefer_safetensors = _accelerator == "tpu"

    if "/" in model_id:
        parts = model_id.rsplit("/", 1)
        if "." in parts[1]:
            repo_id = parts[0]
            filename = parts[1]
        else:
            repo_id = model_id
            try:
                filename = _find_gguf_in_repo(
                    repo_id, token, prefer_safetensors=_prefer_safetensors
                )
            except Exception as e:
                raise ValueError(f"Cannot find GGUF file in {repo_id}: {e}") from None
    else:
        filename = _find_gguf_in_repo(
            repo_id, token, prefer_safetensors=_prefer_safetensors
        )

    local_path = os.path.join(MODELS_DIR, os.path.basename(filename))

    if os.path.exists(local_path):
        try:
            size = os.path.getsize(local_path)
            if size < 1024:  # < 1KB = truncated
                os.remove(local_path)
            else:
                # Model file cached — still run metadata + auxiliary file download
                return _post_pull_metadata(local_path, repo_id, token)
        except OSError:
            pass

    download_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        token=token,
    )
    # Manual symlink to avoid double disk (local_dir copies in new HF hub)
    os.makedirs(MODELS_DIR, exist_ok=True)
    local_path = os.path.join(MODELS_DIR, os.path.basename(download_path))
    if os.path.lexists(local_path):
        os.remove(local_path)
    os.symlink(download_path, local_path)
    download_path = local_path

    return _post_pull_metadata(download_path, repo_id, token)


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
                # Ensure layer-wise split mode for optimal PCIe performance (no NVLink)
                args.extend(["-sm", "layer"])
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
        if os.path.exists(chat_template):
            args.extend(["--chat-template", chat_template])
        else:
            log.warning(
                "chat_template file not found: %s — skipping",
                chat_template,
            )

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
