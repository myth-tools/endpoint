# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint Master Build Script
Generates the Kaggle notebook (endpoint_setup.ipynb) and kernel-metadata.json
from endpoint-config.yaml configuration.

Usage:
    python3 scripts/master_build_notebook.py
    python3 scripts/master_build_notebook.py --config llm-config-node2.yaml
"""

import argparse
import base64
import json
import os
import shlex
import sys
import tempfile
import tomllib
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from importlib.metadata import version as _v

    _VERSION = _v("endpoint-vps")
except Exception:
    _pp = os.path.join(REPO_ROOT, "pyproject.toml")
    if os.path.exists(_pp):
        with open(_pp, "rb") as _f:
            _VERSION = tomllib.load(_f)["project"]["version"]
    else:
        _VERSION = "0.0.0"

_USER_AGENT = f"endpoint-cli/{_VERSION}"
ENGINE_OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "endpoint-engine-output")

# Accelerator maps — mirrors endpoint.core
_KAGGLE_LABEL_MAP: dict[str, str] = {
    "cpu": "CPU",
    "gpu_t4": "GPU T4 x2",
    "gpu_p100": "GPU P100",
    "tpu": "TPU v5e-8",
}
_KAGGLE_ENABLE_GPU: set[str] = {"gpu_t4", "gpu_p100"}
_KAGGLE_ENABLE_TPU: set[str] = {"tpu"}


def load_config(config_path: str) -> dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    try:
        import yaml
    except ImportError:
        # Fallback: basic YAML parser for flat key:value configs
        cfg_fallback: dict[str, Any] = {}
        with open(config_path, encoding="utf-8") as f:
            for line in f:
                clean = line.strip()
                if not clean or clean.startswith("#") or ":" not in clean:
                    continue
                key, _, val = clean.partition(":")
                val = val.split("#")[0].strip()
                cfg_fallback[key.strip()] = val.strip().strip('"').strip("'")
        print(
            "[WARN] PyYAML not available — using fallback parser (nested keys ignored)"
        )
        return cfg_fallback
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError("Config must be a mapping")
        return cfg
    except Exception:
        raise


def get(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k, default)
        if node is None:
            return default
    return node


def compute_signal_topic(username: str, topic_prefix: str) -> str:
    import hashlib

    h = hashlib.sha256(username.encode()).hexdigest()[:12]
    return f"{topic_prefix}-{h}".lower()


def encode_file(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Asset not found: {path}")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _detect_kaggle_username(cfg: dict[str, Any]) -> str:
    username = get(cfg, "identity", "kaggle_username", default="") or ""
    if username:
        return username
    _env = os.environ.get("KAGGLE_USERNAME", "") or ""
    if _env:
        return _env
    try:
        import json as _json

        _kj = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.exists(_kj):
            with open(_kj) as _f:
                _data = _json.load(_f)
            _u = str(_data.get("username", "") or "")
            if _u:
                return _u
    except Exception:
        pass
    try:
        import subprocess as _sp

        r = _sp.run(
            ["kaggle", "config", "view"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in r.stdout.splitlines():
            if "username" in line.lower():
                _p = line.split(":")
                if len(_p) >= 2:
                    return _p[-1].strip()
    except Exception:
        pass
    return ""


def build_notebook(
    cfg: dict[str, Any],
) -> dict[str, Any]:
    username = _detect_kaggle_username(cfg)
    kaggle_dataset = get(cfg, "kaggle_dataset", default="") or ""
    engine_version = get(cfg, "engine", "version", default="")
    engine_accelerator = get(cfg, "engine", "accelerator", default="cpu")
    topic_prefix = get(cfg, "signal", "topic_prefix", default="")
    engine_port = get(cfg, "engine", "engine_port", default=5003)
    llm_port = get(cfg, "llm", "port", default=8080)
    sd_port = get(cfg, "image", "port", default=8081)

    if not engine_version:
        raise ValueError("Missing engine.version in config.")
    if not topic_prefix:
        raise ValueError("Missing signal.topic_prefix in config.")
    if not username:
        print("[WARN] kaggle_username not set — notebook will need manual config")

    signal_topic = compute_signal_topic(username, topic_prefix)

    sys_pkgs_list = list(
        dict.fromkeys(
            get(
                cfg,
                "packages",
                "system",
                default=[
                    "curl",
                    "wget",
                    "tar",
                    "jq",
                    "python3-dev",
                    "pip",
                ],
            )
        )
    )
    sys_pkgs = shlex.join(sys_pkgs_list)

    py_pkgs_list = list(
        dict.fromkeys(
            get(
                cfg,
                "packages",
                "python",
                default=[
                    "huggingface_hub",
                    "requests",
                    "fastapi",
                    "uvicorn[standard]",
                    "pydantic",
                ],
            )
        )
    )
    for pkg in ["huggingface_hub", "fastapi", "uvicorn[standard]", "pydantic"]:
        if pkg not in py_pkgs_list:
            py_pkgs_list.append(pkg)
    if engine_accelerator == "tpu":
        for pkg in ["sglang", "diffusers", "transformers", "accelerate"]:
            if pkg not in py_pkgs_list:
                py_pkgs_list.append(pkg)
    py_pkgs = shlex.join(py_pkgs_list)

    # Resolve default model — either explicit or from models list
    default_model = get(cfg, "default_model", default="") or ""
    default_model_file = get(cfg, "default_model_file", default="") or ""
    model_source = get(cfg, "model_source", default="huggingface") or "huggingface"
    if not default_model or not default_model_file:
        models_list: list[dict[str, Any]] = get(cfg, "models", default=[])
        default_idx = get(cfg, "default_model_index", default=0)
        if not models_list:
            default_idx = 0
        elif default_idx >= len(models_list):
            default_idx = len(models_list) - 1
        # When using Kaggle Dataset, don't fall back to a random HF model
        if (
            model_source != "kaggle"
            and models_list
            and 0 <= default_idx < len(models_list)
        ):
            entry = models_list[default_idx]
            if not default_model:
                default_model = str(entry.get("hf_repo", ""))
            if not default_model_file:
                default_model_file = str(entry.get("hf_file", ""))
    # Auto-discover GGUF file from HuggingFace if still unknown
    if not default_model_file and default_model:
        try:
            import json
            import urllib.request

            url = f"https://huggingface.co/api/models/{default_model}"
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            siblings = data.get("siblings") or []
            gguf_files = [
                s["rfilename"]
                for s in siblings
                if s.get("rfilename", "").endswith(".gguf")
            ]
            if gguf_files:
                q4km = [f for f in gguf_files if "q4_k_m" in f.lower()]
                default_model_file = (q4km or gguf_files)[0]
        except Exception:
            pass
    # Pass full model list as JSON for runtime switching
    models_list_raw = get(cfg, "models", default=[])
    context_length = get(cfg, "llm", "context_length")
    batch_size = get(cfg, "llm", "batch_size")
    flash_attn = str(get(cfg, "llm", "flash_attn")).lower() in [
        "true",
        "1",
        "yes",
    ]
    max_tokens = get(cfg, "llm", "max_tokens") or context_length
    llm_temperature = get(cfg, "llm", "temperature")
    llm_top_p = get(cfg, "llm", "top_p")
    llm_top_k = get(cfg, "llm", "top_k")
    llm_repeat_penalty = get(cfg, "llm", "repeat_penalty")
    llm_ngl = get(cfg, "llm", "ngl", default=0)
    llm_tensor_split = get(cfg, "llm", "tensor_split", default="")
    kaggle_dataset = get(cfg, "kaggle_dataset", default="") or ""
    kaggle_dataset_ref = get(cfg, "kaggle_dataset_ref", default="") or ""
    engine_dataset_ref = get(cfg, "engine", "engine_dataset_ref", default="") or ""
    hf_token = get(cfg, "huggingface", "token", default="") or ""
    api_key = os.environ.get("ENDPOINT_API_KEY", "")

    # Image generation settings
    image_steps = get(cfg, "image", "steps", default="")
    image_cfg_scale = get(cfg, "image", "cfg_scale", default="")
    image_width = get(cfg, "image", "width", default="")
    image_height = get(cfg, "image", "height", default="")
    image_sampler = get(cfg, "image", "sampler", default="euler")

    # Video generation settings (read from config, fall back to image defaults)
    video_fps = get(cfg, "video", "fps", default=12)
    video_frames = get(cfg, "video", "frames", default=41)
    video_cfg_scale = get(cfg, "video", "cfg_scale", default="")
    video_steps = get(cfg, "video", "steps", default="")
    video_sampler = get(cfg, "video", "sampler", default="euler")

    # Infer model_type from HF API, kaggle dataset name, or default to "text"
    model_type = "text"
    default_model_raw = default_model or ""
    if default_model_raw:
        try:
            import json as _json
            import urllib.request as _ur

            _url = f"https://huggingface.co/api/models/{default_model_raw}"
            _req = _ur.Request(_url, headers={"User-Agent": _USER_AGENT})
            with _ur.urlopen(_req, timeout=10) as _resp:
                _data = _json.loads(_resp.read().decode())
            _pipeline_tag = _data.get("pipeline_tag", "")
            # Mirror _HF_MODEL_TYPE_MAP from commands.py
            _type_map = {
                "text-generation": "text",
                "text-to-image": "image",
                "image-classification": "image",
                "image-to-text": "image",
                "image-text-to-text": "multimodal",
                "automatic-speech-recognition": "voice",
                "text-to-speech": "voice",
                "video-classification": "video",
                "text-to-video": "video",
                "image-to-video": "video",
                "video-to-video": "video",
            }
            model_type = _type_map.get(_pipeline_tag, "text")
        except Exception:
            pass
    elif model_source == "kaggle":
        # Kaggle-sourced models: HF API unavailable at build time.
        # Leave model_type empty so the engine reads it from GGUF header.
        model_type = ""

    os_engine_path = os.path.join(REPO_ROOT, "engine", "engine.py")
    models_config_path = os.path.join(REPO_ROOT, "engine", "models_config.py")
    os_engine_b64 = encode_file(os_engine_path)
    models_config_b64 = encode_file(models_config_path)

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Endpoint — Free Open-Source LLM VPS\n"],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Stage 0: Runtime Configuration\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64\n",
                    "import builtins\n",
                    "import json\n",
                    "import os\n",
                    "import re\n",
                    "import secrets\n",
                    "import shutil\n",
                    "import subprocess as _sp\n",
                    "import sys\n",
                    "import threading\n",
                    "import time\n",
                    "from pathlib import Path\n",
                    "\n",
                    "\n",
                    "os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'\n",
                    "os.environ['PYTHONPATH'] = '/kaggle/working:/kaggle/working/engine'\n",
                    f"ENGINE_VERSION      = '{engine_version}'\n",
                    f"SIGNAL_TOPIC     = '{signal_topic}'\n",
                    f"CONTROL_TOPIC    = '{signal_topic}-control'\n",
                    f"ENGINE_PORT      = {engine_port}\n",
                    f"LLM_PORT         = {llm_port}\n",
                    f"SD_PORT          = {sd_port}\n",
                    f"DEFAULT_MODEL    = '{default_model}'\n",
                    f"DEFAULT_MODEL_FILE = '{default_model_file}'\n",
                    "# All built-in models for runtime switching (JSON)\n",
                    f"BUILTIN_MODELS = {models_list_raw!r}\n",
                    f"LLM_CONTEXT_LEN  = {context_length}\n",
                    f"LLM_BATCH_SIZE   = {batch_size}\n",
                    f"LLM_FLASH_ATTN   = {flash_attn}\n",
                    f"LLM_MAX_TOKENS   = {max_tokens}\n",
                    f"LLM_TEMP         = {llm_temperature}\n",
                    f"LLM_TOP_P        = {llm_top_p}\n",
                    f"LLM_TOP_K        = {llm_top_k}\n",
                    f"LLM_REPEAT_PENALTY = {llm_repeat_penalty}\n",
                    f"LLM_NGL          = {llm_ngl}\n",
                    f"LLM_ACCELERATOR  = '{engine_accelerator}'\n",
                    f"LLM_TENSOR_SPLIT = '{llm_tensor_split}'\n",
                    f"MODEL_TYPE       = '{model_type}'\n",
                    f"KAGGLE_DATASET   = '{kaggle_dataset}'\n",
                    f"MODEL_SOURCE     = '{model_source}'\n",
                    f"HF_TOKEN         = '{hf_token}'\n",
                    "\n",
                    "SESSION_ID  = secrets.token_hex(4)\n",
                    "BOOT_TIME   = time.time()\n",
                    "\n",
                    "os.environ['SESSION_ID'] = SESSION_ID\n",
                    "os.environ['LLM_SIGNAL_TOPIC'] = SIGNAL_TOPIC\n",
                    "os.environ['LLM_CONTROL_TOPIC'] = CONTROL_TOPIC\n",
                    "os.environ['ENGINE_PORT'] = str(ENGINE_PORT)\n",
                    "os.environ['LLAMA_PORT'] = str(LLM_PORT)\n",
                    "os.environ['SD_PORT'] = str(SD_PORT)\n",
                    "os.environ['ENGINE_VERSION'] = ENGINE_VERSION\n",
                    "os.environ['DEFAULT_MODEL'] = DEFAULT_MODEL\n",
                    "os.environ['DEFAULT_MODEL_FILE'] = DEFAULT_MODEL_FILE\n",
                    "os.environ['LLM_CONTEXT_LEN'] = str(LLM_CONTEXT_LEN)\n",
                    "os.environ['LLM_BATCH_SIZE'] = str(LLM_BATCH_SIZE)\n",
                    "os.environ['LLM_MAX_TOKENS'] = str(LLM_MAX_TOKENS)\n",
                    "os.environ['LLM_NGL'] = str(LLM_NGL)\n",
                    "os.environ['LLM_TENSOR_SPLIT'] = LLM_TENSOR_SPLIT\n",
                    "os.environ['LLM_ACCELERATOR'] = LLM_ACCELERATOR\n",
                    "os.environ['MODEL_TYPE'] = MODEL_TYPE\n",
                    "os.environ['KAGGLE_DATASET'] = KAGGLE_DATASET\n",
                    "os.environ['MODEL_SOURCE'] = MODEL_SOURCE\n",
                    "os.environ['HF_TOKEN'] = HF_TOKEN\n",
                    "\n",
                    "def signal(m):\n",
                    "    print(m, flush=True)\n",
                    "    try:\n",
                    "        _sp.Popen(['curl', '-s', '-d', f'STATUS: [{SESSION_ID}] {m}', f'https://ntfy.sh/{SIGNAL_TOPIC}'], stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "\n",
                    "def broadcast(url):\n",
                    "    try:\n",
                    "        b64 = base64.b64encode(f'WS:{url}'.encode()).decode()\n",
                    "        _sp.Popen(['curl', '-s', '-d', b64, f'https://ntfy.sh/{SIGNAL_TOPIC}'], stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "\n",
                    "os.system('pkill -x cloudflared 2>/dev/null; pkill -x cloudflared-linux-amd64 2>/dev/null; true')\n",
                    "os.system('pkill -x llama-server 2>/dev/null; pkill -x sd-server 2>/dev/null; true')\n",
                    "os.system('mkdir -p logs')\n",
                    "Path('logs/master.log').touch()\n",
                    "sys.dont_write_bytecode = True\n",
                    "signal(f'ACCELERATOR: {LLM_ACCELERATOR} [NGL={LLM_NGL}]')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Stage 1: System Provisioning\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def wait_locks():\n",
                    "    _printed = False\n",
                    "    for _ in range(30):\n",
                    "        if os.system('pgrep -x \"apt|apt-get|dpkg\" >/dev/null') != 0:\n",
                    "            return\n",
                    "        if not _printed:\n",
                    "            print('Waiting for background apt/dpkg locks to release...', flush=True)\n",
                    "            _printed = True\n",
                    "        time.sleep(2)\n",
                    "\n",
                    "def check_kill_signals():\n",
                    "    while True:\n",
                    "        try:\n",
                    "            res = os.popen(f'curl -s \"https://ntfy.sh/{CONTROL_TOPIC}/raw?since=5m\"').read()\n",
                    "            if 'KILL:' in res:\n",
                    "                signal('SHUTDOWN SIGNAL RECEIVED. TERMINATING...')\n",
                    "                os.system('pkill -x cloudflared 2>/dev/null; pkill -x cloudflared-linux-amd64 2>/dev/null; true')\n",
                    "                os.system('pkill -x llama-server 2>/dev/null; true')\n",
                    "                os._exit(0)\n",
                    "        except Exception:\n",
                    "            pass\n",
                    "        time.sleep(10)\n",
                    "\n",
                    "threading.Thread(target=check_kill_signals, daemon=True).start()\n",
                    "\n",
                    "# Route /kaggle/working/models -> /tmp/models (larger disk ~60 GB)\n",
                    "# Handles broken symlinks and regular dirs\n",
                    "if not os.path.islink('/kaggle/working/models') or not os.path.exists('/kaggle/working/models'):\n",
                    "    if os.path.isdir('/kaggle/working/models'):\n",
                    "        shutil.rmtree('/kaggle/working/models', ignore_errors=True)\n",
                    "    elif os.path.lexists('/kaggle/working/models'):\n",
                    "        os.remove('/kaggle/working/models')\n",
                    "    os.makedirs('/tmp/models', exist_ok=True)\n",
                    "    os.symlink('/tmp/models', '/kaggle/working/models')\n",
                    "\n",
                    "# ---- PHASE A: System + tools (IN PARALLEL) ----\n",
                    "if not os.path.exists('/tmp/.endpoint_provisioned'):\n",
                    "    signal('STARTING SYSTEM PROVISIONING...')\n",
                    "    signal('PHASE A: INSTALLING SYSTEM PACKAGES...')\n",
                    "    wait_locks()\n",
                    "    os.system('sed -i \"s|http://archive.ubuntu.com/ubuntu/|http://mirrors.kernel.org/ubuntu/|g;s|http://security.ubuntu.com/ubuntu/|http://mirrors.kernel.org/ubuntu/|g\" /etc/apt/sources.list || true')\n",
                    "\n",
                    "    # Start bg tool downloads WHILE apt installs\n",
                    "    os.system('''(\n",
                    "        [ ! -f /usr/local/bin/cloudflared ] && wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared &\n",
                    "        [ ! -f /usr/local/bin/uv ] && wget -q https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-musl.tar.gz -O /tmp/uv.tar.gz && tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm -rf /tmp/uv.tar.gz &\n",
                    "        wait\n",
                    "    )''')\n",
                    "\n",
                    "    apt_opts = '-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30'\n",
                    "    if _sp.run(f'apt-get update {apt_opts}', shell=True, check=False).returncode != 0:\n",
                    "        signal('APT UPDATE FAILED — continuing anyway')\n",
                    f'    if _sp.run(f"DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --fix-missing {{apt_opts}} {sys_pkgs}", shell=True, check=False).returncode != 0:\n',
                    "        signal('APT INSTALL FAILED — continuing anyway')\n",
                    "\n",
                    "    os.system('touch /tmp/.endpoint_provisioned')\n",
                    "    signal('SYSTEM PROVISIONED')\n",
                    "\n",
                    "# ---- PHASE B1: pip install (foreground, ~15s) ----\n",
                    "signal('PHASE B1: INSTALLING PYTHON DEPS...')\n",
                    f'if _sp.run("/usr/local/bin/uv pip install --system --upgrade --no-cache {py_pkgs}", shell=True, check=False).returncode != 0:\n'
                    f"    signal('PIP INSTALL FAILED — continuing anyway')\n",
                    "\n",
                    "# ---- PHASE B2: model download + llama-server (FOREGROUND) ----\n",
                    "# Priority: 1) Kaggle Dataset (instant mount, zero download)\n",
                    "#           2) HuggingFace download (first boot or fallback)\n",
                    "signal('PHASE B2: MODEL + LLAMA-SERVER...')\n",
                    "model_thread = None\n",
                    "\n",
                    "# Step 1: Check Kaggle Dataset input for pre-uploaded model\n",
                    "# Scan ALL mounted datasets in /kaggle/input/ (not just KAGGLE_DATASET)\n",
                    "kaggle_model_found = False\n",
                    "if os.path.isdir('/kaggle/input'):\n",
                    "    for _ds_dir in os.listdir('/kaggle/input'):\n",
                    "        _ds_path = f'/kaggle/input/{_ds_dir}'\n",
                    "        if os.path.isdir(_ds_path):\n",
                    "            try:\n",
                    "                _gguf_in_ds = [f for f in os.listdir(_ds_path) if f.endswith('.gguf')]\n",
                    "                if _gguf_in_ds:\n",
                    "                    kaggle_model_found = True\n",
                    "                    signal(f'MODEL FOUND in /kaggle/input/{_ds_dir}: {_gguf_in_ds[0]}')\n",
                    "                    break\n",
                    "            except Exception:\n",
                    "                pass\n",
                    "\n",
                    "if not kaggle_model_found and KAGGLE_DATASET:\n",
                    "    pass  # dataset mounts asynchronously — engine retries via _scan_kaggle_input()\n",
                    "if DEFAULT_MODEL and MODEL_SOURCE != 'kaggle' and not kaggle_model_found:\n",
                    "    def _dl_model():\n",
                    "        import os as _os, time as _time\n",
                    "        import requests as _req\n",
                    "        from huggingface_hub import list_repo_files\n",
                    "        print(f'DOWNLOADING MODEL: {DEFAULT_MODEL}')\n",
                    "        signal(f'DOWNLOADING MODEL: {DEFAULT_MODEL}')\n",
                    "        try:\n",
                    "            filename = DEFAULT_MODEL_FILE or ''\n",
                    "            if not filename:\n",
                    "                files = list_repo_files(DEFAULT_MODEL, repo_type='model')\n",
                    "                ggufs = [f for f in files if f.endswith(('.gguf', '.ggml')) and not f.startswith('.')]\n",
                    "                if not ggufs:\n",
                    "                    print(f'MODEL DOWNLOAD FAILED — no GGUF files found in {DEFAULT_MODEL}')\n",
                    "                    signal(f'MODEL DOWNLOAD FAILED — no GGUF files found in {DEFAULT_MODEL}')\n",
                    "                    return\n",
                    "                def _quant_key(n):\n",
                    "                    l = n.lower()\n",
                    "                    if 'q4_k_m' in l or 'q5_k_m' in l: return 0\n",
                    "                    if 'q4' in l or 'q5' in l: return 1\n",
                    "                    if 'q8' in l: return 2\n",
                    "                    if 'q3' in l or 'q2' in l: return 3\n",
                    "                    if 'q6' in l: return 4\n",
                    "                    return 5\n",
                    "                ggufs.sort(key=_quant_key)\n",
                    "                filename = ggufs[0]\n",
                    "                print(f'Auto-discovered: {filename}')\n",
                    "                signal(f'Auto-discovered: {filename}')\n",
                    "            _os.makedirs('/kaggle/working/models', exist_ok=True)\n",
                    "            hf_url = f'https://huggingface.co/{DEFAULT_MODEL}/resolve/main/{filename}'\n",
                    "            head = _req.head(hf_url, allow_redirects=True, timeout=10)\n",
                    "            total_bytes = int(head.headers.get('content-length', 0))\n",
                    "            total_mb = total_bytes / 1024 / 1024\n",
                    "            print(f'Size: {total_mb:.0f} MB')\n",
                    "            signal(f'HF PROGRESS: 0% (0/{total_mb:.0f} MB)')\n",
                    "            local_path = _os.path.join('/kaggle/working/models', filename)\n",
                    "            downloaded = 0\n",
                    "            start_t = _time.time()\n",
                    "            last_print_t = 0\n",
                    "            with _req.get(hf_url, stream=True, timeout=(10, 120)) as r:\n",
                    "                r.raise_for_status()\n",
                    "                with open(local_path + '.part', 'wb') as f:\n",
                    "                    for chunk in r.iter_content(chunk_size=4*1024*1024):\n",
                    "                        if chunk:\n",
                    "                            f.write(chunk)\n",
                    "                            downloaded += len(chunk)\n",
                    "                            now = _time.time()\n",
                    "                            if now - last_print_t >= 1:\n",
                    "                                pct = downloaded * 100 / total_bytes if total_bytes else 0\n",
                    "                                elapsed = now - start_t\n",
                    "                                speed = downloaded / elapsed if elapsed > 0 else 0\n",
                    "                                eta = (total_bytes - downloaded) / speed if speed > 0 else 0\n",
                    "                                line = f'HF PROGRESS: {pct:.0f}% ({downloaded/1024/1024:.0f}/{total_mb:.0f} MB, {speed/1024/1024:.1f} MB/s, ETA {eta:.0f}s)'\n",
                    "                                print(line)\n",
                    "                                signal(line)\n",
                    "                                last_print_t = now\n",
                    "            _os.rename(local_path + '.part', local_path)\n",
                    "            elapsed = _time.time() - start_t\n",
                    "            pct = downloaded * 100 / total_bytes if total_bytes else 100\n",
                    "            line = f'HF PROGRESS: {pct:.0f}% ({downloaded/1024/1024:.0f}/{total_mb:.0f} MB, {downloaded/1024/1024/elapsed:.1f} MB/s, ETA 0s)'\n",
                    "            print(line)\n",
                    "            signal(line)\n",
                    "            print(f'MODEL DOWNLOAD COMPLETED ({total_mb:.0f} MB in {elapsed:.0f}s)')\n",
                    "            signal(f'MODEL DOWNLOAD COMPLETED ({total_mb:.0f} MB in {elapsed:.0f}s)')\n",
                    "        except Exception as e:\n",
                    "            print(f'MODEL DOWNLOAD FAILED: {e}')\n",
                    "            signal(f'MODEL DOWNLOAD FAILED: {e}')\n",
                    "    model_thread = threading.Thread(target=_dl_model, daemon=True)\n",
                    "    model_thread.start()\n",
                    "\n",
                    "# Step 3: Upload downloaded model to Kaggle Dataset (for instant future boots)\n",
                    "if MODEL_SOURCE == 'upload' and not kaggle_model_found:\n",
                    "    def _upload_to_kaggle():\n",
                    "        import json as _json, re as _re, time as _time, os as _os\n",
                    "        if model_thread:\n",
                    "            model_thread.join(timeout=600)\n",
                    "        _time.sleep(2)\n",
                    "        gguf_files = [f for f in _os.listdir('/kaggle/working/models') if f.endswith('.gguf')]\n",
                    "        if not gguf_files:\n",
                    "            print('KAGGLE UPLOAD SKIPPED — no GGUF files')\n",
                    "            return\n",
                    "        file_mb = sum(_os.path.getsize(_os.path.join('/kaggle/working/models', f)) for f in gguf_files) / 1024 / 1024\n",
                    "        _os.environ['_ENDPOINT_UPLOAD_RESULT'] = 'running'\n",
                    "        print(f'KAGGLE UPLOAD — {len(gguf_files)} file(s), {file_mb:.0f} MB')\n",
                    "        try:\n",
                    "            user_result = _sp.run(['kaggle', 'config', 'view'], capture_output=True, text=True, timeout=10)\n",
                    "            username = ''\n",
                    "            for line in user_result.stdout.splitlines():\n",
                    "                if 'username' in line.lower():\n",
                    "                    parts = line.split(':')\n",
                    "                    if len(parts) >= 2:\n",
                    "                        username = parts[-1].strip()\n",
                    "            if not username:\n",
                    "                print('KAGGLE UPLOAD SKIPPED — no username')\n",
                    "                return\n",
                    "            print(f'KAGGLE UPLOAD PREPARING — {username}/{KAGGLE_DATASET}')\n",
                    "            ds_dir = '/tmp/models'  # GGUF files are already here\n",
                    "            meta = {\n",
                    "                'id': f'{username}/{KAGGLE_DATASET}',\n",
                    "                'title': KAGGLE_DATASET,\n",
                    "                'licenses': [{'name': 'Apache 2.0'}],\n",
                    "                'subtitle': 'GGUF model for Endpoint VPS',\n",
                    "                'is_private': False,\n",
                    "            }\n",
                    "            with open(_os.path.join(ds_dir, 'dataset-metadata.json'), 'w') as f:\n",
                    "                _json.dump(meta, f)\n",
                    "            upload_ok = False\n",
                    "            _upload_start_t = _time.time()\n",
                    "            def _run_kaggle(cmd):\n",
                    "                _kp = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True, bufsize=1)\n",
                    "                _last_sig_pct = -1\n",
                    "                for _line in iter(_kp.stdout.readline, ''):\n",
                    "                    _line = _line.strip()\n",
                    "                    if not _line:\n",
                    "                        continue\n",
                    "                    _m = _re.search(r'(\\d+)%', _line)\n",
                    "                    if _m and file_mb:\n",
                    "                        _pct = int(_m.group(1))\n",
                    "                        if _pct >= _last_sig_pct + 1 or _pct == 100:\n",
                    "                            _up_mb = file_mb * _pct / 100\n",
                    "                            _el = _time.time() - _upload_start_t\n",
                    "                            _spd = _up_mb / _el if _el > 1 else 0\n",
                    "                            _eta = (file_mb - _up_mb) / _spd if _spd > 0 else 0\n",
                    "                            _os.environ['_ENDPOINT_UPLOAD_PROGRESS'] = f'KAGGLE UPLOAD PROGRESS: {_pct}% ({_up_mb:.0f}/{file_mb:.0f} MB, {_spd:.1f} MB/s, ETA {_eta:.0f}s)'\n",
                    "                            _last_sig_pct = _pct\n",
                    "                return _kp.wait()\n",
                    "            print('Kaggle: creating dataset...')\n",
                    "            r = _run_kaggle(['kaggle', 'datasets', 'create', '-p', ds_dir, '--dir-mode', 'tar', '--public'])\n",
                    "            if r == 0:\n",
                    "                _vr = None\n",
                    "                for _try in range(10):\n",
                    "                    _time.sleep(3)\n",
                    "                    _vr = _sp.run(['kaggle', 'datasets', 'list', '--mine', '--csv'], capture_output=True, text=True, timeout=15)\n",
                    "                    if KAGGLE_DATASET in _vr.stdout:\n",
                    "                        break\n",
                    "                if KAGGLE_DATASET in _vr.stdout:\n",
                    "                    print(f'KAGGLE UPLOAD SUCCEEDED — {username}/{KAGGLE_DATASET} created')\n",
                    "                    upload_ok = True\n",
                    "                else:\n",
                    "                    print(f'KAGGLE UPLOAD FAILED — dataset not created (slug error?)')\n",
                    "            else:\n",
                    "                print('Kaggle: dataset exists, creating new version...')\n",
                    "                r2 = _run_kaggle(['kaggle', 'datasets', 'version', '-p', ds_dir, '--dir-mode', 'tar', '-m', 'Update'])\n",
                    "                if r2 == 0:\n",
                    "                    _vr = None\n",
                    "                    for _try in range(10):\n",
                    "                        _time.sleep(3)\n",
                    "                        _vr = _sp.run(['kaggle', 'datasets', 'list', '--mine', '--csv'], capture_output=True, text=True, timeout=15)\n",
                    "                        if KAGGLE_DATASET in _vr.stdout:\n",
                    "                            break\n",
                    "                    if KAGGLE_DATASET in _vr.stdout:\n",
                    "                        print(f'KAGGLE UPLOAD SUCCEEDED — {username}/{KAGGLE_DATASET} versioned')\n",
                    "                        upload_ok = True\n",
                    "                    else:\n",
                    "                        print(f'KAGGLE UPLOAD FAILED — dataset not found after version')\n",
                    "                else:\n",
                    "                    err = f'exit code create={r} version={r2}'\n",
                    "                    print(f'KAGGLE UPLOAD FAILED: {err}')\n",
                    "            if upload_ok:\n",
                    "                _os.environ['_ENDPOINT_UPLOAD_RESULT'] = 'ok'\n",
                    "                # Wait for llama-server to load model, then clean up /tmp/models/\n",
                    "                for _ in range(120):\n",
                    "                    _cr = _sp.run(['curl', '-sfo', '/dev/null', '-w', '%{http_code}', f'http://127.0.0.1:{LLM_PORT}/health'], capture_output=True, timeout=5)\n",
                    "                    if _cr.stdout.strip() == '200':\n",
                    "                        break\n",
                    "                    _time.sleep(2)\n",
                    "                for _f in _os.listdir('/tmp/models'):\n",
                    "                    if _f.endswith('.gguf'):\n",
                    "                        try:\n",
                    "                            _os.remove(_os.path.join('/tmp/models', _f))\n",
                    "                            print(f'CLEANED UP /tmp/models/{_f}')\n",
                    "                        except Exception as _e:\n",
                    "                            print(f'CLEANUP FAILED /tmp/models/{_f}: {_e}')\n",
                    "        except Exception as e:\n",
                    "            print(f'KAGGLE UPLOAD FAILED: {e}')\n",
                    "            _os.environ['_ENDPOINT_UPLOAD_RESULT'] = 'fail'\n",
                    "        finally:\n",
                    "            try:\n",
                    "                _os.remove(_os.path.join(ds_dir, 'dataset-metadata.json'))\n",
                    "            except Exception:\n",
                    "                pass\n",
                    "    threading.Thread(target=_upload_to_kaggle, daemon=True).start()\n",
                    "\n",
                    "# Llama-server download/build (shell, overlaps with model download)\n",
                    "os.system('''(\n",
                    "    set +e\n",
                    "\n",
                    "    # ---- Pre-built Kaggle Dataset (fast path, ~0s) ----\n",
                    "    # Kaggle mounts datasets at different paths depending on how they were added:\n",
                    "    #   - UI/legacy:  /kaggle/input/<slug>\n",
                    "    #   - API-pushed: /kaggle/input/datasets/<owner>/<slug>\n",
                    "    # Probe both so either method works.\n",
                    f'    _ENGINE_REF="{engine_dataset_ref}"\n',
                    '    _ENGINE_SLUG=$(echo "$_ENGINE_REF" | cut -d/ -f2)\n',
                    '    _ENGINE_OWNER=$(echo "$_ENGINE_REF" | cut -d/ -f1)\n',
                    '    ENGINE_DS_DIR=""\n',
                    "    _locate_engine_ds() {\n",
                    '        if [ -d "/kaggle/input/$_ENGINE_SLUG" ]; then\n',
                    '            ENGINE_DS_DIR="/kaggle/input/$_ENGINE_SLUG"\n',
                    '        elif [ -d "/kaggle/input/datasets/$_ENGINE_OWNER/$_ENGINE_SLUG" ]; then\n',
                    '            ENGINE_DS_DIR="/kaggle/input/datasets/$_ENGINE_OWNER/$_ENGINE_SLUG"\n',
                    "        fi\n",
                    "    }\n",
                    "    _locate_engine_ds\n",
                    "    _ENGINE_WAIT=0\n",
                    '    while [ -z "$ENGINE_DS_DIR" ] && [ "$_ENGINE_WAIT" -lt 120 ]; do\n',
                    "        sleep 5\n",
                    "        _ENGINE_WAIT=$((_ENGINE_WAIT + 5))\n",
                    '        echo "WAITING FOR ENGINE DATASET (${_ENGINE_WAIT}s)..."\n',
                    "        _locate_engine_ds\n",
                    "    done\n",
                    '    if [ -n "$ENGINE_DS_DIR" ]; then\n',
                    '        echo "FOUND PRE-BUILT ENGINE DATASET AT $ENGINE_DS_DIR"\n',
                    '        case "$LLM_ACCELERATOR" in\n',
                    "            cpu)\n",
                    '                if [ -f "$ENGINE_DS_DIR/llama-server-cpu" ]; then\n',
                    '                    cp "$ENGINE_DS_DIR/llama-server-cpu" /kaggle/working/llama-server\n',
                    "                    chmod +x /kaggle/working/llama-server\n",
                    '                    echo "PRE-BUILT llama-server-cpu COPIED FROM KAGGLE DATASET"\n',
                    "                fi\n",
                    "                ;; \n",
                    "            gpu_t4|gpu_p100)\n",
                    '                if [ -f "$ENGINE_DS_DIR/llama-server-cuda" ]; then\n',
                    '                    cp "$ENGINE_DS_DIR/llama-server-cuda" /kaggle/working/llama-server\n',
                    "                    chmod +x /kaggle/working/llama-server\n",
                    '                    echo "PRE-BUILT llama-server-cuda COPIED FROM KAGGLE DATASET"\n',
                    "                fi\n",
                    '                if [ -f "$ENGINE_DS_DIR/sd-server-cuda" ]; then\n',
                    '                    cp "$ENGINE_DS_DIR/sd-server-cuda" /kaggle/working/sd-server\n',
                    "                    chmod +x /kaggle/working/sd-server\n",
                    '                    echo "PRE-BUILT sd-server-cuda COPIED FROM KAGGLE DATASET"\n',
                    "                fi\n",
                    "                ;;\n",
                    "            tpu)\n",
                    '                echo "TPU environment selected — using Python backends (SGLang/Diffusers)"\n',
                    "                ;;\n",
                    "        esac\n",
                    "    fi\n",
                    "\n",
                    "    # Final check — no source build fallback\n",
                    '    if [ "$LLM_ACCELERATOR" != "tpu" ]; then\n',
                    "        if [ ! -x /kaggle/working/llama-server ]; then\n",
                    '            echo "FATAL: LLAMA-SERVER BUILD FAILED"\n',
                    "            exit 1\n",
                    "        fi\n",
                    "    fi\n",
                    "    # sd-server is optional — only warn if missing when model type needs it\n",
                    '    if [ "$MODEL_TYPE" = "image" ] || [ "$MODEL_TYPE" = "video" ]; then\n',
                    "        if [ ! -x /kaggle/working/sd-server ]; then\n",
                    '            echo "WARNING: sd-server not found — image/video generation will be disabled"\n',
                    "        fi\n",
                    "    fi\n",
                    "\n",
                    ")''')\n",
                    "if model_thread:\n",
                    "    model_thread.join(timeout=1800)\n",  # 30 min safety cap
                    "    if model_thread.is_alive():\n",
                    "        print('WARNING: model download timed out — engine will start without model')\n",
                    "\n",
                    "if os.path.exists('/kaggle/working/llama-server') or LLM_ACCELERATOR == 'tpu':\n",
                    "    signal('LLAMA-SERVER READY' if LLM_ACCELERATOR != 'tpu' else 'SGLANG BACKEND READY')\n",
                    "else:\n",
                    "    signal('FATAL: LLAMA-SERVER BUILD FAILED')\n",
                    "    raise RuntimeError('LLAMA-SERVER BUILD FAILED')\n",
                    "if os.path.exists('/kaggle/working/sd-server'):\n",
                    "    signal('SD-SERVER READY')\n",
                    "else:\n",
                    "    signal('SD-SERVER NOT AVAILABLE')\n",
                    "\n",
                    "models_after = [f for f in os.listdir('/kaggle/working/models') if f.endswith('.gguf')] if os.path.exists('/kaggle/working/models') else []\n",
                    "if models_after:\n",
                    "    signal(f'MODEL DOWNLOADED: {models_after[0]}')\n",
                    "elif model_thread is not None:\n",
                    "    signal('MODEL DOWNLOAD FAILED')\n",
                    "\n",
                    "signal('PROVISIONING COMPLETE')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Stage 2: Materialize Engine\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# ---- MATERIALIZE ENGINE + START IMMEDIATELY ----\n",
                    "os.makedirs('/kaggle/working/engine', exist_ok=True)\n",
                    "\n",
                    f"OS_ENGINE_B64 = '{os_engine_b64}'\n",
                    "with open('/kaggle/working/engine/engine.py', 'wb') as f:\n",
                    "    f.write(base64.b64decode(OS_ENGINE_B64))\n",
                    "\n",
                    f"MODELS_CONFIG_B64 = '{models_config_b64}'\n",
                    "with open('/kaggle/working/engine/models_config.py', 'wb') as f:\n",
                    "    f.write(base64.b64decode(MODELS_CONFIG_B64))\n",
                    "\n",
                    "with open('/kaggle/working/engine/__init__.py', 'w', encoding='utf-8') as f:\n",
                    "    f.write('')\n",
                    "\n",
                    "# Inject initial settings\n",
                    "initial_settings = {\n",
                    "    'context_length': LLM_CONTEXT_LEN,\n",
                    "    'batch_size': LLM_BATCH_SIZE,\n",
                    "    'flash_attn': LLM_FLASH_ATTN,\n",
                    "    'max_tokens': LLM_MAX_TOKENS,\n",
                    "    'temperature': LLM_TEMP,\n",
                    "    'top_p': LLM_TOP_P,\n",
                    "    'top_k': LLM_TOP_K,\n",
                    "    'repeat_penalty': LLM_REPEAT_PENALTY,\n",
                    "    'ngl': LLM_NGL,\n",
                    "    'accelerator': LLM_ACCELERATOR,\n",
                    "    'model_type': '" + model_type + "',\n",
                    "    'default_model': DEFAULT_MODEL_FILE or None,\n",
                    f"    'api_key': '{api_key}',\n",
                    "}\n",
                    "if LLM_TENSOR_SPLIT:\n",
                    "    initial_settings['tensor_split'] = LLM_TENSOR_SPLIT\n",
                    f"if '{image_steps}':\n",
                    "    initial_settings['steps'] = "
                    + (str(image_steps) if image_steps else "None")
                    + "\n",
                    f"if '{image_cfg_scale}':\n",
                    "    initial_settings['cfg_scale'] = "
                    + (str(image_cfg_scale) if image_cfg_scale else "None")
                    + "\n",
                    f"if '{image_width}':\n",
                    "    initial_settings['width'] = "
                    + (str(image_width) if image_width else "None")
                    + "\n",
                    f"if '{image_height}':\n",
                    "    initial_settings['height'] = "
                    + (str(image_height) if image_height else "None")
                    + "\n",
                    "initial_settings['sampler'] = '"
                    + (image_sampler or "euler")
                    + "'\n",
                    "\n",
                    "# Video-only settings (applied at runtime when model_type is 'video')\n",
                    "if initial_settings.get('model_type') == 'video':\n",
                    f"    initial_settings['fps'] = {video_fps}\n",
                    f"    initial_settings['frames'] = {video_frames}\n",
                    f"    initial_settings['cfg_scale'] = {video_cfg_scale or '5.0'}\n",
                    f"    initial_settings['steps'] = {video_steps or '20'}\n",
                    f"    initial_settings['sampler'] = '{video_sampler}'\n",
                    "\n",
                    "with open('/kaggle/working/engine_settings.json.tmp', 'w', encoding='utf-8') as f:\n",
                    "    json.dump(initial_settings, f)\n",
                    "os.replace('/kaggle/working/engine_settings.json.tmp', '/kaggle/working/engine_settings.json')\n",
                    "\n",
                    "signal('ENGINE MATERIALIZED')\n",
                    "\n",
                    "# START ENGINE NOW (overlaps with model download)\n",
                    "signal('LAUNCHING ENDPOINT ENGINE...')\n",
                    "os.system('pkill -x uvicorn 2>/dev/null; true')\n",
                    "engine_cmd = (\n",
                    "    f'ENGINE_PORT={ENGINE_PORT} '\n",
                    "    f'LLAMA_PORT={LLM_PORT} '\n",
                    "    f'SD_PORT={SD_PORT} '\n",
                    "    f'ENGINE_VERSION={ENGINE_VERSION} '\n",
                    "    f'SESSION_ID={SESSION_ID} '\n",
                    "    f'LLM_SIGNAL_TOPIC={SIGNAL_TOPIC} '\n",
                    "    f'LLM_CONTROL_TOPIC={CONTROL_TOPIC} '\n",
                    "    f'LLM_ACCELERATOR={LLM_ACCELERATOR} '\n",
                    "    'python3 -Xfrozen_modules=off -u engine/engine.py'\n",
                    ")\n",
                    "threading.Thread(target=lambda: os.system(engine_cmd), daemon=True).start()\n",
                    "signal('ENGINE LAUNCHED')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Stage 3: Model Check + Wait for Engine\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import struct\n",
                    "import urllib.request\n",
                    "\n",
                    "# Scan ALL mounted datasets in /kaggle/input/ for GGUF files\n",
                    "# (dataset may mount asynchronously — engine's _scan_kaggle_input will\n",
                    "#  also find it, but we set default_model here for early availability)\n",
                    "models_list = []\n",
                    "model_file_map = {}  # filename -> full path\n",
                    "if os.path.isdir('/kaggle/input'):\n",
                    "    for _ds_dir in os.listdir('/kaggle/input'):\n",
                    "        _ds_path = f'/kaggle/input/{_ds_dir}'\n",
                    "        if os.path.isdir(_ds_path):\n",
                    "            for _f in os.listdir(_ds_path):\n",
                    "                if _f.endswith('.gguf'):\n",
                    "                    models_list.append(_f)\n",
                    "                    model_file_map[_f] = os.path.join(_ds_path, _f)\n",
                    "if not models_list:\n",
                    "    model_dir = '/kaggle/working/models'\n",
                    "    if os.path.exists(model_dir):\n",
                    "        for _f in os.listdir(model_dir):\n",
                    "            if _f.endswith('.gguf'):\n",
                    "                models_list.append(_f)\n",
                    "                model_file_map[_f] = os.path.join(model_dir, _f)\n",
                    "signal(f'AVAILABLE MODELS: {models_list}')\n",
                    "\n",
                    "# GGUF arch-to-type map (mirrors _GGUF_ARCH_TYPE_MAP in models_config.py)\n",
                    "_ARCH_TYPE_MAP = {\n",
                    "    'qwen2': 'text', 'llama': 'text', 'mistral': 'text', 'phi3': 'text',\n",
                    "    'gemma2': 'text', 'starcoder2': 'text', 'deepseek2': 'text',\n",
                    "    'command-r': 'text', 'olmo': 'text', 'stablelm': 'text',\n",
                    "    'z-image': 'image', 'lumina2': 'image', 'flux': 'image', 'sd3': 'image', 'sd3.5': 'image',\n",
                    "    'stable-diffusion': 'image', 'sdxl': 'image',\n",
                    "    'ltx-video': 'video', 'wan2.1': 'video', 'wan2.2': 'video',\n",
                    "}\n",
                    "\n",
                    "_FIXED_SIZES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}\n",
                    "def _skip_array(f, elem_type, count):\n",
                    "    esize = _FIXED_SIZES.get(elem_type)\n",
                    "    if esize is not None:\n",
                    "        f.read(count * esize)\n",
                    "    elif elem_type == 8:\n",
                    "        for _ in range(count):\n",
                    "            sl = struct.unpack('<Q', f.read(8))[0]\n",
                    "            f.read(sl)\n",
                    "    elif elem_type == 9:\n",
                    "        for _ in range(count):\n",
                    "            et = struct.unpack('<I', f.read(4))[0]\n",
                    "            al = struct.unpack('<Q', f.read(8))[0]\n",
                    "            _skip_array(f, et, al)\n",
                    "    else:\n",
                    "        f.read(count)\n",
                    "\n",
                    "def _read_gguf_architecture(path):\n",
                    "    try:\n",
                    "        with open(path, 'rb') as f:\n",
                    "            magic = struct.unpack('<I', f.read(4))[0]\n",
                    "            if magic != 0x46554747:\n",
                    "                return None\n",
                    "            f.read(4)  # version\n",
                    "            f.read(8)  # tensor_count\n",
                    "            metadata_count = struct.unpack('<Q', f.read(8))[0]\n",
                    "            for _ in range(metadata_count):\n",
                    "                key_len = struct.unpack('<Q', f.read(8))[0]\n",
                    "                key = f.read(key_len).decode('utf-8', errors='replace')\n",
                    "                value_type = struct.unpack('<I', f.read(4))[0]\n",
                    "                if value_type == 8:  # t_str\n",
                    "                    str_len = struct.unpack('<Q', f.read(8))[0]\n",
                    "                    val = f.read(str_len).decode('utf-8', errors='replace')\n",
                    "                    if key == 'general.architecture':\n",
                    "                        return val.lower()\n",
                    "                elif value_type == 9:  # t_arr — skip and continue\n",
                    "                    elem_type = struct.unpack('<I', f.read(4))[0]\n",
                    "                    arr_len = struct.unpack('<Q', f.read(8))[0]\n",
                    "                    _skip_array(f, elem_type, arr_len)\n",
                    "                else:\n",
                    "                    size = _FIXED_SIZES.get(value_type)\n",
                    "                    if size is not None:\n",
                    "                        f.read(size)\n",
                    "                    else:\n",
                    "                        f.read(1)\n",
                    "        return None\n",
                    "    except Exception:\n",
                    "        return None\n",
                    "\n",
                    "if models_list:\n",
                    "    first_model = models_list[0]\n",
                    "    first_model_path = model_file_map.get(first_model)\n",
                    "    with open('/kaggle/working/engine_settings.json', encoding='utf-8') as f:\n",
                    "        s = json.load(f)\n",
                    "    s['default_model'] = first_model.replace('.gguf', '')\n",
                    "    # Read GGUF header to set correct model_type and gguf_arch\n",
                    "    if first_model_path:\n",
                    "        _arch = _read_gguf_architecture(first_model_path)\n",
                    "        if _arch:\n",
                    "            s['gguf_arch'] = _arch\n",
                    "            _inferred_type = _ARCH_TYPE_MAP.get(_arch, 'text')\n",
                    "        else:\n",
                    "            # GGUF header unreadable — fall back to filename heuristics\n",
                    "            _name_lower = first_model.lower()\n",
                    "            if any(kw in _name_lower for kw in ('z-image', 'flux', 'sd3', 'sdxl', 'stable-diffusion')):\n",
                    "                _inferred_type = 'image'\n",
                    "            elif any(kw in _name_lower for kw in ('ltx-video', 'wan2')):\n",
                    "                _inferred_type = 'video'\n",
                    "            else:\n",
                    "                _inferred_type = None\n",
                    "        if _inferred_type:\n",
                    "            s['model_type'] = _inferred_type\n",
                    "    with open('/kaggle/working/engine_settings.json.tmp', 'w', encoding='utf-8') as f:\n",
                    "        json.dump(s, f)\n",
                    "    os.replace('/kaggle/working/engine_settings.json.tmp', '/kaggle/working/engine_settings.json')\n",
                    "    signal(f'DEFAULT MODEL SET: {models_list[0]}')\n",
                    "\n",
                    "engine_online = False\n",
                    "for _ in range(40):\n",
                    "    try:\n",
                    "        with urllib.request.urlopen(f'http://127.0.0.1:{ENGINE_PORT}/health', timeout=2) as resp:\n",
                    "            if resp.status == 200:\n",
                    "                signal('ENGINE HEALTHY')\n",
                    "                engine_online = True\n",
                    "                break\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "    time.sleep(3)\n",
                    "\n",
                    "if engine_online:\n",
                    "    signal('Endpoint IS ONLINE')\n",
                    "    # Tunnel URL discovery: notebook is SOLE manager of cloudflared.\n",
                    "    # The engine's start_tunnel() is disabled at lifespan (see engine.py).\n",
                    "    # Kill any leftover cloudflared (e.g. from a previous boot or watchdog restart).\n",
                    "    os.system('pkill -x cloudflared 2>/dev/null; sleep 2; pkill -9 cloudflared 2>/dev/null; true')\n",
                    "    _cf_bin = None\n",
                    "    for _c in ['/usr/local/bin/cloudflared', '/usr/bin/cloudflared', '/tmp/cloudflared']:\n",
                    "        if os.path.exists(_c):\n",
                    "            _cf_bin = _c\n",
                    "            break\n",
                    "    if not _cf_bin:\n",
                    "        try:\n",
                    "            import socket\n",
                    "            socket.setdefaulttimeout(60)\n",
                    "            import urllib.request as _ur\n",
                    "            _cf_bin = '/tmp/cloudflared'\n",
                    "            _ur.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', _cf_bin)\n",
                    "            os.chmod(_cf_bin, 0o755)\n",
                    "        except Exception as _e:\n",
                    "            signal(f'WARNING: CLOUDFLARED DOWNLOAD FAILED ({_e})')\n",
                    "            _cf_bin = None\n",
                    "    if _cf_bin:\n",
                    "        os.makedirs('logs', exist_ok=True)\n",
                    "        _cf_log = 'logs/cf_engine.log'\n",
                    "        with open(_cf_log, 'w', encoding='utf-8') as _f:\n",
                    "            _f.write('')  # truncate\n",
                    "        # Launch cloudflared — redirect BOTH stdout and stderr\n",
                    "        os.system(f'{_cf_bin} tunnel --no-autoupdate --url http://127.0.0.1:{ENGINE_PORT} >> {_cf_log} 2>&1 &')\n",
                    "        tunnel_url = None\n",
                    "        # Poll log for URL — exponential backoff: 1s, 2s, 4s... up to ~8s max\n",
                    "        _CF_URL_RE = re.compile(r'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com')\n",
                    "        _cf_pos = 0\n",
                    "        for _iter in range(60):\n",
                    "            _delay = min(1 << (_iter // 5), 8)  # 1s→2s→4s→8s cap\n",
                    "            time.sleep(_delay)\n",
                    "            try:\n",
                    "                with open(_cf_log, 'rb') as _f:\n",
                    "                    _f.seek(_cf_pos)\n",
                    "                    _chunk = _f.read(65536)\n",
                    "                    _cf_pos = _f.tell()\n",
                    "                _urls = _CF_URL_RE.findall(_chunk.decode(errors='replace'))\n",
                    "                if _urls:\n",
                    "                    tunnel_url = _urls[-1]\n",
                    "                    broadcast(tunnel_url)\n",
                    "                    break\n",
                    "            except Exception:\n",
                    "                pass\n",
                    "            if _iter > 0 and _iter % 10 == 0:\n",
                    "                signal(f'TUNNEL ESTABLISHMENT PROGRESS: {_iter}/60 ({int(_iter*100/60)}%)...')\n",
                    "        if tunnel_url:\n",
                    "            signal(f'TUNNEL ACQUIRED: {tunnel_url}')\n",
                    "        else:\n",
                    "            # Diagnostic: dump the last 30 lines of the cloudflared log\n",
                    "            try:\n",
                    "                with open(_cf_log, encoding='utf-8') as _f:\n",
                    "                    _tail = '\\n'.join(_f.read().splitlines()[-30:])\n",
                    "                signal(f'TUNNEL FAILED. CF LOG TAIL: {_tail[:400]}')\n",
                    "            except Exception:\n",
                    "                pass\n",
                    "            signal('TUNNEL NOT YET AVAILABLE')\n",
                    "    else:\n",
                    "        signal('TUNNEL FAILED: cloudflared binary missing')\n",
                    "    # Monitor background upload and relay progress now that boot is complete\n",
                    "    def _monitor_upload():\n",
                    "        _last_progress = ''\n",
                    "        while True:\n",
                    "            _progress = os.environ.get('_ENDPOINT_UPLOAD_PROGRESS', '')\n",
                    "            _result = os.environ.get('_ENDPOINT_UPLOAD_RESULT', '')\n",
                    "            if _progress and _progress != _last_progress:\n",
                    "                signal(_progress)\n",
                    "                _last_progress = _progress\n",
                    "            if _result == 'ok':\n",
                    "                signal('KAGGLE UPLOAD SUCCEEDED — model saved for future boots')\n",
                    "                break\n",
                    "            elif _result == 'fail':\n",
                    "                signal('KAGGLE UPLOAD FAILED')\n",
                    "                break\n",
                    "            time.sleep(2)\n",
                    "    threading.Thread(target=_monitor_upload, daemon=True).start()\n",
                    "else:\n",
                    "    signal('WARNING: ENGINE HEALTH CHECK FAILED')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Keep Alive\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "while True:\n",
                    "    time.sleep(60)\n",
                ],
            },
        ],
        "metadata": {
            "kaggle": {
                "accelerator": _KAGGLE_LABEL_MAP.get(engine_accelerator, "CPU"),
                "kernel_type": "notebook",
                "language": "python",
                "dataset_sources": (
                    [kaggle_dataset_ref]
                    if kaggle_dataset_ref
                    else (
                        [f"{username}/{kaggle_dataset}"]
                        if username and kaggle_dataset
                        else []
                    )
                )
                + ([engine_dataset_ref] if engine_dataset_ref else []),
                "env_variables": [],
                "enable_gpu": engine_accelerator in _KAGGLE_ENABLE_GPU,
                "enable_tpu": engine_accelerator in _KAGGLE_ENABLE_TPU,
                "enable_internet": True,
                "model_sources": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    return nb


def build_upload_notebook(
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build a minimal CPU-only notebook that downloads a GGUF from HF
    and uploads it to a Kaggle Dataset, then exits.

    Uses multiple download strategies (aria2c → hf_hub → requests) for
    maximum speed, with resume support and parallel upload monitoring.
    """
    username = _detect_kaggle_username(cfg)
    kaggle_dataset = get(cfg, "kaggle_dataset", default="") or ""
    topic_prefix = get(cfg, "signal", "topic_prefix", default="")
    hf_token = get(cfg, "huggingface", "token", default="") or ""

    if not topic_prefix:
        raise ValueError("Missing signal.topic_prefix in config.")
    if not kaggle_dataset:
        raise ValueError("Missing kaggle_dataset in config.")

    signal_topic = compute_signal_topic(username, topic_prefix)

    default_model = get(cfg, "default_model", default="") or ""
    default_model_file = get(cfg, "default_model_file", default="") or ""

    if not default_model:
        raise ValueError("Missing default_model in config.")

    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, secrets, shutil, subprocess, threading, time, sys\n",
                    "from pathlib import Path\n",
                    "\n",
                    f"SIGNAL_TOPIC       = '{signal_topic}'\n",
                    f"DEFAULT_MODEL      = '{default_model}'\n",
                    f"DEFAULT_MODEL_FILE = '{default_model_file}'\n",
                    f"KAGGLE_DATASET     = '{kaggle_dataset}'\n",
                    f"HF_TOKEN           = '{hf_token}'\n",
                    "\n",
                    "SESSION_ID = secrets.token_hex(4)\n",
                    "\n",
                    "# ── Install uv (if missing) ──\n",
                    "subprocess.run(['bash', '-c',\n",
                    "    '[ -f /usr/local/bin/uv ] || '\n",
                    "    'wget -q https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-musl.tar.gz -O /tmp/uv.tar.gz && '\n",
                    "    'tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && '\n",
                    "    'rm -f /tmp/uv.tar.gz'],\n",
                    "    check=False)\n",
                    "\n",
                    "# ── Upgrade kaggle CLI via uv ──\n",
                    "subprocess.run(['/usr/local/bin/uv', 'pip', 'install', '--system', '--no-cache', '-q', '-U', 'kaggle'],\n",
                    "               capture_output=True, timeout=60)\n",
                    "\n",
                    "os.makedirs('/tmp/models', exist_ok=True)\n",
                    "os.makedirs('/tmp/downloads', exist_ok=True)\n",
                    "\n",
                    "import requests as _req\n",
                    "\n",
                    "def signal(m):\n",
                    "    try:\n",
                    "        subprocess.Popen(['curl', '-s', '-d', f'STATUS: [{SESSION_ID}] {m}', f'https://ntfy.sh/{SIGNAL_TOPIC}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "\n",
                    "def _log(msg):\n",
                    "    print(msg, flush=True)\n",
                    "    signal(msg)\n",
                    "\n",
                    "# ── Step 1: Resolve filename ──\n",
                    "filename = DEFAULT_MODEL_FILE or ''\n",
                    "if not filename:\n",
                    "    from huggingface_hub import list_repo_files\n",
                    "    files = list_repo_files(DEFAULT_MODEL, repo_type='model')\n",
                    "    ggufs = [f for f in files if f.endswith(('.gguf', '.ggml')) and not f.startswith('.')]\n",
                    "    if not ggufs:\n",
                    "        _log('HF DOWNLOAD FAILED: no GGUF files found in repo')\n",
                    "        sys.exit(1)\n",
                    "    def _quant_key(n):\n",
                    "        l = n.lower()\n",
                    "        if 'q4_k_m' in l or 'q5_k_m' in l: return 0\n",
                    "        if 'q4' in l or 'q5' in l: return 1\n",
                    "        if 'q8' in l: return 2\n",
                    "        if 'q3' in l or 'q2' in l: return 3\n",
                    "        if 'q6' in l: return 4\n",
                    "        return 5\n",
                    "    ggufs.sort(key=_quant_key)\n",
                    "    filename = ggufs[0]\n",
                    "    _log(f'Discovered: {filename}')\n",
                    "\n",
                    "local_path = os.path.join('/tmp/models', os.path.basename(filename))\n",
                    "\n",
                    "# ── Step 2: Download GGUF (fastest available method) ──\n",
                    "_log('HF DOWNLOAD STARTED')\n",
                    "_log(f'Target: {DEFAULT_MODEL}/{filename}')\n",
                    "hf_url = f'https://huggingface.co/{DEFAULT_MODEL}/resolve/main/{filename}'\n",
                    "head = _req.head(hf_url, allow_redirects=True, timeout=10)\n",
                    "total_bytes = int(head.headers.get('content-length', 0))\n",
                    "total_mb = total_bytes / 1024 / 1024\n",
                    "_log(f'Size: {total_mb:.0f} MB')\n",
                    "\n",
                    "_download_start = time.time()\n",
                    "\n",
                    "download_ok = False\n",
                    "\n",
                    "# ── Download: huggingface_hub with hf_transfer ──\n",
                    "_log('Download strategy: huggingface_hub (hf_transfer)')\n",
                    "try:\n",
                    "    subprocess.run(['/usr/local/bin/uv', 'pip', 'install', '--system', '--no-cache', '-q', 'hf_transfer'], capture_output=True, timeout=30)\n",
                    "    os.environ.pop('HF_HUB_ENABLE_HF_TRANSFER', None)\n",
                    "    try:\n",
                    "        import hf_transfer  # noqa: F401\n",
                    "        os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n",
                    "    except ImportError:\n",
                    "        pass\n",
                    "    import logging\n",
                    "    logging.getLogger('huggingface_hub').setLevel(logging.INFO)\n",
                    "    from huggingface_hub import hf_hub_download\n",
                    "    hf_hub_download(\n",
                    "        DEFAULT_MODEL, filename,\n",
                    "        local_dir='/tmp/models',\n",
                    "        token=HF_TOKEN or None,\n",
                    "    )\n",
                    "    if os.path.exists(local_path):\n",
                    "        elapsed = time.time() - _download_start\n",
                    "        mb = os.path.getsize(local_path) / 1024 / 1024\n",
                    "        _log(f'HF PROGRESS: 100% ({mb:.0f}/{total_mb:.0f} MB, {mb/elapsed:.1f} MB/s)')\n",
                    "        _log('HF DOWNLOADED')\n",
                    "        download_ok = True\n",
                    "except Exception as e:\n",
                    "    _log(f'HF DOWNLOAD FAILED: {e}')\n",
                    "    sys.exit(1)\n",
                    "\n",
                    "if not download_ok:\n",
                    "    _log('HF DOWNLOAD FAILED: all strategies exhausted')\n",
                    "    sys.exit(1)\n",
                    "\n",
                    "# ── Step 3: Upload to Kaggle Dataset ──\n",
                    "_log('KAGGLE UPLOAD STARTED')\n",
                    "gguf_files = [f for f in os.listdir('/tmp/models') if f.endswith('.gguf')]\n",
                    "if not gguf_files:\n",
                    "    _log('KAGGLE UPLOAD FAILED: no GGUF files found')\n",
                    "    sys.exit(1)\n",
                    "file_mb = sum(os.path.getsize(os.path.join('/tmp/models', f)) for f in gguf_files) / 1024 / 1024\n",
                    "_log(f'Uploading {len(gguf_files)} file(s), {file_mb:.0f} MB')\n",
                    "\n",
                    "try:\n",
                    "    user_result = subprocess.run(['kaggle', 'config', 'view'], capture_output=True, text=True, timeout=10)\n",
                    "    kaggle_user = ''\n",
                    "    for line in user_result.stdout.splitlines():\n",
                    "        if 'username' in line.lower():\n",
                    "            parts = line.split(':')\n",
                    "            if len(parts) >= 2:\n",
                    "                kaggle_user = parts[-1].strip()\n",
                    "    if not kaggle_user:\n",
                    "        _log('KAGGLE UPLOAD FAILED: cannot detect Kaggle username')\n",
                    "        sys.exit(1)\n",
                    "\n",
                    "    ds_dir = '/tmp/models'\n",
                    "    meta = {\n",
                    "        'id': f'{kaggle_user}/{KAGGLE_DATASET}',\n",
                    "        'title': KAGGLE_DATASET,\n",
                    "        'licenses': [{'name': 'Apache 2.0'}],\n",
                    "        'subtitle': 'GGUF model for Endpoint VPS',\n",
                    "        'is_private': False,\n",
                    "    }\n",
                    "    with open(os.path.join(ds_dir, 'dataset-metadata.json'), 'w') as f:\n",
                    "        json.dump(meta, f)\n",
                    "\n",
                    "    upload_ok = False\n",
                    "    upload_start_t = time.time()\n",
                    "\n",
                    "    def _run_kaggle(cmd, timeout=1800):\n",
                    "        _kp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "        _last_sig_pct = -1\n",
                    "        for _line in iter(_kp.stdout.readline, ''):\n",
                    "            _line = _line.strip()\n",
                    "            if not _line:\n",
                    "                continue\n",
                    "            import re as _re\n",
                    "            _m = _re.search(r'(\\d+)%', _line)\n",
                    "            if _m and file_mb:\n",
                    "                _pct = int(_m.group(1))\n",
                    "                if _pct >= _last_sig_pct + 1 or _pct == 100:\n",
                    "                    _up_mb = file_mb * _pct / 100\n",
                    "                    _el = time.time() - upload_start_t\n",
                    "                    _spd = _up_mb / _el if _el > 1 else 0\n",
                    "                    _eta = (file_mb - _up_mb) / _spd if _spd > 0 else 0\n",
                    "                    signal(f'KAGGLE UPLOAD PROGRESS: {_pct}% ({_up_mb:.0f}/{file_mb:.0f} MB, {_spd:.1f} MB/s, ETA {_eta:.0f}s)')\n",
                    "                    _last_sig_pct = _pct\n",
                    "        rc = _kp.wait()\n",
                    "        time.sleep(2)\n",
                    "        return rc\n",
                    "\n",
                    "    def _wait_dataset_ready(max_retries=25):\n",
                    "        ds_ref = f'{kaggle_user}/{KAGGLE_DATASET}'\n",
                    "        for attempt in range(max_retries):\n",
                    "            time.sleep(15)\n",
                    "            r = subprocess.run(['kaggle', 'datasets', 'status', ds_ref], capture_output=True, text=True, timeout=15)\n",
                    "            if r.returncode == 0:\n",
                    "                # The kaggle CLI may print a deprecation warning on stdout\n",
                    "                # before the status token. Take the last whitespace-separated\n",
                    "                # word to recover the real value.\n",
                    "                tokens = r.stdout.strip().lower().split()\n",
                    "                status = tokens[-1] if tokens else ''\n",
                    "                if status == 'ready':\n",
                    "                    return True\n",
                    "                if status in ('failed', 'deleted'):\n",
                    "                    print(f'Verifying dataset (attempt {attempt+1}/{max_retries}) — status: {status}', flush=True)\n",
                    "                    return False\n",
                    "                print(f'Verifying dataset (attempt {attempt+1}/{max_retries}) — status: {status or \"not ready\"}', flush=True)\n",
                    "            else:\n",
                    "                err = (r.stderr or r.stdout).strip().lower()\n",
                    "                status = 'not found' if 'not found' in err else f'error (rc={r.returncode})'\n",
                    "                print(f'Verifying dataset (attempt {attempt+1}/{max_retries}) — status: {status}', flush=True)\n",
                    "        return False\n",
                    "\n",
                    "    # Try create first, then version\n",
                    "    _log('Kaggle: attempting dataset create...')\n",
                    "    r = _run_kaggle(['kaggle', 'datasets', 'create', '-p', ds_dir, '--dir-mode', 'tar', '--public'])\n",
                    "    if r == 0:\n",
                    "        if _wait_dataset_ready():\n",
                    "            _log(f'KAGGLE UPLOAD SUCCEEDED: {kaggle_user}/{KAGGLE_DATASET} created')\n",
                    "            upload_ok = True\n",
                    "        else:\n",
                    "            _log('KAGGLE UPLOAD FAILED: dataset not found after create')\n",
                    "    else:\n",
                    "        _log('Kaggle: dataset exists, creating new version...')\n",
                    "        r2 = _run_kaggle(['kaggle', 'datasets', 'version', '-p', ds_dir, '--dir-mode', 'tar', '-m', 'Update'])\n",
                    "        if r2 == 0:\n",
                    "            if _wait_dataset_ready():\n",
                    "                _log(f'KAGGLE UPLOAD SUCCEEDED: {kaggle_user}/{KAGGLE_DATASET} versioned')\n",
                    "                upload_ok = True\n",
                    "            else:\n",
                    "                _log('KAGGLE UPLOAD FAILED: dataset not found after version')\n",
                    "        else:\n",
                    "            _log(f'KAGGLE UPLOAD FAILED: create={r} version={r2}')\n",
                    "\n",
                    "    if upload_ok:\n",
                    "        signal('KAGGLE UPLOAD SUCCEEDED')\n",
                    "    else:\n",
                    "        signal('KAGGLE UPLOAD FAILED')\n",
                    "\n",
                    "except Exception as e:\n",
                    "    _log(f'KAGGLE UPLOAD FAILED: {e}')\n",
                    "finally:\n",
                    "    for p in ['/tmp/models/dataset-metadata.json', '/tmp/downloads']:\n",
                    "        try:\n",
                    "            if os.path.isfile(p):\n",
                    "                os.remove(p)\n",
                    "            elif os.path.isdir(p):\n",
                    "                shutil.rmtree(p, ignore_errors=True)\n",
                    "        except Exception:\n",
                    "            pass\n",
                    "    signal('UPLOAD COMPLETE')\n",
                    "    print('ENDPOINT UPLOAD FINISHED', flush=True)\n",
                ],
            },
        ],
        "metadata": {
            "kaggle": {
                "accelerator": "CPU",
                "kernel_type": "notebook",
                "language": "python",
                "dataset_sources": [],
                "env_variables": [],
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": True,
                "model_sources": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return nb


def _title_from_slug(slug: str) -> str:
    return slug.replace("-", " ").title()


def write_metadata(
    cfg: dict[str, Any], output_dir: str, upload_only: bool = False
) -> None:
    username = _detect_kaggle_username(cfg)
    kernel_slug = get(cfg, "identity", "kernel_slug", default="endpoint-engine")
    engine_accelerator = get(cfg, "engine", "accelerator", default="cpu")
    if upload_only:
        # Upload kernel is always CPU-only
        engine_accelerator = "cpu"
        kernel_slug = "endpoint-upload"
    title = _title_from_slug(kernel_slug)
    kaggle_dataset = get(cfg, "kaggle_dataset", default="") or ""
    kaggle_dataset_ref = get(cfg, "kaggle_dataset_ref", default="") or ""
    engine_dataset_ref = get(cfg, "engine", "engine_dataset_ref", default="") or ""

    metadata = {
        "id": f"{username}/{kernel_slug}" if username else "<username>/endpoint-engine",
        "title": title,
        "code_file": "endpoint_setup.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": engine_accelerator in _KAGGLE_ENABLE_GPU,
        "enable_tpu": engine_accelerator in _KAGGLE_ENABLE_TPU,
        "enable_internet": True,
        "dataset_sources": (
            []
            if upload_only
            else (
                [kaggle_dataset_ref]
                if kaggle_dataset_ref
                else (
                    [f"{username}/{kaggle_dataset}"]
                    if username and kaggle_dataset
                    else []
                )
            )
            + ([engine_dataset_ref] if engine_dataset_ref else [])
        ),
        "model_sources": [],
        "accelerator": _KAGGLE_LABEL_MAP.get(engine_accelerator, "CPU"),
        "env_variables": [],
    }
    meta_path = os.path.join(output_dir, "kernel-metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Endpoint Master Build Script")
    parser.add_argument(
        "--config",
        default=os.path.join(REPO_ROOT, "endpoint-config.yaml"),
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Build minimal upload-only notebook (no engine/server)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    os.makedirs(ENGINE_OUTPUT_DIR, exist_ok=True)

    if args.upload_only:
        notebook = build_upload_notebook(cfg)
    else:
        notebook = build_notebook(cfg)
    nb_path = os.path.join(ENGINE_OUTPUT_DIR, "endpoint_setup.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[BUILD] Notebook written: {nb_path}")

    write_metadata(cfg, ENGINE_OUTPUT_DIR, upload_only=args.upload_only)
    print(f"[BUILD] Metadata written to: {ENGINE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
