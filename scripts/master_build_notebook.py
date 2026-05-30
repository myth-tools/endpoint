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
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


def build_notebook(
    cfg: dict[str, Any],
) -> dict[str, Any]:
    username = get(cfg, "identity", "kaggle_username", default="") or ""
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
    py_pkgs = shlex.join(py_pkgs_list)

    # Resolve default model — either explicit or from models list
    default_model = get(cfg, "default_model", default="") or ""
    default_model_file = get(cfg, "default_model_file", default="") or ""
    if not default_model or not default_model_file:
        models_list: list[dict[str, Any]] = get(cfg, "models", default=[])
        default_idx = get(cfg, "default_model_index", default=0)
        if not models_list:
            default_idx = 0
        elif default_idx >= len(models_list):
            default_idx = len(models_list) - 1
        if models_list and 0 <= default_idx < len(models_list):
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
            req = urllib.request.Request(
                url, headers={"User-Agent": "endpoint-cli/0.1.0"}
            )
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

    # Infer model_type from HF API or default to "text"
    model_type = "text"
    default_model_raw = default_model or ""
    if default_model_raw:
        try:
            import json as _json
            import urllib.request as _ur

            _url = f"https://huggingface.co/api/models/{default_model_raw}"
            _req = _ur.Request(_url, headers={"User-Agent": "endpoint-cli/0.1.0"})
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
                    "\n",
                    "def signal(m):\n",
                    "    try:\n",
                    "        _sp.run(['curl', '-s', '-d', f'STATUS: [{SESSION_ID}] {m}', f'https://ntfy.sh/{SIGNAL_TOPIC}'], capture_output=True, timeout=5, check=False)\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "\n",
                    "def broadcast(url):\n",
                    "    try:\n",
                    "        b64 = base64.b64encode(f'WS:{url}'.encode()).decode()\n",
                    "        _sp.run(['curl', '-s', '-d', b64, f'https://ntfy.sh/{SIGNAL_TOPIC}'], capture_output=True, timeout=5, check=False)\n",
                    "    except Exception:\n",
                    "        pass\n",
                    "\n",
                    "os.system('pkill -x cloudflared 2>/dev/null; pkill -x cloudflared-linux-amd64 2>/dev/null; true')\n",
                    "os.system('pkill -x llama-server 2>/dev/null; pkill -x sd-server 2>/dev/null; true')\n",
                    "os.system('mkdir -p logs models')\n",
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
                    "    for _ in range(30):\n",
                    "        if os.system('pgrep -x \"apt|apt-get|dpkg\"') != 0:\n",
                    "            return\n",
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
                    "os.makedirs('/kaggle/working/models', exist_ok=True)\n",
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
                    "# Model download via wget in Python thread (parallel with llama-server).\n",
                    "# wget bypasses HuggingFace Hub API rate limiting for unauthenticated users.\n",
                    "signal('PHASE B2: MODEL + LLAMA-SERVER...')\n",
                    "model_thread = None\n",
                    "if DEFAULT_MODEL and not [f for f in os.listdir('/kaggle/working/models') if f.endswith('.gguf')]:\n",
                    "    def _dl_model():\n",
                    "        import secrets\n",
                    "        try:\n",
                    "            if DEFAULT_MODEL_FILE:\n",
                    "                repo = DEFAULT_MODEL.split('/')[0]\n",
                    "                model_name = '/'.join(DEFAULT_MODEL.split('/')[1:])\n",
                    "                url = f'https://huggingface.co/{repo}/{model_name}/resolve/main/{DEFAULT_MODEL_FILE}'\n",
                    "                tmp = f'/tmp/model_{os.getpid()}_{secrets.token_hex(4)}.gguf'\n",
                    "                dst = f'/kaggle/working/models/{DEFAULT_MODEL_FILE}'\n",
                    "                r = _sp.run(['wget', '-q', '--timeout=300', '--tries=3', url, '-O', tmp], capture_output=True, timeout=600)\n",
                    "                if r.returncode == 0:\n",
                    "                    shutil.move(tmp, dst)\n",
                    "                else:\n",
                    "                    print(f'MODEL DOWNLOAD FAILED (wget exit {r.returncode})')\n",
                    "            else:\n",
                    "                from huggingface_hub import list_repo_files, hf_hub_download\n",
                    "                files = list_repo_files(DEFAULT_MODEL, repo_type='model')\n",
                    "                ggufs = [f for f in files if f.endswith(('.gguf', '.ggml')) and not f.startswith('.')]\n",
                    "                if not ggufs:\n",
                    "                    print(f'MODEL DOWNLOAD FAILED — no GGUF files found in {DEFAULT_MODEL}')\n",
                    "                else:\n",
                    "                    def _quant_key(n):\n",
                    "                        l = n.lower()\n",
                    "                        if 'q4_k_m' in l or 'q5_k_m' in l: return 0\n",
                    "                        if 'q4' in l or 'q5' in l: return 1\n",
                    "                        if 'q8' in l: return 2\n",
                    "                        if 'q3' in l or 'q2' in l: return 3\n",
                    "                        if 'q6' in l: return 4\n",
                    "                        return 5\n",
                    "                    ggufs.sort(key=_quant_key)\n",
                    "                    gf = ggufs[0]\n",
                    "                    print(f'Auto-discovered: {gf}')\n",
                    "                    hf_hub_download(\n",
                    "                        repo_id=DEFAULT_MODEL, filename=gf,\n",
                    "                        local_dir='/kaggle/working/models',\n",
                    "                        local_dir_use_symlinks=False, resume_download=True,\n",
                    "                    )\n",
                    "            if any(f.endswith('.gguf') for f in os.listdir('/kaggle/working/models')):\n",
                    "                print('MODEL DOWNLOAD COMPLETED')\n",
                    "            else:\n",
                    "                print('MODEL DOWNLOAD FAILED — no .gguf files in models/')\n",
                    "        except Exception as e:\n",
                    "            print(f'MODEL DOWNLOAD FAILED: {e}')\n",
                    "    model_thread = threading.Thread(target=_dl_model, daemon=True)\n",
                    "    model_thread.start()\n",
                    "\n",
                    "# Llama-server download/build (shell, overlaps with model download)\n",
                    "os.system('''(\n",
                    "    set +e\n",
                    "\n",
                    "    _dl_extract() {\n",
                    '        local url="$1" dst_dir="$2" expected="$3"\n',
                    '        local ext="${url##*.}"\n',
                    '        local tmpf="/tmp/llama-bin_${SESSION_ID}_$$.${ext}"\n',
                    '        echo "Downloading: $url"\n',
                    "        local wret\n",
                    "        wget -q --timeout=120 --retry-connrefused --tries=3 \\\n",
                    '          -U "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36" \\\n',
                    '          -O "$tmpf" "$url" 2>/dev/null\n',
                    "        wret=$?\n",
                    '        if [ "$wret" -ne 0 ]; then\n',
                    '            echo "DOWNLOAD FAILED (wget exit $wret)"\n',
                    '            rm -f "$tmpf"\n',
                    "            return 1\n",
                    "        fi\n",
                    "        local fsize\n",
                    '        fsize=$(stat -c%s "$tmpf" 2>/dev/null || echo 0)\n',
                    '        echo "Downloaded OK (${fsize} bytes)"\n',
                    '        if [ "$fsize" -lt 1000000 ]; then\n',
                    '            echo "WARNING: tarball seems too small (${fsize} bytes) - may be invalid"\n',
                    "        fi\n",
                    "        # Handle zip files (sd-server releases) and tar.gz files (llama.cpp)\n",
                    '        mkdir -p "$dst_dir" || return 1\n',
                    '        if [ "$ext" = "zip" ]; then\n',
                    '            unzip -o -q "$tmpf" -d "$dst_dir" || { rm -f "$tmpf"; return 1; }\n',
                    "        else\n",
                    "            # tar.gz: Strategy 1: extract with --strip-components=1\n",
                    '            if tar -xf "$tmpf" --strip-components=1 -C "$dst_dir" 2>/dev/null; then\n',
                    '                if [ -x "$dst_dir/$expected" ]; then\n',
                    '                    rm -f "$tmpf"\n',
                    "                    return 0\n",
                    "                fi\n",
                    "            fi\n",
                    "            # Strategy 2: extract without stripping, then find binary anywhere\n",
                    '            rm -rf "$dst_dir"\n',
                    '            mkdir -p "$dst_dir" || return 1\n',
                    '            tar -xf "$tmpf" -C "$dst_dir" || { rm -f "$tmpf"; return 1; }\n',
                    "        fi\n",
                    '        rm -f "$tmpf"\n',
                    "        local found\n",
                    '        found=$(find "$dst_dir" -name "$expected" -type f 2>/dev/null | head -1)\n',
                    '        if [ -n "$found" ]; then\n',
                    '            chmod +x "$found"\n',
                    "            local bin_dir\n",
                    '            bin_dir=$(dirname "$found")\n',
                    '            if [ "$bin_dir" != "$dst_dir" ]; then\n',
                    '                mv "$bin_dir"/* "$dst_dir/" 2>/dev/null || true\n',
                    "            fi\n",
                    "            return 0\n",
                    "        fi\n",
                    '        echo "ERROR: $expected not found after extraction"\n',
                    '        ls "$dst_dir/" 2>/dev/null | head -20\n',
                    "        return 1\n",
                    "    }\n",
                    "\n",
                    "    # ---- CPU/TPU mode: download CPU pre-built binary (fast path, ~5s) ----\n",
                    '    if [ "$LLM_ACCELERATOR" = "cpu" ] || [ "$LLM_ACCELERATOR" = "tpu" ]; then\n',
                    "        if [ ! -x /kaggle/working/llama-server ]; then\n",
                    '            echo "DOWNLOADING PRE-BUILT CPU LLAMA-SERVER..."\n',
                    "            LATEST_TAG=$(curl -sL --retry 2 --retry-delay 3 \"https://api.github.com/repos/ggml-org/llama.cpp/releases/latest\" | jq -r '.tag_name' 2>/dev/null)\n",
                    '            if [ -n "$LATEST_TAG" ]; then\n',
                    '                CPU_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LATEST_TAG}/llama-${LATEST_TAG}-bin-ubuntu-x64.tar.gz"\n',
                    '                if _dl_extract "$CPU_URL" /kaggle/working/llama-prebuild llama-server; then\n',
                    "                    chmod +x /kaggle/working/llama-prebuild/llama-server\n",
                    "                    mv /kaggle/working/llama-prebuild/* /kaggle/working/ 2>/dev/null || true\n",
                    "                    /kaggle/working/llama-server --version >/dev/null 2>&1 && \\\n",
                    '                    echo "CPU PRE-BUILT LLAMA-SERVER READY" || \\\n',
                    "                    { rm -f /kaggle/working/llama-server; }\n",
                    "                fi\n",
                    "                rm -rf /kaggle/working/llama-prebuild /tmp/llama-bin_*.tar.gz\n",
                    "            fi\n",
                    "        fi\n",
                    "    fi\n",
                    "\n",
                    "    # ---- GPU T4 mode: download CUDA pre-built from ai-dock (fast path, ~30s) ----\n",
                    '    if [ "$LLM_ACCELERATOR" = "gpu_t4" ] && [ ! -x /kaggle/working/llama-server ]; then\n',
                    '        echo "DOWNLOADING PRE-BUILT CUDA LLAMA-SERVER..."\n',
                    "        CUDA_TAG=$(curl -sL --retry 2 --retry-delay 3 \"https://api.github.com/repos/ai-dock/llama.cpp-cuda/releases/latest\" | jq -r '.tag_name' 2>/dev/null)\n",
                    '        if [ -n "$CUDA_TAG" ]; then\n',
                    '            CUDA_URL="https://github.com/ai-dock/llama.cpp-cuda/releases/download/${CUDA_TAG}/llama.cpp-${CUDA_TAG}-cuda-12.8-amd64.tar.gz"\n',
                    '            if _dl_extract "$CUDA_URL" /kaggle/working/llama-cuda llama-server; then\n',
                    "                chmod +x /kaggle/working/llama-cuda/llama-server\n",
                    "                mv /kaggle/working/llama-cuda/* /kaggle/working/ 2>/dev/null || true\n",
                    "                /kaggle/working/llama-server --version >/dev/null 2>&1 && \\\n",
                    '                echo "CUDA PRE-BUILT LLAMA-SERVER READY" || \\\n',
                    "                { rm -f /kaggle/working/llama-server; }\n",
                    "                if [ -x /kaggle/working/llama-server ]; then\n",
                    "                    # Verify CUDA linkage — if ldd shows libcuda, we're good\n",
                    "                    ldd /kaggle/working/llama-server 2>/dev/null | grep -q libcuda && \\\n",
                    '                    echo "CUDA PRE-BUILT VALIDATED" || \\\n',
                    '                    echo "WARNING: Pre-built CUDA binary may not link CUDA properly"\n',
                    "                fi\n",
                    "            fi\n",
                    "            rm -rf /kaggle/working/llama-cuda /tmp/llama-bin_*.tar.gz\n",
                    "        fi\n",
                    "    fi\n",
                    "\n",
                    "    # ---- sd-server (image/video gen only) ----\n",
                    '    if [ "$MODEL_TYPE" = "image" ] || [ "$MODEL_TYPE" = "video" ]; then\n',
                    "        if [ ! -x /kaggle/working/sd-server ]; then\n",
                    '            echo "DOWNLOADING PRE-BUILT VULKAN SD-SERVER..."\n',
                    "            SD_TAG=$(curl -sL --retry 2 --retry-delay 3 \"https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest\" | jq -r '.tag_name' 2>/dev/null)\n",
                    '            if [ -n "$SD_TAG" ]; then\n',
                    "                # Find the Vulkan Linux asset URL from the release\n",
                    '                SD_URL=$(curl -sL --retry 2 "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/tags/${SD_TAG}" | jq -r \'.assets[] | select(.name | test("Linux"; "i") and test("vulkan"; "i")) | .browser_download_url\' 2>/dev/null | head -1)\n',
                    '                if [ -n "$SD_URL" ]; then\n',
                    '                    if _dl_extract "$SD_URL" /kaggle/working/sd-prebuild sd-server; then\n',
                    "                        chmod +x /kaggle/working/sd-prebuild/sd-server\n",
                    "                        mv /kaggle/working/sd-prebuild/* /kaggle/working/ 2>/dev/null || true\n",
                    "                        if [ -x /kaggle/working/sd-server ]; then\n",
                    '                            echo "VULKAN SD-SERVER READY"\n',
                    "                        else\n",
                    '                            echo "sd-server extraction failed — binary not found"\n',
                    "                            rm -f /kaggle/working/sd-server\n",
                    "                        fi\n",
                    "                    else\n",
                    '                        echo "sd-server download/extraction failed"\n',
                    "                    fi\n",
                    "                    rm -rf /kaggle/working/sd-prebuild /tmp/llama-bin_*.tar.gz\n",
                    "                else\n",
                    '                    echo "No Vulkan Linux sd-server asset found in latest release"\n',
                    "                fi\n",
                    "            else\n",
                    '                echo "Could not fetch latest sd-server release tag"\n',
                    "            fi\n",
                    "        fi\n",
                    "    fi\n",
                    "\n",
                    "    # ---- GPU P100 mode: download Vulkan pre-built (fast path, ~30s) ----\n",
                    '    if [ "$LLM_ACCELERATOR" = "gpu_p100" ] && [ ! -x /kaggle/working/llama-server ]; then\n',
                    '        echo "DOWNLOADING PRE-BUILT VULKAN LLAMA-SERVER..."\n',
                    "        DEBIAN_FRONTEND=noninteractive apt-get install -y libvulkan1 2>/dev/null || true\n",
                    "        VK_TAG=$(curl -sL --retry 2 --retry-delay 3 \"https://api.github.com/repos/ggml-org/llama.cpp/releases/latest\" | jq -r '.tag_name' 2>/dev/null)\n",
                    '        if [ -n "$VK_TAG" ]; then\n',
                    '            VK_URL="https://github.com/ggml-org/llama.cpp/releases/download/${VK_TAG}/llama-${VK_TAG}-bin-ubuntu-vulkan-x64.tar.gz"\n',
                    '            if _dl_extract "$VK_URL" /kaggle/working/llama-vulkan llama-server; then\n',
                    "                chmod +x /kaggle/working/llama-vulkan/llama-server\n",
                    "                mv /kaggle/working/llama-vulkan/* /kaggle/working/ 2>/dev/null || true\n",
                    "                /kaggle/working/llama-server --version >/dev/null 2>&1 && \\\n",
                    '                echo "VULKAN PRE-BUILT LLAMA-SERVER READY" || \\\n',
                    "                { rm -f /kaggle/working/llama-server; }\n",
                    "            fi\n",
                    "            rm -rf /kaggle/working/llama-vulkan /tmp/llama-bin_*.tar.gz\n",
                    "        fi\n",
                    "    fi\n",
                    "\n",
                    "    # Final check — no source build fallback\n",
                    "    if [ ! -x /kaggle/working/llama-server ]; then\n",
                    '        echo "FATAL: LLAMA-SERVER BUILD FAILED"\n',
                    "        exit 1\n",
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
                    "    model_thread.join()\n",
                    "\n",
                    "if os.path.exists('/kaggle/working/llama-server'):\n",
                    "    signal('LLAMA-SERVER READY')\n",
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
                    "else:\n",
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
                    "import urllib.request\n",
                    "\n",
                    "# Model already downloaded in Stage 1B (wget/huggingface-cli)\n",
                    "# Just verify and update settings\n",
                    "model_dir = '/kaggle/working/models'\n",
                    "models_list = [f for f in os.listdir(model_dir) if f.endswith('.gguf')] if os.path.exists(model_dir) else []\n",
                    "signal(f'AVAILABLE MODELS: {models_list}')\n",
                    "\n",
                    "if models_list:\n",
                    "    with open('/kaggle/working/engine_settings.json', encoding='utf-8') as f:\n",
                    "        s = json.load(f)\n",
                    "    s['default_model'] = models_list[0].replace('.gguf', '')\n",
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
                "dataset_sources": [],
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


def _title_from_slug(slug: str) -> str:
    return slug.replace("-", " ").title()


def write_metadata(cfg: dict[str, Any], output_dir: str) -> None:
    username = get(cfg, "identity", "kaggle_username", default="")
    kernel_slug = get(cfg, "identity", "kernel_slug", default="endpoint-engine")
    engine_accelerator = get(cfg, "engine", "accelerator", default="cpu")
    title = _title_from_slug(kernel_slug)

    metadata = {
        "id": f"{username}/{kernel_slug}" if username else "<username>/endpoint-engine",
        "title": title,
        "code_file": "endpoint_setup.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": engine_accelerator in _KAGGLE_ENABLE_GPU,
        "enable_internet": True,
        "dataset_sources": [],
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
    args = parser.parse_args()

    cfg = load_config(args.config)

    os.makedirs(ENGINE_OUTPUT_DIR, exist_ok=True)

    notebook = build_notebook(cfg)
    nb_path = os.path.join(ENGINE_OUTPUT_DIR, "endpoint_setup.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[BUILD] Notebook written: {nb_path}")

    write_metadata(cfg, ENGINE_OUTPUT_DIR)
    print(f"[BUILD] Metadata written to: {ENGINE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
