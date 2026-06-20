# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""
Endpoint CLI — Industry-Grade LLM VPS Management Tool

Manage free OpenAI-compatible LLM inference on Kaggle from your terminal.
"""

import tomllib
from pathlib import Path

try:
    from importlib.metadata import version as _v

    __version__ = _v("endpoint-vps")
except Exception:
    _p = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if _p.exists():
        with open(_p, "rb") as _f:
            __version__ = tomllib.load(_f)["project"]["version"]
    else:
        __version__ = "0.1.0"
