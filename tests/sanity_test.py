# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>

"""
Endpoint Codebase Sanity & Quality Audit Suite
"""

import ast
import base64
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).parent.parent
PYTHON_TARGETS = ["engine", "scripts", "endpoint"]

ALL_PYTHON_FILES: list[Path] = []
for d in PYTHON_TARGETS:
    target = ROOT_DIR / d
    if target.exists():
        ALL_PYTHON_FILES.extend(target.rglob("*.py"))
ALL_PYTHON_FILES = [f for f in ALL_PYTHON_FILES if ".venv" not in f.parts]

KNOWN_COMMANDS = {
    "boot",
    "stop",
    "status",
    "models",
    "remove",
    "settings",
    "upload",
    "init",
    "doctor",
    "help",
    "version",
    "autocomplete",
    "connect",
    "base-url",
    "logs",
    "watch",
    "provider-config",
    "kill-all",
    "register",
}

LICENSE_HEADER = "GNU General Public License"


# ─── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="session")
def python_files() -> list[Path]:
    return list(ALL_PYTHON_FILES)


# ─── 1. Syntax & Compilation ─────────────────────────────────


def test_syntax(python_files: list[Path]) -> None:
    assert len(python_files) > 0, "No Python files found"
    for fp in python_files:
        try:
            ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {fp}: {e}")


def test_compilation(python_files: list[Path]) -> None:
    for fp in python_files:
        try:
            compile(fp.read_text(encoding="utf-8"), str(fp), "exec")
        except Exception as e:
            pytest.fail(f"Compile error in {fp}: {e}")


# ─── 2. Naming Conventions ───────────────────────────────────


def test_naming(python_files: list[Path]) -> None:
    for fp in python_files:
        content = fp.read_text(encoding="utf-8")
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not re.match(r"^[a-z_][a-z0-9_]*$", node.name):
                    pytest.fail(f"Function '{node.name}' in {fp} must be snake_case")
            if isinstance(node, ast.ClassDef):
                if not re.match(r"^_?[A-Z][a-zA-Z0-9]*$", node.name):
                    pytest.fail(f"Class '{node.name}' in {fp} must be PascalCase")


# ─── 3. Security Hardening ───────────────────────────────────

DANGEROUS_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("eval", "eval()", re.compile(r"\beval\s*\(")),
    ("exec", "exec()", re.compile(r"\bexec\s*\(")),
    ("shell=True", "subprocess with shell=True", re.compile(r"shell\s*=\s*True")),
    ("unsafe yaml.load", "yaml.load() without Loader", re.compile(r"yaml\.load\s*\(")),
]


def test_security_dangerous_patterns(python_files: list[Path]) -> None:
    for fp in python_files:
        content = fp.read_text(encoding="utf-8")
        for _name, desc, pattern in DANGEROUS_PATTERNS:
            if fp.name == "master_build_notebook.py" and _name == "shell=True":
                continue
            for i, line in enumerate(content.splitlines(), 1):
                if pattern.search(line):
                    pytest.fail(f"{desc} at {fp}:{i}: {line.strip()}")


def test_security_hardcoded_secrets(python_files: list[Path]) -> None:
    pattern = re.compile(
        r"(?i)(api[_-]?key|secret|password|token|bearer)"
        r'[:=]\s*["\'][a-zA-Z0-9+/=]{10,}["\']'
    )
    for fp in python_files:
        content = fp.read_text(encoding="utf-8")
        for i, line in enumerate(content.splitlines(), 1):
            if pattern.search(line):
                if not any(x in line.lower() for x in ["example", "placeholder"]):
                    pytest.fail(f"Potential secret in {fp}:{i}")


def test_security_subprocess_check(python_files: list[Path]) -> None:
    for fp in python_files:
        content = fp.read_text(encoding="utf-8")
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "run":
                    if (
                        isinstance(func.value, ast.Name)
                        and func.value.id == "subprocess"
                    ):
                        has_check = any(
                            kw.arg == "check" for kw in node.keywords if kw.arg
                        )
                        if not has_check:
                            line = content.splitlines()[node.lineno - 1].strip()
                            pytest.fail(
                                f"subprocess.run without check= at {fp}:{node.lineno}: {line}"
                            )


# ─── 4. Code Quality & Complexity ────────────────────────────

FUNCTION_LINE_LIMIT = 80
_FUNCTION_LIMIT_OVERRIDES: dict[str, int] = {
    "master_build_notebook.py": 1130,
    "engine.py": 161,
    "models_config.py": 100,
    "release.py": 100,
    "commands.py": 375,
    "core.py": 100,
    "main.py": 110,
}


def test_function_line_limit(python_files: list[Path]) -> None:
    for fp in python_files:
        limit = _FUNCTION_LIMIT_OVERRIDES.get(fp.name, FUNCTION_LINE_LIMIT)
        if limit == 0:
            continue
        content = fp.read_text(encoding="utf-8")
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = node.lineno
                end = node.end_lineno or start
                nlines = end - start + 1
                if nlines > limit:
                    pytest.fail(
                        f"Function '{node.name}' in {fp} is {nlines} lines (limit {limit})"
                    )


def test_no_todo_fixme(python_files: list[Path]) -> None:
    pattern = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b", re.IGNORECASE)
    for fp in python_files:
        for i, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                pytest.fail(f"Unresolved marker in {fp}:{i}: {line.strip()}")


def test_no_print_in_production() -> None:
    target = ROOT_DIR / "engine"
    if not target.exists():
        pytest.skip(f"Target directory not found: {target}")
        return
    for fp in target.rglob("*.py"):
        content = fp.read_text(encoding="utf-8")
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id == "print":
                    pytest.fail(f"print() in {fp}:{node.lineno}")


# ─── 5. YAML Schema Validation ───────────────────────────────

CONFIG_SCHEMA: dict[str, Any] = {
    "identity": {
        "type": dict,
        "required": True,
        "children": {
            "api_key": {"type": str, "required": True},
            "kaggle_username": {"type": str, "required": False},
            "kernel_slug": {"type": str, "required": False},
        },
    },
    "engine": {
        "type": dict,
        "required": True,
        "children": {
            "version": {"type": str, "required": True},
            "engine_port": {"type": int, "required": False},
        },
    },
    "llm": {
        "type": dict,
        "required": True,
        "children": {
            "port": {"type": int, "required": False},
            "context_length": {"type": int, "required": False},
            "batch_size": {"type": int, "required": False},
            "threads": {"type": int, "required": False},
            "flash_attn": {"type": bool, "required": False},
            "max_tokens": {"type": int, "required": False},
            "temperature": {"type": (int, float), "required": False},
            "top_p": {"type": (int, float), "required": False},
            "top_k": {"type": int, "required": False},
            "repeat_penalty": {"type": (int, float), "required": False},
        },
    },
    "signal": {
        "type": dict,
        "required": True,
        "children": {
            "topic_prefix": {"type": str, "required": True},
        },
    },
    "packages": {
        "type": dict,
        "required": True,
        "children": {
            "system": {"type": list, "required": False},
            "python": {"type": list, "required": False},
        },
    },
    "proxy": {
        "type": dict,
        "required": False,
        "children": {
            "enabled": {"type": bool, "required": False},
            "domain": {"type": str, "required": False},
            "url": {"type": str, "required": False},
            "base_url": {"type": str, "required": False},
            "register_url": {"type": str, "required": False},
            "unregister_url": {"type": str, "required": False},
        },
    },
    "models": {"type": list, "required": True},
    "default_model": {"type": str, "required": False},
    "default_model_file": {"type": str, "required": False},
    "default_model_index": {"type": int, "required": False},
}


def _validate_config(data: Any, schema: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    if schema.get("required") and data is None:
        errors.append(f"Missing required key: {path}")
        return errors
    if data is None:
        return errors
    expected = schema.get("type")
    if expected and not isinstance(data, expected):
        errors.append(
            f"{path}: expected {expected.__name__}, got {type(data).__name__}"
        )
        return errors
    for child_name, child_schema in schema.get("children", {}).items():
        if isinstance(data, dict):
            errors.extend(
                _validate_config(
                    data.get(child_name), child_schema, f"{path}.{child_name}"
                )
            )
    return errors


def test_config_schema() -> None:
    try:
        import yaml
    except ImportError:
        pytest.skip("PyYAML not available")
    cfg_path = ROOT_DIR / "endpoint-config.yaml"
    assert cfg_path.exists(), "Missing endpoint-config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    assert isinstance(cfg, dict), "Config must be a mapping"
    errors = _validate_config(cfg, CONFIG_SCHEMA, "root")
    if errors:
        pytest.fail("\n".join(errors))


# ─── 6. Base64 Round-Trip ────────────────────────────────────


def test_base64_roundtrip() -> None:
    os_dir = ROOT_DIR / "engine"
    assert os_dir.exists(), "Missing engine directory"
    for fp in sorted(os_dir.rglob("*.py")):
        raw = fp.read_bytes()
        encoded = base64.b64encode(raw).decode()
        decoded = base64.b64decode(encoded)
        assert decoded == raw, f"Base64 roundtrip failed for {fp}"
        text = decoded.decode("utf-8")
        assert len(text) > 0, f"Empty file: {fp}"


# ─── 7. Man Page ─────────────────────────────────────────────


def test_man_page() -> None:
    man = ROOT_DIR / "man/endpoint.1"
    assert man.exists(), "Missing man page"
    content = man.read_text(encoding="utf-8")
    assert ".TH ENDPOINT 1" in content, "Invalid man page header"
    assert ".SH NAME" in content
    assert ".SH SYNOPSIS" in content
    assert ".SH COMMANDS" in content
    assert ".SH EXAMPLES" in content
    cmd_py = (ROOT_DIR / "endpoint" / "commands.py").read_text(encoding="utf-8")
    cmd_pattern = re.compile(r'"([\w-]+)":\s*"run_\w+"', re.MULTILINE)
    cli_cmds: set[str] = set()
    for match in cmd_pattern.finditer(cmd_py):
        cmd = match.group(1)
        if cmd in KNOWN_COMMANDS:
            cli_cmds.add(cmd)
    cli_cmds.add("help")
    all_cmds = set(re.findall(r"^\.B[IR]? (\S+)", content, re.MULTILINE))
    man_cmds = all_cmds & KNOWN_COMMANDS
    missing = cli_cmds - man_cmds
    if missing:
        pytest.fail(f"Commands missing from man page: {', '.join(sorted(missing))}")
    extra = man_cmds - cli_cmds
    if extra:
        pytest.fail(f"Commands in man page but not in CLI: {', '.join(sorted(extra))}")


# ─── 8. File Integrity ───────────────────────────────────────


def _get_manifest() -> list[str]:
    return [
        "engine/engine.py",
        "engine/models_config.py",
        "engine/__init__.py",
        "endpoint/__init__.py",
        "endpoint/__main__.py",
        "endpoint/py.typed",
        "endpoint/main.py",
        "endpoint/commands.py",
        "endpoint/core.py",
        "scripts/__init__.py",
        "scripts/master_build_notebook.py",
        "scripts/update_and_embed.py",
        "scripts/lint.py",
        "scripts/release.py",
        "pyproject.toml",
        "endpoint-config.yaml",
        "Makefile",
        "man/endpoint.1",
        "tests/sanity_test.py",
        "scripts/master_build_notebook.py",
        "cloudflare/__init__.py",
        "cloudflare/deploy.py",
        "cloudflare/proxy-worker.js",
        "cloudflare/wrangler.toml",
        ".gitignore",
        "LICENSE",
        "README.md",
    ]


def test_integrity() -> None:
    for p in _get_manifest():
        assert (ROOT_DIR / p).exists(), f"Missing: {p}"


# ─── 9. pyproject.toml ───────────────────────────────────────


def test_pyproject() -> None:
    pp = ROOT_DIR / "pyproject.toml"
    content = pp.read_text(encoding="utf-8")
    assert "[project]" in content
    assert "[build-system]" in content
    assert 'requires = ["hatchling"]' in content
    assert 'name = "endpoint-vps"' in content
    assert 'requires-python = ">=3.11"' in content
    if re.search(r'["\'][\w.-]+\s*==\s*\*["\']', content):
        pytest.fail("Wildcard dependencies prohibited")


def test_pyproject_scripts_exist() -> None:
    import tomllib

    pp = ROOT_DIR / "pyproject.toml"
    with open(pp, "rb") as f:
        data = tomllib.load(f)
    scripts = data.get("project", {}).get("scripts", {})
    assert scripts, "No entry points defined"
    for name, module_path in scripts.items():
        mod_parts = module_path.split(":")
        assert len(mod_parts) == 2, f"Invalid entry: {name} = {module_path}"
        file_path = ROOT_DIR / (mod_parts[0].replace(".", "/") + ".py")
        assert file_path.exists(), f"Entry {name} \u2192 missing file: {file_path}"
        assert f"def {mod_parts[1]}(" in file_path.read_text(encoding="utf-8"), (
            f"Function '{mod_parts[1]}()' not found for entry '{name}'"
        )


# ─── 10. Makefile ────────────────────────────────────────────


def test_makefile() -> None:
    mf = ROOT_DIR / "Makefile"
    assert mf.exists(), "Missing Makefile"
    content = mf.read_text(encoding="utf-8")
    for target in [
        "build:",
        "lint:",
        "test:",
        "release:",
        "publish:",
        "help:",
    ]:
        assert target in content, f"Makefile missing target: {target}"


# ─── 11. Kernel Metadata ─────────────────────────────────────


def test_kernel_metadata() -> None:
    km_path = (
        Path(tempfile.gettempdir()) / "endpoint-engine-output" / "kernel-metadata.json"
    )
    if not km_path.exists():
        pytest.skip(
            "Missing kernel-metadata.json — run 'endpoint boot' or build notebook first"
        )
    with open(km_path) as f:
        data = json.load(f)
    assert "id" in data
    assert "/" in data["id"]
    assert data.get("kernel_type") == "notebook"
    assert data.get("language") == "python"
    assert data.get("accelerator") in (
        "CPU",
        "GPU",
        "GPU T4 x2",
        "GPU P100",
        "TPU v5e-8",
    ), f"Unexpected accelerator: {data.get('accelerator')}"
    assert data.get("enable_internet") is True
    assert isinstance(data.get("enable_gpu"), bool)
    assert data.get("code_file") == "endpoint_setup.ipynb"


# ─── 12. Notebook Validation ────────────────────────────────


def test_notebook_is_valid() -> None:
    nb_path = (
        Path(tempfile.gettempdir()) / "endpoint-engine-output" / "endpoint_setup.ipynb"
    )
    if not nb_path.exists():
        pytest.skip(
            "Missing endpoint_setup.ipynb — run 'endpoint boot' or build notebook first"
        )
    with open(nb_path) as f:
        nb = json.load(f)
    assert "cells" in nb
    assert len(nb["cells"]) > 0
    assert "metadata" in nb
    sources = "".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "signal(" in sources, "Notebook missing signal calls"
    assert "json" in sources, "Notebook missing json usage"
    if "KAGGLE UPLOAD" not in sources:
        assert "base64" in sources, "Notebook missing base64 usage"


# ─── 13. Version Consistency ─────────────────────────────────


def test_version_consistency() -> None:
    """Version must match across pyproject.toml, __version__, endpoint-config.yaml."""
    import tomllib

    from endpoint import __version__

    pp = ROOT_DIR / "pyproject.toml"
    with open(pp, "rb") as f:
        data = tomllib.load(f)
    pyproject_ver = data["project"]["version"]
    assert __version__ == pyproject_ver, (
        f"Version mismatch: pyproject={pyproject_ver}, __version__={__version__}"
    )
    config_yaml = ROOT_DIR / "endpoint-config.yaml"
    if config_yaml.exists():
        for line in config_yaml.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^version:\s*['\"]?([\d.]+)['\"]?", line)
            if m:
                yaml_ver = m.group(1)
                assert pyproject_ver == yaml_ver, (
                    f"pyproject.toml ({pyproject_ver}) != endpoint-config.yaml ({yaml_ver})"
                )
                break


_VERSION_SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}
_VERSION_SKIP_FILES = {"release/SHA256SUMS.txt", "uv.lock"}
_VERSION_EXCEPTIONS: dict[str, set[int]] = {
    "endpoint/__init__.py": {29},
}


def _is_tool_version_ref(line: str, found_ver: str) -> bool:
    """Check if a version-like string on a line is likely a tool version reference."""
    lower = line.lower()

    if found_ver.startswith("3."):
        return False

    return (
        re.search(
            r'(?:^|[\s({])version\s*[=:]\s*["\']?' + re.escape(found_ver) + r'["\']?',
            lower,
        )
        is not None
        or re.search(
            r'__version__\s*=\s*["\']' + re.escape(found_ver) + r'["\']', lower
        )
        is not None
        or f"version-{found_ver}" in line
        or (line.startswith(".TH") and found_ver in line)
        or re.search(r"\b(endpoint|cli)[^\w]*v?" + re.escape(found_ver) + r"\b", lower)
        is not None
        or f'"version": "{found_ver}"' in line
        or ("ENGINE_VERSION" in line and found_ver in line)
    )


def test_version_consistency_across_files() -> None:
    """Every text file in the project must reference the correct version from pyproject.toml.

    Scans all text files for hardcoded version strings that appear to be tool
    version references (config values, __version__ assignments, badges, man page
    headers, etc.) and verifies they match pyproject.toml.
    """
    import tomllib

    pp = ROOT_DIR / "pyproject.toml"
    with open(pp, "rb") as f:
        data = tomllib.load(f)
    expected = data["project"]["version"]

    errors: list[str] = []
    seen: set[tuple[str, int]] = set()

    for fp in sorted(ROOT_DIR.rglob("*")):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(ROOT_DIR))

        if any(p in _VERSION_SKIP_DIRS for p in fp.relative_to(ROOT_DIR).parts):
            continue
        if rel in _VERSION_SKIP_FILES:
            continue

        try:
            content = fp.read_text(encoding="utf-8")
        except (UnicodeDecodeError, Exception):
            continue

        for i, line in enumerate(content.splitlines(), 1):
            key = (rel, i)
            if key in seen:
                continue
            seen.add(key)

            if rel in _VERSION_EXCEPTIONS and i in _VERSION_EXCEPTIONS[rel]:
                continue

            for m in re.finditer(r"(?<![.\d])v?(\d+\.\d+\.\d+)(?![.\d])", line):
                found = m.group(1)
                if found == expected:
                    continue
                if _is_tool_version_ref(line, found):
                    errors.append(
                        f"{rel}:{i}: references version {found!r}, expected {expected!r}"
                    )

    if errors:
        pytest.fail("Version inconsistencies found:\n" + "\n".join(errors))


# ─── 14. Import Resolution ──────────────────────────────────

_SKIP_IMPORT = {
    "models_config",
    "scripts",
    "engine",
    "uvicorn",
    "fastapi",
    "pydantic",
    "huggingface_hub",
    "jax",
    "diffusers",
    "flax",
    "PIL",
}


def _should_skip_import(name: str) -> bool:
    if name in _SKIP_IMPORT:
        return True
    top = name.split(".", 1)[0]
    return top in _SKIP_IMPORT


def test_imports_resolve(python_files: list[Path]) -> None:
    sys.path.insert(0, str(ROOT_DIR))
    for fp in python_files:
        for node in ast.walk(ast.parse(fp.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if _should_skip_import(name):
                        continue
                    try:
                        __import__(name)
                    except ImportError:
                        pytest.fail(f"Import '{name}' failed in {fp}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if _should_skip_import(module):
                    continue
                if module:
                    try:
                        __import__(module)
                    except ImportError:
                        pytest.fail(f"Import from '{module}' failed in {fp}")


# ─── 15. License Headers ────────────────────────────────────


def test_license_headers(python_files: list[Path]) -> None:
    missing = [
        str(fp.relative_to(ROOT_DIR))
        for fp in python_files
        if LICENSE_HEADER not in fp.read_text(encoding="utf-8")
    ]
    if missing:
        pytest.fail(f"Add GPL license header to: {', '.join(missing)}")


# ─── 16. CLI Duplicate Patterns ─────────────────────────────


def test_no_duplicate_cli_patterns() -> None:
    content = (ROOT_DIR / "endpoint" / "commands.py").read_text(encoding="utf-8")
    m = re.search(r"^COMMANDS: dict\[str, str\] = \{$", content, re.MULTILINE)
    assert m, "COMMANDS dict not found"
    start = m.end()
    end_m = re.search(r"^\}$", content[start:], re.MULTILINE)
    assert end_m, "COMMANDS dict end not found"
    cmds_text = content[start : start + end_m.end()]
    cmd_pattern = re.compile(r'"(\w+)":', re.MULTILINE)
    seen: dict[str, list[int]] = {}
    for match in cmd_pattern.finditer(cmds_text):
        cmd = match.group(1)
        line_num = start + match.start()
        line_num = content[:line_num].count("\n") + 1
        seen.setdefault(cmd, []).append(line_num)
    for cmd, lines in seen.items():
        if len(lines) > 1:
            pytest.fail(f"Command '{cmd}' appears {len(lines)}x at lines {lines}")


# ─── 17. Engine Response Schemas ────────────────────────────


def test_engine_json_responses() -> None:
    content = (ROOT_DIR / "engine" / "engine.py").read_text(encoding="utf-8")
    assert '"status"' in content and '"ok"' in content
    assert '"llama_ready"' in content
    assert '"model_loaded"' in content
    assert '"uptime"' in content
    assert '"docs"' in content
    assert '"/docs"' in content


# ─── 18. No Cache Dirs in Root ──────────────────────────────


def test_no_cache_dirs_in_project() -> None:
    for name in ("__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache"):
        assert not (ROOT_DIR / name).exists(), (
            f"Cache dir found in project root: {name}"
        )


# ─── 19. File Size Limits ────────────────────────────────────

FILE_SIZE_LIMIT_KB = 200


def test_file_sizes() -> None:
    for p in _get_manifest():
        fp = ROOT_DIR / p
        if fp.exists() and fp.is_file():
            size_kb = fp.stat().st_size / 1024
            if size_kb > FILE_SIZE_LIMIT_KB:
                pytest.fail(f"{p} is {size_kb:.1f} KB (limit {FILE_SIZE_LIMIT_KB} KB)")


# ─── 20. No Relative Imports ────────────────────────────────


def test_no_relative_imports(python_files: list[Path]) -> None:
    for fp in python_files:
        for i, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("from ..", "from .")):
                pytest.fail(f"Relative import in {fp}:{i}: {stripped}")
