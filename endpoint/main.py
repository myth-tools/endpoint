# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 Shesher Hasan <contact@shesher.work.gd>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#

"""Endpoint CLI — entry point with argparse dispatch + rich help."""

import argparse
import shutil
import sys
from typing import Any

from endpoint.commands import COMMANDS, run_version
from endpoint.core import console


def _add_provider_config_parser(
    sub: Any,
) -> None:
    p = sub.add_parser(
        "provider-config",
        help="Show Myth Org provider identity, live API key, and deployed models from the VPS",
        description="Queries the running VPS for its dynamic API key, deployed models with\n"
        "metadata (context length, type, reasoning), and displays them under the\n"
        "Myth Org provider identity. Use --model to filter and see usage examples.",
    )
    p.add_argument(
        "--model",
        "-m",
        default="",
        help="Filter to a model (exact/prefix/substring match) and show usage examples",
    )
    p.add_argument("--provider", "-p", default="", help=argparse.SUPPRESS)


def _add_kill_all_parser(
    sub: Any,
) -> None:
    p = sub.add_parser(
        "kill-all",
        help="Terminate all running Kaggle kernels (notebooks)",
        description="Lists all your currently running Kaggle kernels and terminates them.\n"
        "Prompts for confirmation unless --yes/-y is passed.",
    )
    p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    p.add_argument(
        "--all",
        action="store_true",
        help="Also delete inactive (completed/error) kernels",
    )


def _add_upload_parser(sub: Any) -> None:
    p = sub.add_parser("upload", help="Upload a GGUF model to Kaggle Dataset")
    p.add_argument(
        "--model",
        "-m",
        type=str,
        default="",
        metavar="HF_REPO",
        help="HuggingFace model repo (non-interactive)",
    )
    p.add_argument(
        "--file",
        "-f",
        type=str,
        default="",
        metavar="FILENAME",
        help="Specific GGUF filename in the repo",
    )
    p.add_argument(
        "--community",
        "-c",
        type=str,
        nargs="?",
        const=True,
        default=None,
        metavar="USERNAME",
        help="Browse models from a community member's public Kaggle Datasets",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=1800,
        metavar="SECONDS",
        help="Maximum wait time (default: 1800)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="endpoint",
        description="Endpoint CLI — Free LLM VPS on Kaggle",
        add_help=False,
    )
    parser.add_argument(
        "--help", "-h", action="store_true", help="Show this help message"
    )
    parser.add_argument("--version", "-v", action="store_true", help="Show version")

    accel = parser.add_mutually_exclusive_group()
    accel.add_argument(
        "-g",
        "--gpu",
        action="store_true",
        help="GPU accelerator (T4 x2; use --p100 for P100). Max 70B params",
    )
    accel.add_argument(
        "-t",
        "--tpu",
        action="store_true",
        help="TPU v5e-8 accelerator (max 100B params)",
    )

    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("boot", help="Deploy LLM VPS to Kaggle and stream status")
    p.add_argument(
        "--no-watch", action="store_true", help="Build and push without streaming"
    )
    p.add_argument("--p100", action="store_true", help="Use P100 GPU (default T4 x2)")
    p.add_argument(
        "--community",
        "-c",
        type=str,
        nargs="?",
        const=True,
        default=None,
        metavar="USERNAME",
        help="Browse models from a community member's public Kaggle Datasets. "
        "Pass a username or just --community to enter one at the prompt.",
    )

    sub.add_parser("stop", help="Stop the running VPS instance")
    p = sub.add_parser("register", help="Register tunnel URL with proxy")
    p.add_argument("--force", "-f", action="store_true", help="Skip proxy health check")
    sub.add_parser("status", help="Show kernel status, tunnel URL, and active models")
    sub.add_parser("watch", help="Stream boot/log status in real-time")
    sub.add_parser(
        "base-url", help="Show the API endpoint URL with example curl commands"
    )
    sub.add_parser("connect", help="Test API connectivity and show response")
    sub.add_parser("logs", help="Stream real-time VPS engine logs")

    p = sub.add_parser("models", help="List deployed models or Kaggle Datasets")
    p.add_argument(
        "--builtin", "-b", action="store_true", help="Show built-in models from config"
    )
    p.add_argument(
        "--kaggle",
        "-k",
        action="store_true",
        help="List models pushed to Kaggle Datasets",
    )

    p = sub.add_parser("remove", help="Remove a deployed model or Kaggle Dataset")
    p.add_argument(
        "model", nargs="?", default="", help="Model ID or Kaggle Dataset ref to remove"
    )
    p.add_argument(
        "--kaggle",
        "-k",
        action="store_true",
        help="Delete a Kaggle Dataset (pass dataset ref as model)",
    )

    p = sub.add_parser("settings", help="View or update engine parameters")
    p.add_argument("action", nargs="?", default="", help="'update' to change a setting")
    p.add_argument("key", nargs="?", default="", help="Setting key")
    p.add_argument("value", nargs="?", default="", help="Setting value")

    _add_upload_parser(sub)

    sub.add_parser("init", help="Interactive setup wizard for first-time configuration")
    sub.add_parser("doctor", help="Run system diagnostics to check dependencies")
    sub.add_parser("version", help="Show version and build information")
    _add_provider_config_parser(sub)
    _add_kill_all_parser(sub)

    p = sub.add_parser("autocomplete", help="Install shell completion (bash/zsh)")
    p.add_argument("shell", nargs="?", default="bash", help="Shell type (bash or zsh)")

    p = sub.add_parser("help", help="Show help for a specific command")
    p.add_argument("subcmd", nargs="?", default="", help="Command to get help for")

    return parser


def _find_subparser(
    parser: argparse.ArgumentParser, name: str
) -> argparse.ArgumentParser | None:
    subparsers = parser._subparsers
    if subparsers is None:
        return None
    for action in subparsers._group_actions:
        choices: Any = getattr(action, "choices", None)
        if choices:
            for choice, subparser in choices.items():
                if choice == name:
                    return subparser  # type: ignore[no-any-return]
    return None


# ── Rich help data ──────────────────────────────────────────────────

_VERSION: str = ""

_HELP_COMMANDS: dict[str, dict[str, Any]] = {
    "boot": {
        "use": "Deploy the LLM VPS to Kaggle. Interactive model selection, configuration, and deployment in one step.",
        "cat": "lifecycle",
        "args": "",
        "flags": {
            "--no-watch": "Build and push without streaming status signals",
            "--p100": "Use P100 GPU accelerator instead of default T4 x2",
        },
        "examples": [
            "endpoint boot",
            "endpoint boot --gpu",
            "endpoint boot --tpu --no-watch",
            "endpoint boot --p100",
        ],
    },
    "stop": {
        "use": "Stop the running VPS instance. Sends kill signal, deletes the Kaggle kernel, and clears cached credentials.",
        "cat": "lifecycle",
        "args": "",
        "flags": {},
        "examples": ["endpoint stop"],
    },
    "status": {
        "use": "Show kernel state, tunnel URL, and deployed models. Uses cached data with background refresh.",
        "cat": "lifecycle",
        "args": "",
        "flags": {},
        "examples": ["endpoint status"],
    },
    "watch": {
        "use": "Stream boot and engine status signals in real-time via ntfy.sh. Useful in a separate terminal while booting.",
        "cat": "lifecycle",
        "args": "",
        "flags": {},
        "examples": ["endpoint watch"],
    },
    "kill-all": {
        "use": "Terminate all running Kaggle kernels. Lists active kernels, asks for confirmation, then stops them in parallel.",
        "cat": "lifecycle",
        "args": "",
        "flags": {
            "--yes, -y": "Skip interactive confirmation prompt",
            "--all": "Also delete inactive (completed/error) kernels",
        },
        "examples": [
            "endpoint kill-all",
            "endpoint kill-all --yes",
            "endpoint kill-all --yes --all",
        ],
    },
    "register": {
        "use": "Register the tunnel URL with the Cloudflare proxy. Fetches the API key from the engine and registers the tunnel.",
        "cat": "config",
        "args": "",
        "flags": {
            "--force, -f": "Skip proxy health check and register anyway",
        },
        "examples": [
            "endpoint register",
            "endpoint register --force",
        ],
    },
    "base-url": {
        "use": "Show the API endpoint URL with ready-to-use curl examples for chat, embeddings, and model listing.",
        "cat": "api",
        "args": "",
        "flags": {},
        "examples": ["endpoint base-url"],
    },
    "connect": {
        "use": "Test API connectivity by querying /v1/models. Prints the raw JSON response on success.",
        "cat": "api",
        "args": "",
        "flags": {},
        "examples": ["endpoint connect"],
    },
    "logs": {
        "use": "Stream real-time VPS engine logs via Server-Sent Events (SSE). Press Ctrl+C to stop.",
        "cat": "api",
        "args": "",
        "flags": {},
        "examples": ["endpoint logs"],
    },
    "models": {
        "use": "List deployed models on the VPS or Kaggle Dataset storage.",
        "cat": "models",
        "args": "",
        "flags": {
            "--builtin, -b": "Show built-in models from local config (no VPS query needed)",
            "--kaggle, -k": "List models pushed to Kaggle Datasets",
        },
        "examples": [
            "endpoint models",
            "endpoint models --builtin",
            "endpoint models --kaggle",
        ],
    },
    "remove": {
        "use": "Remove a deployed model from the VPS or delete a Kaggle Dataset.",
        "cat": "models",
        "args": "[model]  Model ID or Kaggle Dataset ref to remove",
        "flags": {
            "--kaggle, -k": "Delete a Kaggle Dataset (pass ref as model arg)",
        },
        "examples": [
            "endpoint remove qwen2.5-1.5b-instruct-q4_k_m",
            "endpoint remove --kaggle username/endpoint-qwen2-5-coder-3b",
        ],
    },
    "upload": {
        "use": "Upload a GGUF model to Kaggle Dataset. Downloads from HuggingFace on a CPU-only Kaggle kernel using parallel accelerators (aria2c, hf_transfer), pushes to Dataset with retry, then exits. Supports non-interactive mode with --model.",
        "cat": "models",
        "args": "",
        "flags": {
            "--model, -m": "HuggingFace repo ID (non-interactive mode, skips prompt)",
            "--file, -f": "Specific GGUF filename in the repo (with --model)",
            "--community, -c": "Browse community Kaggle Datasets for model selection",
            "--timeout": "Maximum wait time in seconds (default: 1800)",
        },
        "examples": [
            "endpoint upload",
            "endpoint upload --model bartowski/Qwen2.5-Coder-3B-Instruct-abliterated-GGUF --file Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf",
            "endpoint upload -m bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF",
            "endpoint upload --community",
            "endpoint upload -c mohammadhasanulislam",
        ],
    },
    "settings": {
        "use": "View or update engine parameters on the running VPS. Supports temperature, context length, threads, flash attention, and more.",
        "cat": "models",
        "args": "[action]  'update' to change a setting. Omit to view all settings",
        "flags": {
            "key": "Setting key (required with 'update' action)",
            "value": "Setting value (required with 'update' action)",
        },
        "examples": [
            "endpoint settings",
            "endpoint settings update temperature 0.3",
            "endpoint settings update flash_attn true",
            "endpoint settings update context_length 16384",
        ],
    },
    "init": {
        "use": "Interactive setup wizard for first-time configuration. Creates ~/.config/endpoint/endpoint-config.yaml.",
        "cat": "config",
        "args": "",
        "flags": {},
        "examples": ["endpoint init"],
    },
    "doctor": {
        "use": "Run system diagnostics. Checks CLI tools, Python modules, Kaggle API token, config status, and proxy health.",
        "cat": "config",
        "args": "",
        "flags": {},
        "examples": ["endpoint doctor"],
    },
    "provider-config": {
        "use": "Show Myth Org provider identity, live API key, and deployed models with metadata. Use --model to filter.",
        "cat": "config",
        "args": "",
        "flags": {
            "--model, -m": "Filter displayed models (exact, prefix, or substring match) and show usage examples",
        },
        "examples": [
            "endpoint provider-config",
            "endpoint provider-config --model Qwen",
            "endpoint provider-config -m Qwen2.5-Coder",
        ],
    },
    "autocomplete": {
        "use": "Install shell completion for bash or zsh. Appends completion function to ~/.bashrc or ~/.zshrc.",
        "cat": "config",
        "args": "[shell]  Shell type: 'bash' (default) or 'zsh'",
        "flags": {},
        "examples": [
            "endpoint autocomplete",
            "endpoint autocomplete zsh",
        ],
    },
    "help": {
        "use": "Show help for a specific command with detailed usage, flags, and examples. Without arguments, prints general help.",
        "cat": "config",
        "args": "[command]  Command to get help for (e.g. boot, kill-all, settings)",
        "flags": {},
        "examples": [
            "endpoint help boot",
            "endpoint help kill-all",
            "endpoint help settings",
        ],
    },
    "version": {
        "use": "Show version and build information including CLI version, engine version, config path, and kernel ID.",
        "cat": "config",
        "args": "",
        "flags": {},
        "examples": ["endpoint version"],
    },
}

_COMMAND_CATEGORIES: list[tuple[str, str, list[str]]] = [
    (
        "LIFECYCLE",
        "lifecycle",
        [
            "boot",
            "stop",
            "status",
            "watch",
            "kill-all",
        ],
    ),
    (
        "API",
        "api",
        [
            "base-url",
            "connect",
            "logs",
        ],
    ),
    (
        "MODELS",
        "models",
        [
            "models",
            "upload",
            "remove",
            "settings",
        ],
    ),
    (
        "CONFIGURATION",
        "config",
        [
            "init",
            "doctor",
            "register",
            "provider-config",
            "autocomplete",
            "help",
            "version",
        ],
    ),
]


def _print_general_help() -> None:
    width = shutil.get_terminal_size().columns
    term_width = min(width, 88)

    hr = "\u2500" * (term_width - 4)

    console.print()
    console.print(f"  [cyan]\u256d{hr}\u256e[/cyan]", no_wrap=True)

    visible_line1 = f"  Endpoint CLI  v{_VERSION}"
    pad1 = max(0, (term_width - 4) - len(visible_line1))
    console.print(
        f"  [cyan]\u2502[/cyan][bold white]  Endpoint CLI  [cyan]v{_VERSION}[/cyan][/bold white]"
        + " " * pad1
        + "[cyan]\u2502[/cyan]"
    )

    line2 = "  Free LLM VPS on Kaggle \u2014 OpenAI-Compatible Inference"
    pad2 = max(0, (term_width - 4) - len(line2))
    console.print(
        f"  [cyan]\u2502[/cyan][white]{line2}[/white]"
        + " " * pad2
        + "[cyan]\u2502[/cyan]"
    )

    console.print(f"  [cyan]\u2570{hr}\u256f[/cyan]")
    print()

    console.print("  [bold]USAGE[/bold]")
    console.print("    endpoint <command> [options] [arguments]")
    console.print("    endpoint help <command>    Show detailed help for a command")
    console.print()

    console.print("  [bold]ACCELERATORS[/bold]")
    console.print(
        "    [dim]--gpu, -g[/dim]    GPU T4 x2          [dim]Up to 70B params \u00b7 30h/week[/dim]"
    )
    console.print(
        "    [dim]--tpu, -t[/dim]    TPU v5e-8          [dim]Up to 100B params \u00b7 20h/week[/dim]"
    )
    console.print(
        "    [dim](default)[/dim]    CPU only           [dim]Up to 20B params \u00b7 Unlimited[/dim]"
    )
    console.print()

    for cat_name, _cat_key, cmd_list in _COMMAND_CATEGORIES:
        console.print(f"  [bold]{cat_name}[/bold]")
        for cmd in cmd_list:
            info = _HELP_COMMANDS[cmd]
            desc = info["use"].split(".")[0] + "."
            console.print(f"    [cyan]{cmd:<16}[/cyan] {desc}")
            if info["flags"]:
                flag_text = ", ".join(info["flags"].keys())
                console.print(f"    {'':<18}[dim]Flags: {flag_text}[/dim]")
            if info["args"]:
                arg_line = info["args"].split("\n")[0]
                console.print(f"    {'':<18}[dim]{arg_line}[/dim]")
        console.print()

    console.print("  [bold]EXAMPLES[/bold]")
    console.print(
        "    [dim]endpoint init[/dim]                     First-time setup wizard"
    )
    console.print("    [dim]endpoint boot[/dim]                     Interactive deploy")
    console.print(
        "    [dim]endpoint boot --gpu --no-watch[/dim]    GPU deploy without streaming"
    )
    console.print(
        "    [dim]endpoint help kill-all[/dim]            Detailed help for a command"
    )
    console.print()

    console.print(
        "  [dim]See [bold cyan]endpoint help <command>[/bold cyan] for detailed usage, flags, and examples.[/dim]"
    )
    console.print()


def _print_command_help(command: str) -> None:
    info = _HELP_COMMANDS.get(command)
    if not info:
        console.print(f"  [red]Unknown command:[/red] {command}")
        console.print(
            "  Run [bold cyan]endpoint help[/bold cyan] for a list of available commands."
        )
        return

    width = shutil.get_terminal_size().columns
    term_width = min(width, 88)
    hr = "\u2500" * (term_width - 4)

    console.print()
    console.print(f"  [cyan]\u256d{hr}\u256e[/cyan]", no_wrap=True)

    line1 = f"  endpoint {command}"
    pad1 = max(0, (term_width - 4) - len(line1))
    console.print(
        f"  [cyan]\u2502[/cyan][bold white]{line1}[/bold white]"
        + " " * pad1
        + "[cyan]\u2502[/cyan]"
    )

    console.print(f"  [cyan]\u2570{hr}\u256f[/cyan]")
    print()

    console.print("  [bold]USE CASE[/bold]")
    console.print(f"    {info['use']}")
    console.print()

    if info["flags"]:
        console.print("  [bold]FLAGS[/bold]")
        for flag, desc in info["flags"].items():
            console.print(f"    [cyan]{flag:<22}[/cyan] {desc}")
        console.print()

    if info["args"]:
        console.print("  [bold]ARGUMENTS[/bold]")
        for line in info["args"].split("\n"):
            console.print(f"    {line}")
        console.print()

    if info["examples"]:
        console.print("  [bold]EXAMPLES[/bold]")
        for ex in info["examples"]:
            console.print(f"    [dim]$[/dim] {ex}")
        console.print()

    console.print("  [bold]GLOBAL FLAGS[/bold] (use before subcommand)")
    console.print("    [cyan]--help, -h[/cyan]         Show this help message")
    console.print(
        "    [cyan]--version, -v[/cyan]      Show version and build information"
    )
    console.print(
        "    [cyan]--gpu, -g[/cyan]          GPU T4 x2 accelerator (mutually exclusive with --tpu)"
    )
    console.print(
        "    [cyan]--tpu, -t[/cyan]          TPU v5e-8 accelerator (mutually exclusive with --gpu)"
    )
    console.print()

    see_also = _get_see_also(command)
    if see_also:
        console.print("  [bold]SEE ALSO[/bold]")
        links = ", ".join(f"[cyan]{s}[/cyan]" for s in see_also)
        console.print(f"    {links}")
        console.print()

    console.print(
        f"  [dim]Run [bold cyan]endpoint {command} --help[/bold cyan] for the argparse reference.[/dim]"
    )
    console.print()


def _get_see_also(command: str) -> list[str]:
    mapping: dict[str, list[str]] = {
        "boot": ["stop", "status", "register"],
        "stop": ["boot", "kill-all", "status"],
        "status": ["boot", "base-url", "watch", "logs"],
        "watch": ["boot", "logs", "status"],
        "kill-all": ["stop", "boot"],
        "register": ["boot", "status", "base-url", "provider-config"],
        "base-url": ["connect", "status", "logs"],
        "connect": ["base-url", "status"],
        "logs": ["status", "watch", "base-url"],
        "models": ["remove", "settings"],
        "upload": ["models", "remove", "boot"],
        "remove": ["models"],
        "settings": ["models", "init", "doctor"],
        "init": ["doctor", "boot"],
        "doctor": ["init", "boot"],
        "provider-config": ["register", "models", "base-url"],
        "autocomplete": ["help"],
        "help": ["autocomplete"],
        "version": ["help"],
    }
    return mapping.get(command, [])


def _get_version_str() -> str:
    from endpoint import __version__

    return __version__


def _setup_interrupt_handler() -> None:
    _orig_hook = sys.excepthook

    def _hook(typ: type[BaseException], val: BaseException, tb: Any) -> None:
        if issubclass(typ, KeyboardInterrupt):
            print()
            console.panel(
                "[yellow]\u26a0[/] Interrupted by user",
                border_style="yellow",
            )
            sys.exit(130)
        _orig_hook(typ, val, tb)

    sys.excepthook = _hook


def main() -> None:
    _setup_interrupt_handler()
    parser = build_parser()
    args = parser.parse_args()

    global _VERSION
    _VERSION = _get_version_str()

    if args.version:
        run_version(vars(args))
        return

    if not args.command or args.help:
        _print_general_help()
        return

    if args.command == "help":
        if args.subcmd:
            if args.subcmd not in _HELP_COMMANDS:
                console.print(f"  [red]Unknown command:[/red] {args.subcmd}")
                console.print(
                    "  Run [bold cyan]endpoint help[/bold cyan] for a list of available commands."
                )
                return
            _print_command_help(args.subcmd)
            return
        _print_general_help()
        return

    runner = COMMANDS.get(args.command)
    if runner:
        import importlib

        mod = importlib.import_module("endpoint.commands")
        getattr(mod, runner)(vars(args))
        return

    _print_general_help()


if __name__ == "__main__":
    main()
