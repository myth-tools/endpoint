#!/usr/bin/env python3
"""
Endpoint Cloudflare Worker Deployment Script

Deploys the proxy-worker.js to Cloudflare Workers with KV namespace binding
and route configuration using Wrangler (v4).

Usage:
  python deploy.py                  # Interactive mode (prompts for missing values)
  python deploy.py --domain api.endpoint.dpdns.org   # With target domain
  python deploy.py --domain api.endpoint.dpdns.org --zone-id abc123   # With zone ID
  python deploy.py --no-route       # Deploy without setting up a route
  python deploy.py --list-kv        # List existing KV namespaces
  python deploy.py --destroy        # Remove the Worker and KV namespace
  python deploy.py --status         # Show deployment status
  python deploy.py --tail           # Stream real-time Worker logs

Environment variables (alternative to flags):
  CLOUDFLARE_DOMAIN     — The domain to route through (e.g. api.endpoint.dpdns.org)
  CLOUDFLARE_ZONE_ID    — Cloudflare zone ID for the domain
  CLOUDFLARE_API_TOKEN  — Cloudflare API token (optional — auto-extracted from wrangler)
  WORKER_NAME           — Worker name (default: endpoint-proxy)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, NoReturn

SCRIPT_DIR = Path(__file__).resolve().parent
WORKER_JS = SCRIPT_DIR / "proxy-worker.js"
WRANGLER_TOML = SCRIPT_DIR / "wrangler.toml"
DEFAULT_WORKER_NAME = "endpoint-proxy"
KV_NAMESPACE_TITLE = "ENDPOINT_PROXY_TUNNEL_MAP"
KV_BINDING_NAME = "TUNNEL_MAP"


# ─── Console ─────────────────────────────────────────────────────────


class Style:
    BOLD = "\033[1m"
    GREEN = "\033[32m"
    CYAN = "\033[36m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    DIM = "\033[2m"
    RESET = "\033[0m"
    CLEAR_LINE = "\033[2K\r"


def ok(msg: str) -> None:
    print(f"  {Style.GREEN}\u2713{Style.RESET} {msg}")


def info(msg: str) -> None:
    print(f"  {Style.CYAN}\u25c6{Style.RESET} {msg}")


def warn(msg: str) -> None:
    print(f"  {Style.YELLOW}\u26a0{Style.RESET} {msg}", file=sys.stderr)


def err(msg: str) -> NoReturn:
    print(f"  {Style.RED}\u2717{Style.RESET} {msg}", file=sys.stderr)
    sys.exit(1)


def dim(msg: str) -> None:
    print(f"  {Style.DIM}{msg}{Style.RESET}")


def header(msg: str) -> None:
    print(
        f"\n{Style.BOLD}{Style.CYAN}\u2501\u2501\u2501 {msg} \u2501\u2501\u2501{Style.RESET}"
    )


def section(msg: str) -> None:
    print(f"\n  {Style.BOLD}{msg}{Style.RESET}")


# ─── Shell ────────────────────────────────────────────────────────────


def run_wrangler(
    args: list[str], capture: bool = False, timeout: int = 60
) -> subprocess.CompletedProcess[str]:
    cmd = ["wrangler", *args]
    dim(f"  $ wrangler {' '.join(args)}")
    # Strip CLOUDFLARE_API_TOKEN from the subprocess env so wrangler uses its
    # config-based OAuth token (which has all Workers/KV perms) rather than a
    # narrow-scoped env var token that may lack KV read permissions.
    env = os.environ.copy()
    env.pop("CLOUDFLARE_API_TOKEN", None)
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
        if result.returncode != 0 and not capture:
            print(f"    {Style.RED}exit code {result.returncode}{Style.RESET}")
            if result.stderr:
                for line in result.stderr.strip().splitlines()[-5:]:
                    print(f"    {Style.DIM}{line}{Style.RESET}")
        return result
    except FileNotFoundError:
        err("wrangler not found. Install: npm install -g wrangler")
    except subprocess.TimeoutExpired:
        err(f"Command timed out after {timeout}s: wrangler {' '.join(args)}")


def check_wrangler() -> str:
    result = run_wrangler(["--version"], capture=True)
    if result.returncode != 0:
        err(
            "wrangler not found or not working.\n"
            "  Install: npm install -g wrangler\n"
            "  Then:    wrangler login"
        )
    version = result.stdout.strip()
    ok(f"Wrangler {version}")
    return version


def check_auth() -> None:
    result = run_wrangler(["whoami"], capture=True)
    if result.returncode != 0:
        err("Not authenticated with Cloudflare.\n  Run: wrangler login")
    try:
        email_match = re.search(r"Email:\s*(\S+)", result.stdout)
        if email_match:
            ok(f"Authenticated as {email_match.group(1)}")
    except Exception:
        ok("Authenticated with Cloudflare")


def _get_wrangler_token() -> str | None:
    """Extract Cloudflare OAuth token from wrangler's local config.

    Searches known wrangler config file locations so users who have
    run 'wrangler login' don't need a separate CLOUDFLARE_API_TOKEN.

    Wrangler's config is TOML *without* section headers (no [wrangler]),
    so we use regex instead of ConfigParser.
    """
    candidates = [
        Path.home() / ".config" / ".wrangler" / "config" / "default.toml",
        Path.home() / ".wrangler" / "config" / "default.toml",
    ]
    ep = os.environ.get("XDG_CONFIG_HOME", "")
    if ep:
        candidates.insert(0, Path(ep) / ".wrangler" / "config" / "default.toml")

    for path in candidates:
        if path.exists():
            try:
                raw = path.read_text(encoding="utf-8")
                m = re.search(
                    r'oauth_token\s*=\s*"([^"]+)"',
                    raw,
                )
                if m:
                    token = m.group(1).strip()
                    if token:
                        return token
            except Exception:
                continue
    return None


def check_worker_js() -> None:
    if not WORKER_JS.exists():
        err(
            f"Missing: {WORKER_JS}\n  Run the build step first or ensure proxy-worker.js exists."
        )
    size = WORKER_JS.stat().st_size
    if size == 0:
        err(f"Empty file: {WORKER_JS}")
    ok(f"Worker script: {WORKER_JS.name} ({size / 1024:.1f} KB)")


# ─── KV Namespace ─────────────────────────────────────────────────────


def list_kv_namespaces() -> list[dict[str, str]]:
    result = run_wrangler(["kv", "namespace", "list"], capture=True)
    if result.returncode != 0:
        err("Failed to list KV namespaces. Check authentication.")
    # wrangler v4.95+ may output human text; try --format json as fallback
    for source in (result.stdout, result.stderr):
        if not source:
            continue
        try:
            return json.loads(source) if source.strip() else []
        except json.JSONDecodeError:
            continue
    return []


def find_kv_namespace_id(title: str | None = None) -> str | None:
    namespaces = list_kv_namespaces()
    target = title or KV_NAMESPACE_TITLE
    for ns in namespaces:
        if ns.get("title") == target:
            return ns.get("id")
    return None


def find_or_create_kv_namespace(title: str = KV_NAMESPACE_TITLE) -> str:
    existing_id = find_kv_namespace_id(title)
    if existing_id:
        ok(f"KV namespace '{title}' exists (ID: {existing_id[:8]}...)")
        return existing_id

    section("Creating KV namespace...")
    result = run_wrangler(["kv", "namespace", "create", title], capture=True)
    if result.returncode != 0:
        err(f"Failed to create KV namespace '{title}'.\n  {result.stderr.strip()}")

    # Wrangler v4.95+ outputs human-readable text with embedded JSON:
    #   "id": "abc123def456..."
    # The output may be on stdout or stderr depending on version.
    ns_id: str | None = None
    output = result.stdout or result.stderr or ""
    try:
        data: Any = json.loads(output)
        ns_id = str(data.get("result", {}).get("id", "") or data.get("id", "")) or None
    except json.JSONDecodeError:
        pass

    if not ns_id:
        m = re.search(
            r'id["\s]*:[\s"]*([a-f0-9-]+)',
            output,
            re.IGNORECASE,
        )
        ns_id = str(m.group(1)) if m else None

    if not ns_id:
        err(f"Could not extract KV namespace ID from output:\n{result.stdout}")

    ok(f"KV namespace '{title}' created (ID: {ns_id[:8]}...)")
    return ns_id


def destroy_kv_namespace(title: str = KV_NAMESPACE_TITLE) -> None:
    ns_id = find_kv_namespace_id(title)
    if not ns_id:
        warn(f"KV namespace '{title}' not found. Nothing to delete.")
        return
    section(f"Deleting KV namespace '{title}'...")
    result = run_wrangler(["kv", "namespace", "delete", "--namespace-id", ns_id])
    if result.returncode == 0:
        ok(f"Deleted KV namespace '{title}'")
    else:
        warn(f"Failed to delete KV namespace: {result.stderr.strip()}")


# ─── Wrangler Config ──────────────────────────────────────────────────


def generate_wrangler_toml(
    worker_name: str,
    kv_namespace_id: str,
    domain: str = "",
    zone_id: str = "",
) -> str:
    lines: list[str] = [
        f'name = "{worker_name}"',
        f'main = "{WORKER_JS.name}"',
        'compatibility_date = "2026-05-01"',
        'compatibility_flags = ["nodejs_compat"]',
        "workers_dev = true",
        "",
        "# ─── KV Namespace Bindings ───────────────────────────────────────",
        "# Auto-created by deploy.py. To recreate:",
        '#   wrangler kv namespace create "' + KV_NAMESPACE_TITLE + '"',
        "kv_namespaces = [",
        f'  {{ binding = "{KV_BINDING_NAME}", id = "{kv_namespace_id}" }}',
        "]",
    ]

    if domain:
        lines.extend(
            [
                "",
                "# ─── Routes ────────────────────────────────────────────────────",
                f"# Traffic to {domain} is routed to this Worker.",
                "routes = [",
            ]
        )
        if zone_id:
            lines.append(f'  {{ pattern = "{domain}/*", zone_id = "{zone_id}" }}')
        else:
            # Wrangler v4.95+: routes without zone_id must be plain strings
            lines.append(f'  "{domain}/*"')
        lines.append("]")

    lines.extend(
        [
            "",
            "# ─── Observability / Logging ───────────────────────────────────",
            "# Enables live tail, logpush, and Workers observability dashboard.",
            "# head_sampling_rate: 1 = log all requests (may incur costs at scale).",
            "# For high-traffic deployments, reduce to 0.1 (10% sample).",
            "[observability]",
            "enabled = true",
            "head_sampling_rate = 1",
            "",
            "# ─── Deployment Commands (for reference) ──────────────────────",
            "# Deploy:  wrangler deploy",
            "# Remove:  wrangler delete",
            "# KV:      wrangler kv namespace list",
            "# Logs:    wrangler tail",
            "# Observability dashboard: https://dash.cloudflare.com/?to=/:account/workers/observability",
        ]
    )

    return "\n".join(lines) + "\n"


def write_wrangler_toml(content: str) -> None:
    WRANGLER_TOML.write_text(content, encoding="utf-8")
    ok(f"Config written: {WRANGLER_TOML}")


# ─── Route Helpers ────────────────────────────────────────────────────


def get_zone_id_from_wrangler() -> str | None:
    if WRANGLER_TOML.exists():
        content = WRANGLER_TOML.read_text()
        m = re.search(r'zone_id\s*=\s*"([^"]+)"', content)
        if m:
            return m.group(1)
    return None


def _extract_apex(domain: str) -> str:
    """Extract the apex (registered) domain from a subdomain.

    e.g. 'api.endpoint.dpdns.org' -> 'endpoint.dpdns.org'
    """
    parts = domain.strip().split(".")
    if len(parts) <= 2:
        return domain
    return ".".join(parts[-2:])


def resolve_zone_id(domain: str, api_token: str | None = None) -> str | None:
    import ssl
    import urllib.parse as urllib_parse
    import urllib.request as urllib_request

    token = _resolve_api_token(api_token)
    if not token:
        warn("Could not obtain API token. Route will be deployed without zone_id.")
        warn("  Run: wrangler login (then retry)")
        return None

    # Build zone-name candidates from most-specific to least:
    #   api.endpoint.dpdns.org → endpoint.dpdns.org → dpdns.org
    # Cloudflare allows zones at both apex AND subdomain level.
    parts = domain.strip().split(".")
    candidates: list[str] = []
    for i in range(len(parts) - 1):
        candidates.append(".".join(parts[i:]))
    if not candidates:
        candidates = [domain]

    section(f"Resolving zone ID for '{domain}'...")
    ctx = ssl.create_default_context()
    for name in candidates:
        try:
            req = urllib_request.Request(
                f"https://api.cloudflare.com/client/v4/zones?name={urllib_parse.quote(name)}",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            with urllib_request.urlopen(req, timeout=15, context=ctx) as resp:
                data: Any = json.loads(resp.read().decode())
                if data.get("success") and data.get("result"):
                    zone_id: str = str(data["result"][0]["id"])
                    ok(f"Resolved zone ID: {zone_id[:8]}... (matched: {name})")
                    return zone_id
        except Exception:
            continue

    warn(
        f"Zone not found for '{domain}' or any parent. Ensure it is on Cloudflare DNS."
    )
    return None


def _resolve_api_token(api_token: str | None = None) -> str:
    """Resolve Cloudflare API token from parameter → env var → wrangler config."""
    if api_token:
        return api_token
    env_token = os.environ.get("CLOUDFLARE_API_TOKEN", "")
    if env_token:
        return env_token
    wrangler_token = _get_wrangler_token()
    if wrangler_token:
        dim("  Using OAuth token from wrangler config")
        return wrangler_token
    return ""


def _subdomain_name(domain: str) -> str:
    """Extract the subdomain label from a full domain.

    e.g. 'api.endpoint.dpdns.org' -> 'api'
         'endpoint.dpdns.org' -> ''
    """
    parts = domain.strip().split(".")
    if len(parts) <= 2:
        return ""
    return parts[0]


def create_dns_record(
    zone_id: str, domain: str, worker_url: str, api_token: str | None = None
) -> bool:
    """Create a CNAME record for the subdomain pointing to the Worker's workers.dev URL.

    Returns True if record already exists or was created successfully.
    """
    import ssl
    import urllib.parse as urllib_parse
    import urllib.request as urllib_request

    token = _resolve_api_token(api_token)
    if not token:
        warn("No API token — cannot create DNS record automatically.")
        return False

    worker_host = urllib_parse.urlparse(worker_url).hostname if worker_url else None
    if not worker_host:
        warn("No worker URL available — cannot create DNS record.")
        return False

    sub = _subdomain_name(domain)
    if not sub:
        dim("  Domain is apex — no subdomain record needed.")
        return True

    section(
        f"DNS: ensuring CNAME {sub}.{'.'.join(domain.split('.')[1:])} -> {worker_host}..."
    )

    ctx = ssl.create_default_context()
    created = False

    # Check if record already exists
    try:
        check_req = urllib_request.Request(
            f"https://api.cloudflare.com/client/v4/zones/{zone_id}/dns_records?type=CNAME&name={urllib_parse.quote(domain)}",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urllib_request.urlopen(check_req, timeout=15, context=ctx) as resp:
            existing: Any = json.loads(resp.read().decode())
            if existing.get("success") and existing.get("result"):
                ok(f"CNAME record for {domain} already exists.")
                return True
    except Exception:
        pass

    # Create the CNAME record
    payload = json.dumps(
        {
            "type": "CNAME",
            "name": sub,
            "content": worker_host,
            "ttl": 120,
            "proxied": True,
        }
    ).encode()

    try:
        create_req = urllib_request.Request(
            f"https://api.cloudflare.com/client/v4/zones/{zone_id}/dns_records",
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib_request.urlopen(create_req, timeout=15, context=ctx) as resp:
            result: Any = json.loads(resp.read().decode())
            if result.get("success"):
                ok(f"CNAME {domain} -> {worker_host} created.")
                created = True
            else:
                errors = result.get("errors", [])
                if errors and any(e.get("code") in (10000, 9106, 9109) for e in errors):
                    warn(
                        "DNS record not created: wrangler OAuth token lacks DNS zone permissions.\n"
                        "  Options:\n"
                        "  1. Set CLOUDFLARE_API_TOKEN=<token with DNS:Edit>\n"
                        "  2. Create CNAME manually: Cloudflare Dashboard → DNS → Records\n"
                        f"     Type: CNAME, Name: {_subdomain_name(domain)}, Target: {worker_host}"
                    )
                else:
                    warn(f"DNS record creation failed: {errors or 'unknown'}")
    except urllib_request.HTTPError as e:
        if e.code == 403:
            warn(
                "DNS record not created: wrangler OAuth token lacks DNS zone permissions (403).\n"
                "  Options:\n"
                "  1. Set CLOUDFLARE_API_TOKEN=<token with DNS:Edit> and re-run\n"
                "  2. Create CNAME manually: Cloudflare Dashboard → DNS → Records\n"
                f"     Type: CNAME, Name: {_subdomain_name(domain)}, Target: {worker_host}"
            )
        else:
            warn(f"Could not create DNS record: HTTP {e.code}")
    except Exception as e:
        warn(f"Could not create DNS record: {e}")

    return created


# ─── Deploy ───────────────────────────────────────────────────────────


def _discover_worker_url(worker_name: str = DEFAULT_WORKER_NAME) -> str | None:
    """Discover the workers.dev URL for a deployed worker via Cloudflare API.

    Wrangler v4.95+ doesn't print the workers.dev URL in deploy output when
    custom routes are configured. This function queries the Cloudflare API
    to construct the full URL from the account's workers.dev subdomain.
    """
    # Must use the wrangler OAuth token (not CLOUDFLARE_API_TOKEN) because
    # the Workers Subdomain API requires Account:Workers:Edit permission
    # which the DNS-only token lacks.
    token = _get_wrangler_token()
    if not token:
        dim("  _discover_worker_url: no wrangler OAuth token available")
        return None

    dim("  Using OAuth token from wrangler config")

    # Get account ID from wrangler whoami
    result = run_wrangler(["whoami"], capture=True)
    if result.returncode != 0:
        dim("  _discover_worker_url: whoami failed")
        return None

    account_id = None
    for line in (result.stdout or "").splitlines():
        # Wrangler v4.95+ uses table format with │ separators
        # where Account ID is a 32-char hex value in the second column.
        if "│" in line:
            parts = [p.strip() for p in line.split("│")]
            for part in parts:
                if re.match(r"^[a-f0-9]{32}$", part, re.IGNORECASE):
                    account_id = part
                    break
        if account_id:
            break

    if not account_id:
        # Fallback: old format "Account ID: <id>"
        for line in (result.stdout or "").splitlines():
            m = re.search(r"Account ID:\s*(\S+)", line)
            if m:
                account_id = m.group(1)
                break

    if not account_id:
        dim("  _discover_worker_url: Account ID not found in whoami output")
        for line in (result.stdout or "").splitlines():
            dim(f"    whoami line: {line.strip()}")
        return None

    # Query the workers subdomain for this account
    import json as _json
    import ssl as _ssl
    import urllib.request as _ur

    try:
        ctx = _ssl.create_default_context()
        req = _ur.Request(
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/workers/subdomain",
            headers={"Authorization": f"Bearer {token}"},
        )
        with _ur.urlopen(req, timeout=10, context=ctx) as resp:
            data: Any = _json.loads(resp.read().decode())
            if data.get("success"):
                subdomain: str = str(data["result"]["subdomain"])
                return f"https://{worker_name}.{subdomain}.workers.dev"
            else:
                dim(
                    f"  _discover_worker_url: API error: {data.get('errors', 'unknown')}"
                )
    except Exception as e:
        dim(f"  _discover_worker_url: API call failed: {e}")

    return None


def deploy_worker(worker_name: str = DEFAULT_WORKER_NAME) -> str | None:
    section("Deploying Worker...")
    # wrangler.toml already has name + main — just deploy with explicit config path
    result = run_wrangler(["deploy", "--config", str(WRANGLER_TOML)], timeout=120)

    if result.returncode != 0:
        warn(f"Worker deployment returned code {result.returncode}")
        if result.stderr:
            for line in result.stderr.strip().splitlines()[-5:]:
                print(f"    {Style.DIM}{line}{Style.RESET}")
        return None

    url = None
    # run_wrangler with capture=False means stdout goes straight to terminal
    # and result.stdout is empty. Deploy output is on stderr in wrangler v4.
    for source in (result.stderr or "", result.stdout or ""):
        for line in source.splitlines():
            m = re.search(r"(https://[^\s]+(?:workers\.dev|pages\.dev))", line)
            if m:
                url = m.group(1)
                break

    if not url:
        # Wrangler v4.95+ may not print the workers.dev URL when custom
        # routes are configured. Query the Cloudflare API to discover it.
        url = _discover_worker_url(worker_name)

    if url:
        ok(f"Deployed to {url}")
    else:
        ok("Worker deployed.")

    return url


def destroy_worker(worker_name: str) -> None:
    section(f"Deleting Worker '{worker_name}'...")
    result = run_wrangler(["delete", "--name", worker_name])
    if result.returncode == 0:
        ok(f"Worker '{worker_name}' deleted.")
    else:
        warn(f"Failed to delete Worker: {result.stderr.strip()}")


def _http_get_json(url: str, timeout: int = 15) -> dict[str, Any] | None:
    import ssl
    import urllib.error as urllib_error
    import urllib.request as urllib_request

    try:
        ctx = ssl.create_default_context()
        req = urllib_request.Request(
            url,
            headers={"User-Agent": "Endpoint-Deploy/1.0"},
        )
        with urllib_request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data: Any = json.loads(resp.read().decode())
            return dict(data) if isinstance(data, dict) else None
    except urllib_error.HTTPError as e:
        dim(f"  Health check HTTP {e.code}: {e.reason}")
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
            if body:
                dim(f"  Response: {body}")
        except Exception:
            pass
    except urllib_error.URLError as e:
        dim(f"  Health check URL error: {e.reason}")
    except Exception as e:
        dim(f"  Health check error: {e}")
    return None


def validate_deployment(worker_url: str | None) -> bool:
    if not worker_url:
        return False
    section("Validating deployment...")
    data = _http_get_json(f"{worker_url}/__health")
    if data is None:
        warn("Health check failed — worker unreachable.")
        return False
    if data.get("status") == "ok":
        kv_bound = data.get("kv_bound", False)
        ok("Health check passed")
        dim(f"  KV bound: {kv_bound}")
        dim(f"  Rate limit: {data.get('rate_limit', {})}")
        return True
    warn(f"Health check returned unexpected status: {data}")
    return False


def show_status(worker_name: str) -> None:
    header("DEPLOYMENT STATUS")
    check_worker_js()

    # Check wrangler config
    if WRANGLER_TOML.exists():
        ok(f"wrangler.toml exists ({WRANGLER_TOML.stat().st_size} bytes)")
    else:
        warn("No wrangler.toml — run deploy first")

    # Check KV namespace
    ns_id = find_kv_namespace_id()
    if ns_id:
        ok(f"KV namespace '{KV_NAMESPACE_TITLE}' exists (ID: {ns_id[:8]}...)")
    else:
        warn(f"KV namespace '{KV_NAMESPACE_TITLE}' not found")

    # Try to check deployed Worker
    section("Checking deployed Worker...")
    result = run_wrangler(["list"], capture=True)
    if result.returncode == 0:
        try:
            workers: list[dict[str, Any]] = json.loads(result.stdout)
            found = [w for w in workers if w.get("name") == worker_name]
            if found:
                w = found[0]
                ok(f"Worker '{worker_name}' deployed")
                dim(f"  Created: {w.get('created_on', '?')}")
                dim(f"  Modified: {w.get('modified_on', '?')}")
            else:
                warn(f"Worker '{worker_name}' not deployed")
        except json.JSONDecodeError:
            pass


# ─── Interactive ──────────────────────────────────────────────────────


def _read_worker_name_from_toml() -> str:
    """Read worker name from existing wrangler.toml, if present."""
    if not WRANGLER_TOML.exists():
        return ""
    try:
        raw = WRANGLER_TOML.read_text(encoding="utf-8")
        m = re.search(r'^\s*name\s*=\s*"([^"]+)"', raw, re.MULTILINE)
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    return ""


def _read_domain_from_yaml() -> str:
    """Read proxy domain from endpoint-config.yaml, if present."""
    yaml_path = SCRIPT_DIR.parent / "endpoint-config.yaml"
    if not yaml_path.exists():
        return ""
    try:
        raw = yaml_path.read_text(encoding="utf-8")
        # Simple YAML scan (avoid importing yaml just for this)
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("domain:"):
                val = stripped.split(":", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    except Exception:
        pass
    return ""


def prompt(question: str, default: str = "", secret: bool = False) -> str:
    import getpass

    suffix = f" [{default}]" if default else ""
    if secret:
        val = getpass.getpass(f"  {question}{suffix}: ").strip()
    else:
        val = input(f"  {question}{suffix}: ").strip()
    return val or default


def interactive_setup() -> dict[str, Any]:
    header("INTERACTIVE SETUP")
    dim("Press Enter to accept defaults in [brackets].")

    toml_name = _read_worker_name_from_toml()
    yaml_domain = _read_domain_from_yaml()

    print()
    worker_name = prompt("Worker name", toml_name or DEFAULT_WORKER_NAME)
    domain = prompt(
        "Domain to route through (e.g. api.endpoint.dpdns.org)", yaml_domain
    )
    if domain:
        zone_id = prompt("Zone ID (optional — auto-resolve if API token is set)", "")
    else:
        zone_id = ""

    return {
        "worker_name": worker_name,
        "domain": domain,
        "zone_id": zone_id,
        "api_token": "",
    }


# ─── Main ─────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python deploy.py",
        description="Deploy Endpoint Cloudflare Worker proxy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python deploy.py                         # Interactive
              python deploy.py --domain api.endpoint.dpdns.org  # Automated
              python deploy.py --list-kv               # List KV namespaces
              python deploy.py --status                # Show status
              python deploy.py --destroy               # Remove everything
        """),
    )

    parser.add_argument("--domain", default="", help="Domain to route through")
    parser.add_argument("--zone-id", default="", help="Cloudflare zone ID")
    parser.add_argument(
        "--worker-name",
        default=DEFAULT_WORKER_NAME,
        help=f"Worker name (default: {DEFAULT_WORKER_NAME})",
    )
    parser.add_argument("--no-route", action="store_true", help="Deploy without route")
    parser.add_argument(
        "--no-validate", action="store_true", help="Skip post-deploy validation"
    )
    parser.add_argument(
        "--list-kv", action="store_true", help="List KV namespaces and exit"
    )
    parser.add_argument(
        "--destroy", action="store_true", help="Remove Worker + KV namespace"
    )
    parser.add_argument("--status", action="store_true", help="Show deployment status")
    parser.add_argument(
        "--tail", action="store_true", help="Stream real-time Worker logs"
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="Skip confirmation prompts"
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    header("Endpoint Proxy — Cloudflare Deploy")

    # ── Special commands (run before full pre-checks) ──────────────
    if args.list_kv:
        check_wrangler()
        header("KV NAMESPACES")
        namespaces = list_kv_namespaces()
        if namespaces:
            for ns in namespaces:
                print(
                    f"  {Style.CYAN}\u2022{Style.RESET} {ns.get('title', '?')}  {Style.DIM}(ID: {ns.get('id', '?')[:12]}...){Style.RESET}"
                )
        else:
            dim("No KV namespaces found.")
        return

    if args.status:
        check_wrangler()
        show_status(args.worker_name)
        return

    if args.tail:
        check_wrangler()
        section(f"Tailing Worker '{args.worker_name}' logs...")
        dim("Press Ctrl+C to stop.")
        print()
        result = run_wrangler(["tail", "--name", args.worker_name], timeout=0)
        if result.returncode != 0:
            warn(f"Tail failed: {result.stderr.strip()}")
        return

    if args.destroy:
        check_wrangler()
        if not args.force:
            print()
            warn(
                f"This will delete the Worker '{args.worker_name}' and the '{KV_NAMESPACE_TITLE}' KV namespace."
            )
            try:
                response = input("  Continue? [y/N] ").strip().lower()
                if response != "y":
                    dim("Aborted.")
                    return
            except EOFError:
                print()
                dim("Aborted.")
                return
            except KeyboardInterrupt:
                raise
        destroy_worker(args.worker_name)
        destroy_kv_namespace()
        return

    # ── Resolve config ─────────────────────────────────────────────
    domain = args.domain or os.environ.get("CLOUDFLARE_DOMAIN", "")
    zone_id = args.zone_id or os.environ.get("CLOUDFLARE_ZONE_ID", "")
    worker_name = args.worker_name

    # Auto-resolve from existing config files before falling back to interactive
    if not domain:
        domain = _read_domain_from_yaml()
    if not worker_name:
        worker_name = _read_worker_name_from_toml()

    if not domain or not worker_name:
        config = interactive_setup()
        worker_name = config["worker_name"] or worker_name
        domain = config["domain"] or domain
        zone_id = config["zone_id"]

    do_route = bool(domain) and not args.no_route

    if not worker_name:
        worker_name = DEFAULT_WORKER_NAME

    # ── Authenticate ───────────────────────────────────────────────
    check_auth()
    check_worker_js()

    # ── KV Namespace ───────────────────────────────────────────────
    kv_id = find_or_create_kv_namespace()

    # ── Resolve zone ID ────────────────────────────────────────────
    if do_route and not zone_id:
        zone_id = resolve_zone_id(domain) or ""

    # ── Generate wrangler.toml ──────────────────────────────────────
    toml_content = generate_wrangler_toml(
        worker_name=worker_name,
        kv_namespace_id=kv_id,
        domain=domain if do_route else "",
        zone_id=zone_id,
    )
    write_wrangler_toml(toml_content)

    # ── Deploy ─────────────────────────────────────────────────────
    worker_url = deploy_worker(worker_name)
    if not worker_url:
        warn("Worker deployed but URL not detected from output.")
        if domain:
            # Use the custom domain URL as fallback (workers.dev exists but we
            # couldn't discover the subdomain).
            worker_url = f"https://{domain}"
            dim(f"  Using domain URL: {worker_url}")
        print()
        dim("  Check deployment: wrangler list")
        dim("  Check status:     python deploy.py --status")

    # ── DNS Record ────────────────────────────────────────────────
    if do_route and worker_url and zone_id:
        create_dns_record(zone_id, domain, worker_url)

    # ── Validate ───────────────────────────────────────────────────
    if worker_url and not args.no_validate:
        valid = validate_deployment(worker_url)
        if valid:
            print()
            ok("Deployment complete and validated.")
        else:
            print()
            warn("Deployment completed but validation failed.")
            warn("Check the health endpoint manually or run: python deploy.py --status")
    else:
        print()
        ok("Deployment complete.")

    # ── Summary ─────────────────────────────────────────────────────
    print()
    section("SUMMARY")
    dim(f"  Worker:           {worker_name}")
    dim(f"  KV namespace:     {KV_NAMESPACE_TITLE} ({kv_id[:8]}...)")
    if domain:
        dim(f"  Domain:           {domain}")
    else:
        dim(f"  Workers URL:      https://{worker_name}.workers.dev  (default)")
    print()
    dim("  Configuration:    wrangler.toml")
    dim("  Worker script:    proxy-worker.js")
    print()
    info("To test:  curl https://<worker-url>/__health")
    if domain:
        info("Register: curl -X POST https://{domain}/__register \\")
        info("             -H 'Authorization: Bearer <api-key>' \\")
        info(
            '             -d \'{"tunnel_url":"https://your-tunnel.trycloudflare.com"}\''
        )


if __name__ == "__main__":
    main()
