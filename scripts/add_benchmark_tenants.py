"""
scripts/add_benchmark_tenants.py
================================
Creates the two tenants that benchmark traffic uses, so it never mixes with real tenants.

- "benchmark": the cache is off, so every answer is really written by an engine.
- "benchmark_cache": the cache is on. Only the scenario that measures the cache uses it.

Both are premium and have no token or spending limit, so a quota can never stop a benchmark. The
Grafana tenant dashboard hides every tenant whose ID starts with "benchmark".

What it changes: it adds the tenants (only a hash of each key) to both tenants.yaml files, and
writes the keys into .env, which git ignores. The keys are not shown on screen. Running it again
changes nothing. Restart the gateway afterwards, because it reads tenants only at startup.

Usage: python scripts/add_benchmark_tenants.py
Next file to read: scripts/run_open_loop_bench.py, which uses these keys.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import secrets
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# The gateway on this computer reads the first file, the gateway in Docker reads the second.
TENANT_FILES = (Path("tenants.yaml"), Path("deploy/gateway-config/tenants.yaml"))

# tenant ID -> (cache mode, name of the line in .env that holds its key)
BENCHMARK_TENANTS = {
    "benchmark": ("off", "LANDAUER_BENCH_API_KEY"),
    "benchmark_cache": ("isolated", "LANDAUER_BENCH_CACHE_API_KEY"),
}


def read_env_keys(env_file: Path) -> dict[str, str]:
    """Returns the NAME=value lines of an .env file. A missing file gives an empty result."""
    if not env_file.is_file():
        return {}
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator and not name.strip().startswith("#"):
            values[name.strip()] = value.strip()
    return values


def save_env_key(env_file: Path, name: str, value: str) -> None:
    """Sets one NAME=value line in the .env file and leaves all other lines as they are."""
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.is_file() else []
    other_lines = [line for line in lines if line.partition("=")[0].strip() != name]
    env_file.write_text("\n".join([*other_lines, f"{name}={value}"]) + "\n", encoding="utf-8")


def add_benchmark_tenants(root: Path) -> list[str]:
    """
    Adds whatever is missing and returns one line of text per tenant that says what was done.

    Raises ValueError if a tenants file already has the tenant with a different key than .env.
    Replacing the key by itself could lock out another computer that still uses the old one.
    """
    env_file = root / ".env"
    messages = []
    for tenant_id, (cache_mode, key_name) in BENCHMARK_TENANTS.items():
        key = read_env_keys(env_file).get(key_name, "")
        is_new_key = not key
        if is_new_key:
            key = secrets.token_urlsafe(32)
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()

        files_to_change = []
        for relative_path in TENANT_FILES:
            tenants = yaml.safe_load((root / relative_path).read_text(encoding="utf-8"))["tenants"]
            existing = [tenant for tenant in tenants if tenant["tenant_id"] == tenant_id]
            if not existing:
                files_to_change.append(root / relative_path)
            elif existing[0]["key_sha256"] != key_hash:
                raise ValueError(
                    f"{relative_path} already has tenant '{tenant_id}', but {key_name} in .env is "
                    "missing or different. Put the right key into .env, or remove the tenant "
                    "from both files to get a new key."
                )

        # The key is saved first. If writing a tenants file then fails, a second run repairs it.
        if is_new_key:
            save_env_key(env_file, key_name, key)
        # The quotes matter: YAML reads a bare off as "false", and the gateway would not start.
        entry = (
            f"  - tenant_id: {tenant_id}\n    tier: premium\n    cache_mode: \"{cache_mode}\"\n"
            f"    key_sha256: {key_hash}\n"
        )
        for path in files_to_change:
            # Added as text right below "tenants:", so the rest of the file stays untouched.
            text = path.read_text(encoding="utf-8")
            path.write_text(
                text.replace("tenants:\n", f"tenants:\n{entry}", 1), encoding="utf-8", newline="\n"
            )
        done = "added" if files_to_change else "already there"
        messages.append(f"{tenant_id}: {done} (cache {cache_mode}, key in .env as {key_name})")
    return messages


def main() -> int:
    """Runs the setup in this repository."""
    try:
        messages = add_benchmark_tenants(REPO_ROOT)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("\n".join(messages))
    print("Restart the gateway so that it knows the new tenants.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
