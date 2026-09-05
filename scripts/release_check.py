"""Checks to run before publishing: size, secrets, local paths and broken relative links.

    uv run python scripts/release_check.py

Looks only at files tracked by Git. Exits with status 1 and a list if anything is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
PATTERNS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "cloud access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "token": re.compile(r"\b(ghp|gho|github_pat|sk)[-_][A-Za-z0-9_]{20,}\b"),
    "assigned secret": re.compile(r"(?i)\b(api[_-]?key|secret|password)\s*[:=]\s*['\"][^'\"]{6,}"),
    "user directory path": re.compile(r"([A-Za-z]:\\Users\\|/home/[a-z]|/Users/[A-Za-z])"),
}
LINK = re.compile(r"\]\(([^)\s]+)\)")


def tracked(root: Path) -> list[Path]:
    output = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True
    ).stdout.decode()
    return [root / name for name in output.split("\0") if name]


def problems(root: Path) -> list[str]:
    found = []
    for path in tracked(root):
        name = path.relative_to(root).as_posix()
        if not path.exists():
            continue
        if path.stat().st_size > MAX_BYTES:
            found.append(f"{name}: larger than {MAX_BYTES} bytes")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            # The lockfile holds hashes and public URLs only; this file holds the patterns.
            if name not in ("uv.lock", "scripts/release_check.py") and pattern.search(text):
                found.append(f"{name}: possible {label}")
        if path.suffix == ".md":
            for target in LINK.findall(text):
                if "://" in target or target.startswith(("#", "mailto:")):
                    continue
                if not (path.parent / target.split("#")[0]).exists():
                    found.append(f"{name}: broken link {target}")
    return found


def main() -> int:
    found = problems(Path(__file__).resolve().parents[1])
    print("\n".join(found) if found else "release check: nothing found")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
