"""Command-line interface: ``python -m reface.data {status,fetch,verify} [KEY ...]``."""

from __future__ import annotations

import argparse
import sys

from .catalogue import FILES, ChecksumError, MissingDataError, fetch, status, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reface.data", description=__doc__)
    parser.add_argument("command", choices=["status", "fetch", "verify"])
    parser.add_argument("keys", nargs="*", help=f"data files (default: all) from {sorted(FILES)}")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)

    if args.command == "status":
        for row in status():
            print(f"{row['key']:<18} {row['status']:<18} {row['source']:<7} {row['file']}")
        return 0

    keys = args.keys or list(FILES)
    failures = 0
    for key in keys:
        try:
            path = fetch(key, force=args.force) if args.command == "fetch" else verify(key)
            print(f"{key}: ok ({path})")
        except (MissingDataError, ChecksumError) as error:
            failures += 1
            print(f"{key}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
