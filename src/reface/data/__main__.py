"""Command-line interface: ``python -m reface.data {status,fetch,verify} [KEY ...]``."""

from __future__ import annotations

import argparse
import sys

from .catalogue import (
    FILES,
    GROUPS,
    ChecksumError,
    MissingDataError,
    fetch,
    resolve_keys,
    status,
    verify,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reface.data", description=__doc__)
    parser.add_argument("command", choices=["status", "fetch", "verify"])
    parser.add_argument(
        "keys",
        nargs="*",
        help=(
            f"data files from {sorted(FILES)} or groups from {sorted(GROUPS)} "
            "(default: all files; fetch and verify skip optional files unless named)"
        ),
    )
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)

    keys = resolve_keys(args.keys)
    unknown = [key for key in keys if key not in FILES]
    for key in unknown:
        print(f"{key}: unknown data file or group", file=sys.stderr)
    if args.command == "status":
        for row in status([key for key in keys if key in FILES] if args.keys else None):
            print(f"{row['key']:<20} {row['status']:<29} {row['file']}")
        return 1 if unknown else 0

    failures = len(unknown)
    for key in keys:
        if key not in FILES:
            continue
        try:
            path = fetch(key, force=args.force) if args.command == "fetch" else verify(key)
            print(f"{key}: ok ({path})")
        except (MissingDataError, ChecksumError) as error:
            failures += 1
            print(f"{key}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
