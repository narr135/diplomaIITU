"""Verify pinned checkpoint hashes and exit non-zero on a required failure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.checkpoints import DEFAULT_LOCK, format_results, summary, verify_checkpoints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="check existence and size only (faster, less strict)",
    )
    args = parser.parse_args()

    results = verify_checkpoints(
        args.lock,
        root=args.root,
        cache_root=args.cache_root,
        verify_hash=not args.no_hash,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "summary": summary(results),
                    "checkpoints": [
                        {
                            "name": item.name,
                            "kind": item.kind,
                            "status": item.status,
                            "path": str(item.path),
                            "expected_sha256": item.expected_sha256,
                            "actual_sha256": item.actual_sha256,
                            "expected_size": item.expected_size,
                            "actual_size": item.actual_size,
                            "required": item.required,
                        }
                        for item in results
                    ],
                },
                indent=2,
            )
        )
    else:
        print(format_results(results))

    failed = any(item.required and item.status != "ok" for item in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
