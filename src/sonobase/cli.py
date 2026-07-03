"""Command-line interface for sonobase.

Subcommands are added incrementally; ``info`` prints the package version and the
default configuration as JSON. The parser is split out from :func:`main` so it
can be unit-tested directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from sonobase.config import Config
from sonobase.version import __version__


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {"version": __version__, "config": Config().to_dict()}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonobase",
        description="Self-supervised audio representation learning toolkit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"sonobase {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="print version and default configuration")
    p_info.set_defaults(func=_cmd_info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 1
    return int(func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
