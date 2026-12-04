"""Unified CLI entrypoint for `radiance-quantbench`."""

from __future__ import annotations

import sys
from typing import List, Optional

from . import compare, runner


def main(argv: Optional[List[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "compare":
        compare.main(args[1:])
        return
    if args and args[0] == "run":
        runner.main(args[1:])
        return
    runner.main(args)


if __name__ == "__main__":
    main()
