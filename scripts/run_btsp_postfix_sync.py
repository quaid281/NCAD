#!/usr/bin/env python3
"""Post-bug-fix secondary experiment synchronization CLI facade (<= 800 LOC).

Delegates to modular submodules in ``scripts/btsp_postfix_sync/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.btsp_postfix_sync import (
    cmd_switching,
    cmd_table3c,
    cmd_table4_and_5c,
    cmd_table6,
    merge_table4_shards,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-bug-fix secondary experiment sync runner.")
    ap.add_argument("task", choices=("switching", "table3c", "table4", "merge_table4", "table6", "all"))
    ap.add_argument("--skip-first", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-tag", type=str, default="")
    ap.add_argument("--merge-tags", nargs="+", default=["init5", "s0", "s1", "s2"])
    args = ap.parse_args()

    if args.task == "switching":
        cmd_switching()
    elif args.task == "table3c":
        cmd_table3c()
    elif args.task == "table4":
        cmd_table4_and_5c(
            skip_first=args.skip_first,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            shard_tag=args.shard_tag,
        )
    elif args.task == "merge_table4":
        merge_table4_shards(args.merge_tags)
    elif args.task == "table6":
        cmd_table6()
    elif args.task == "all":
        cmd_switching()
        cmd_table3c()
        cmd_table4_and_5c()
        cmd_table6()


if __name__ == "__main__":
    main()
