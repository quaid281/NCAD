#!/usr/bin/env python3
"""Blender 5.3 CLI driver for the 8-Stage Sequential NeuralBTSP Walkthrough.

Usage:
  blender --background --python scripts/build_neural_btsp_walkthrough.py -- --preview-dir <dir>
  blender --background --python scripts/build_neural_btsp_walkthrough.py -- --render
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.neural_btsp_blender.build_walkthrough import build_walkthrough_scene


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build 8-stage sequential NeuralBTSP walkthrough.")
    parser.add_argument("--npz", type=Path, default=ROOT / "reports" / "animations" / "smap_f3_exact_trace.npz")
    parser.add_argument(
        "--blend", type=Path, default=ROOT / "reports" / "animations" / "neural_btsp_smap25_walkthrough.blend"
    )
    parser.add_argument(
        "--mp4", type=Path, default=ROOT / "reports" / "animations" / "neural_btsp_smap25_walkthrough.mp4"
    )
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    info = build_walkthrough_scene(
        npz_path=args.npz,
        blend_out=args.blend,
        mp4_out=args.mp4 if args.render else None,
        preview_dir=args.preview_dir,
    )
    print(f"WALKTHROUGH_BUILT: {info}", flush=True)


if __name__ == "__main__":
    main()
