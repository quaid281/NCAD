#!/usr/bin/env python3
"""Entrypoint to build/render Episode 1: First-Principles Causal Dilated TCN Explainer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tcn_explainer import build_tcn_explainer_scene


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build Episode 1 TCN first-principles animation.")
    parser.add_argument(
        "--blend",
        default=str(ROOT / "reports" / "animations" / "ep1_causal_tcn_explainer.blend"),
        help="Output .blend path",
    )
    parser.add_argument(
        "--mp4",
        default=str(ROOT / "reports" / "animations" / "ep1_causal_tcn_explainer.mp4"),
        help="Output .mp4 path",
    )
    parser.add_argument("--render", action="store_true", help="Render full 1080p MP4")
    parser.add_argument("--frames", type=int, default=840, help="Total frames (30 fps)")
    args = parser.parse_args(argv)

    summary = build_tcn_explainer_scene(
        save_blend_path=args.blend,
        mp4_path=args.mp4,
        render_anim=args.render,
        frame_end=args.frames,
    )
    print("EP1_TCN_BUILT:", summary)


if __name__ == "__main__":
    main()
