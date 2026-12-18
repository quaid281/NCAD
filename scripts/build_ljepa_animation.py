#!/usr/bin/env python3
"""Entrypoint to build (and optionally render) the 4-stage L-JEPA 3D architecture tour in Blender 5.3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ljepa_animation import build_ljepa_scene


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build L-JEPA 3D architecture animation in Blender 5.3.")
    parser.add_argument(
        "--blend",
        default=str(ROOT / "reports" / "animations" / "ljepa_architecture_tour.blend"),
        help="Output .blend path",
    )
    parser.add_argument(
        "--mp4",
        default=str(ROOT / "reports" / "animations" / "ljepa_architecture_tour.mp4"),
        help="Output .mp4 path",
    )
    parser.add_argument("--render", action="store_true", help="Render full 1080p animation immediately")
    parser.add_argument("--frames", type=int, default=1080, help="Total animation frames (30 fps)")
    args = parser.parse_args(argv)

    summary = build_ljepa_scene(
        save_blend_path=args.blend,
        mp4_path=args.mp4,
        render_anim=args.render,
        frame_end=args.frames,
    )
    print("LJEPA_SCENE_BUILT:", summary)


if __name__ == "__main__":
    main()
