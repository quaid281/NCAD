#!/usr/bin/env python3
"""Blender 5.3 entrypoint to build/render the exact SMAP:F-3 (K=25) NeuralBTSP trace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.neural_btsp_blender import build_smap25_blender_scene


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build NeuralBTSP SMAP:F-3 quantitative Blender 5.3 animation.")
    parser.add_argument(
        "--trace",
        default=str(ROOT / "reports" / "animations" / "smap_f3_exact_trace.npz"),
    )
    parser.add_argument(
        "--blend",
        default=str(ROOT / "reports" / "animations" / "neural_btsp_smap25_trace.blend"),
    )
    parser.add_argument(
        "--mp4",
        default=str(ROOT / "reports" / "animations" / "neural_btsp_smap25_trace.mp4"),
    )
    parser.add_argument("--preview-dir", default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fps-step", type=int, default=2)
    args = parser.parse_args(argv)

    previews = None
    if args.preview_dir:
        pdir = Path(args.preview_dir)
        previews = [
            (21, pdir / "smap25_frame_pre.png"),
            (211, pdir / "smap25_frame_peak.png"),
            (341, pdir / "smap25_frame_rec.png"),
        ]

    summary = build_smap25_blender_scene(
        trace_npz=Path(args.trace),
        save_blend_path=Path(args.blend),
        mp4_path=Path(args.mp4),
        render_anim=args.render,
        preview_frames=previews,
        frames_per_step=args.fps_step,
    )
    print("NEURAL_BTSP_BLENDER_BUILT:", summary, flush=True)


if __name__ == "__main__":
    main()
