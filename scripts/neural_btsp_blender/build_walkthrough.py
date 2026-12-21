"""Sequential 8-Stage Blender 5.3 Walkthrough Builder for NeuralBTSP on SMAP:F-3.

Shows telemetry values traversing one component at a time sequentially with
8-second pauses per stage and exact floating-point numbers from
``reports/animations/smap_f3_exact_trace.npz``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.neural_btsp_blender.walkthrough_stages_a import (
    COL_AMBER,
    COL_CYAN,
    COL_DARK,
    COL_TEAL,
    add_quad,
    build_stage_1_input,
    build_stage_2_loo_ca3,
    build_stage_3_frozen,
    build_stage_4_plastic,
    make_obj_color_mat,
    make_unit_quad_mesh,
    set_stage_visibility,
)
from scripts.neural_btsp_blender.walkthrough_stages_b import (
    build_stage_5_soma,
    build_stage_6_score,
    build_stage_7_apical_update,
    build_stage_8_replay,
)
from scripts.tcn_explainer.canvas import (
    OrthoPalette,
    add_box_2d,
    add_text,
    clear_scene,
    configure_mp4_output,
    ensure_collection,
    setup_ortho_scene,
)

FPS = 24
# Frame schedule (24 fps -> ~8.0-9.0 s per stage, 69.5 s total = 1,668 frames)
STAGE_WINDOWS: list[tuple[str, int, int]] = [
    ("1. Input", 1, 192),          # 8.0s
    ("2. LOO CA3", 193, 396),      # 8.5s
    ("3. Frozen", 397, 600),       # 8.5s
    ("4. Plastic", 601, 804),      # 8.5s
    ("5. Soma", 805, 1008),        # 8.5s
    ("6. Score", 1009, 1212),      # 8.5s
    ("7. Update", 1213, 1428),     # 9.0s
    ("8. Replay", 1429, 1668),     # 10.0s
]


def _load_context(npz_path: Path) -> dict[str, Any]:
    raw = np.load(npz_path)
    d = {k: raw[k] for k in raw.files}
    i_peak = int(np.argmax(d["s_t"]))
    i_drift = 27
    i_switch = int(np.argmin(d["gamma_t"]))
    i_rec = len(d["s_t"]) - 11
    k_star = int(np.argmax(np.abs(d["d_eff"][i_peak])))
    t_idx = d["t_indices"]
    return {
        **d,
        "i_peak": i_peak,
        "i_drift": i_drift,
        "i_switch": i_switch,
        "i_rec": i_rec,
        "k_star": k_star,
        "t_peak": int(t_idx[i_peak]),
        "t_drift": int(t_idx[i_drift]),
        "t_switch": int(t_idx[i_switch]),
        "t_rec": int(t_idx[i_rec]),
        "y_peak": d["y_t"][i_peak],
        "y_drift": d["y_t"][i_drift],
        "phi_peak": d["phi_t"][i_peak],
        "d_st_peak": d["d_st"][i_peak],
        "d_st_drift": d["d_st"][i_drift],
        "d_pl_peak": d["d_pl"][i_peak],
        "d_pl_drift": d["d_pl"][i_drift],
        "tau_995": float(d["tau_995"]),
        "theta_plat": float(d["theta_plat"]),
        "eta": float(d["eta"]),
        "w_max": float(d["w_max"]),
        "pauc5": float(d["pauc5"]),
        "fpr_pl": float(d["fpr_pl"]),
        "fpr_no": float(d["fpr_no"]),
    }


def _build_progress_bar(coll: Any, pal: Any, mesh: Any, mat: Any) -> None:
    """Build persistent top 8-pill progress bar highlighting the active stage."""
    x0, x1, cz = -8.35, 8.35, 4.35
    step = (x1 - x0) / len(STAGE_WINDOWS)
    pw = step * 0.90
    for idx, (label, f_on, f_off) in enumerate(STAGE_WINDOWS):
        cx = x0 + (idx + 0.5) * step
        pill = add_quad(f"Prog_Pill_{idx}", mesh, mat, cx, cz, pw, 0.44, coll, COL_DARK, y=0.02)
        add_text(f"Prog_Txt_{idx}", label, cx, cz - 0.05, 0.135, pal.text_white, coll)

        # Keyframe pill color: dark (future) -> rich high-contrast active -> dim teal (done)
        pill.color = COL_DARK
        pill.keyframe_insert("color", frame=1)
        pill.color = (0.48, 0.28, 0.04, 1.0) if idx == 6 else (0.04, 0.36, 0.48, 1.0)
        pill.keyframe_insert("color", frame=f_on)
        if f_off < STAGE_WINDOWS[-1][2]:
            pill.color = (0.06, 0.18, 0.22, 1.0)
            pill.keyframe_insert("color", frame=f_off + 1)

        if pill.animation_data and pill.animation_data.action:
            action = pill.animation_data.action
            fcurves = getattr(action, "fcurves", None)
            if fcurves is None and hasattr(action, "layers"):
                fcurves = [
                    fc
                    for layer in action.layers
                    for strip in layer.strips
                    for bag in strip.channelbags
                    for fc in bag.fcurves
                ]
            for fc in fcurves or []:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"


def build_walkthrough_scene(
    npz_path: Path,
    blend_out: Path,
    mp4_out: Path | None = None,
    preview_dir: Path | None = None,
) -> dict[str, Any]:
    """Build the 8-stage sequential NeuralBTSP walkthrough scene and optionally render."""
    ctx = _load_context(npz_path)
    total_end = STAGE_WINDOWS[-1][2]

    clear_scene()
    setup_ortho_scene(fps=FPS, frame_end=total_end)
    scene = bpy.context.scene
    scene.eevee.taa_render_samples = 16
    pal = OrthoPalette()
    tile_mesh = make_unit_quad_mesh()
    tile_mat = make_obj_color_mat()

    c_prog = ensure_collection("00_ProgressBar")
    add_box_2d("Backdrop", 0.0, 0.0, 19.2, 11.2, pal.bg_plane, c_prog, y=0.36, depth=0.04, bevel=0.0)
    _build_progress_bar(c_prog, pal, tile_mesh, tile_mat)

    builders = [
        ("01_Input", build_stage_1_input),
        ("02_LOO_CA3", build_stage_2_loo_ca3),
        ("03_Frozen", build_stage_3_frozen),
        ("04_Plastic", build_stage_4_plastic),
        ("05_Soma", build_stage_5_soma),
        ("06_Score", build_stage_6_score),
        ("07_Update", build_stage_7_apical_update),
    ]
    for idx, (cname, fn) in enumerate(builders):
        coll = ensure_collection(cname)
        _, f_on, f_off = STAGE_WINDOWS[idx]
        fn(coll, pal, tile_mesh, tile_mat, ctx, f_on)
        set_stage_visibility(coll, f_on, f_off + 1, total_end)

    c_rep = ensure_collection("08_Replay")
    _, r_on, r_off = STAGE_WINDOWS[7]
    rep_info = build_stage_8_replay(c_rep, pal, tile_mesh, tile_mat, ctx, r_on, r_off)
    set_stage_visibility(c_rep, r_on, total_end + 1, total_end)

    # Frame handler strictly for Stage 8 live numeric HUD
    hud_obj = rep_info["hud_live"]
    rf0, rf1 = int(rep_info["f0"]), int(rep_info["f1"])
    n_t = len(ctx["s_t"])

    def _update_stage8_hud(sc: Any) -> None:
        fr = int(sc.frame_current)
        if fr < r_on:
            return
        u = np.clip((fr - rf0) / max(rf1 - rf0, 1), 0.0, 1.0)
        idx = int(round(u * (n_t - 1)))
        t_val = int(ctx["t_indices"][idx])
        sv = float(ctx["s_t"][idx])
        vd = float(ctx["vd_rms"][idx])
        gp = float(ctx["g_plat"][idx])
        st = "ALERT! (s_t > tau)" if sv > ctx["tau_995"] else "NOMINAL"
        hud_obj.data.body = (
            f"t = {t_val}  |  s_t = {sv:.2f} (tau={ctx['tau_995']:.2f})  |  "
            f"V_d_rms = {vd:.3f} (g_plat={gp:.2f})  |  {st}"
        )

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(_update_stage8_hud)

    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
        for idx, (lbl, f_on, f_off) in enumerate(STAGE_WINDOWS, start=1):
            fr = min(f_on + 80, f_off - 10) if idx < 8 else (r_on + 125)
            scene.frame_set(fr)
            _update_stage8_hud(scene)
            scene.render.filepath = str(preview_dir / f"wt_stage_{idx}.png")
            bpy.ops.render.render(write_still=True)

    if mp4_out is not None:
        mp4_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = mp4_out.with_name(f".{mp4_out.stem}_{os.getpid()}.tmp.mp4")
        configure_mp4_output(str(tmp_mp4))
        bpy.ops.render.render(animation=True)
        if tmp_mp4.exists():
            os.replace(tmp_mp4, mp4_out)

    return {
        "objects": len(bpy.data.objects),
        "frame_end": total_end,
        "duration_sec": round(total_end / FPS, 1),
        "blend": str(blend_out),
        "mp4": str(mp4_out) if mp4_out else None,
    }
