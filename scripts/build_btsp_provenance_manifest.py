#!/usr/bin/env python3
"""Generate Code Provenance Audit & Complete Experiment Provenance Manifest.

Produces ``reports/btsp_experiment_provenance_manifest.json`` mapping:
  - Section 1: Programmatic code/implementation audit (exact warmup t>4 vs w_0,
    exact HAI K=86 & general parameter counts, exact commit f8fce07 bug-fix vs.
    architectural-improvement inventory, HAI independence qualification).
  - Section 2: Complete Table I..VI and Figure 1..5 provenance map (code revision,
    model config, seeds, runner script, artifact paths + verified existence/row
    counts, freshly rerun vs. verified unaffected with exact technical justification).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models import CellAutonomousNeuralBTSPModel, TwoPopNeuralBTSPModel
from scripts.tnnls_revision.common_eval import atomic_write_json

REP = ROOT / "reports"


def _git_out(args: list[str]) -> str:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return res.stdout.strip()


def _audit_warmup_sites() -> dict[str, Any]:
    files = [
        "src/models/neural_btsp.py",
        "src/models/ca_neural_btsp.py",
        "src/models/neural_btsp_ablations.py",
        "src/models/online_adaptive_baselines.py",
        "src/models/tnnls_revision_controls.py",
        "src/models/ca_clipped_delta.py",
        "src/models/btsp_audit_controls.py",
        "scripts/run_tnnls_r2_ca_isolation.py",
        "scripts/run_neural_btsp_theory_and_displacement_probe.py",
    ]
    sites: dict[str, list[str]] = {}
    for rel in files:
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        hits = [
            f"L{i}: {ln.strip()}"
            for i, ln in enumerate(lines, 1)
            if re.search(r"\bt\s*>\s*\d|\bwarm\s*=\s*min|\bmin_warm\b", ln)
        ]
        sites[rel] = hits

    return {
        "online_plasticity_start_convention": {
            "python_0_indexed": "t > 4 (skips t in {0, 1, 2, 3, 4}; first plastic update at 6th step t = 5)",
            "algorithm1_1_indexed": "t > 5 (5-step initialization period; first plastic update at step t = 6)",
            "changed_in_f8fce07": False,
            "git_history_proof": _git_out(["log", "-S", "t > 4", "--oneline", "src/models/neural_btsp.py"]).splitlines(),
            "explanation_of_manuscript_wording_change": (
                "Code has ALWAYS used 0-indexed `t > 4` since initial commit 6f09131 across EVERY BTSP model, "
                "ablation, clipped-delta variant, single-pop control, calibration pass, slow-ramp probe, and switching "
                "experiment. Earlier prose said 'after four steps' by reading 0-indexed `t > 4` literally; the corrected "
                "prose ('after five warm-up steps', Algorithm 1 `t > 5`) aligns 1-indexed notation with unchanged code."
            ),
            "models_using_t_gt_4": [
                "TwoPopNeuralBTSPModel (JIT + Numba)",
                "CellAutonomousNeuralBTSPModel (JIT + Numba)",
                "AblationNeuralBTSPModel & LinearLOONeuralBTSPModel (delegates to _btsp_rollout_{jit,numba})",
                "SinglePopPlasticBTSP (True Single-Pop., JIT + Numba)",
                "CASinglePopPlasticBTSP (CA Single-Pop., JIT + Numba)",
                "CA_ClippedDelta & H_sig-Clip (Torch + Numba BPTT + Numba rollout)",
                "8-arm CA isolation & H_sig (_iso_bptt_numba + _iso_rollout_numba)",
                "Synthetic slow-ramp probe (_btsp_rollout_disp_numba) & multi-regime switching",
                "All calibration/scoring passes (X_sel, X_q, X_cal, X_hold, X_te)",
            ],
            "controls_updating_from_t_eq_0": [
                "NeuralDeltaFWP (Delta-Rule Control) & BoundedDeltaFWP (no V_d/e plateau gate)",
                "OnlineLOO_NLMS, BoundedRefNLMS, OnlineLOO_RLS, OnlinePAST_PCA (classical online filters)",
            ],
        },
        "distinction_from_phase2_loss_and_whitener_warmups": {
            "online_rollout_init_5_steps": "Applies to EVERY rollout (Phase-2 episodes and inference blocks): V_d and e update from step 1 (0-idx 0), while g_plat, q, and (W_btsp, b_btsp) start at step 6 (0-idx 5, t > 4).",
            "phase2_bptt_loss_warmup_w0": (
                "Excludes the opening w_0 steps of each Phase-2 BPTT episode from Eq. (4) MSE numerator and denominator: "
                "w_0 = min(8, L_ep // 4) in NeuralBTSP, AblationNeuralBTSPModel, LinearLOO, TrueSinglePop (stride 4, L_ep <= 128); "
                "w_0 = min(12, L_ep // 4) in CA-NeuralBTSP, Delta-Rule/Bounded Delta-Rule controls, H_sig, H_sig-Clip, CA_SinglePop (stride 1, L_ep <= 192)."
            ),
            "whitener_fit_warmup_16_steps": "Excludes min(16, len(block) // 4) opening steps of X_sel and X_q when fitting (mu_d, W_d) and sigma_{nom,k}.",
        },
        "code_sites": sites,
    }


def _audit_param_counts() -> dict[str, Any]:
    rows = []
    for k in (1, 2, 25, 38, 86):
        nb = TwoPopNeuralBTSPModel(input_dim=k)
        ca = CellAutonomousNeuralBTSPModel(input_dim=k)
        p_nb = int(sum(p.numel() for p in nb.parameters()))
        p_ca = int(ca.param_count())
        f_nb = (k * k + 42 * k + 3348) if k > 1 else 3441
        f_ca = (k * k + 44 * k + 3346) if k > 1 else 3441
        rows.append({
            "K": k, "NeuralBTSP_code": p_nb, "NeuralBTSP_formula": f_nb,
            "CA_NeuralBTSP_code": p_ca, "CA_NeuralBTSP_formula": f_ca,
            "diff_CA_minus_NB": p_ca - p_nb, "matches_formula": bool(p_nb == f_nb and p_ca == f_ca),
        })
    return {
        "formulas_K_ge_2": {
            "NeuralBTSP": "K^2 + 42*K + 3348 (Phase-1: K^2 + 41*K + 3320; Phase-2: K + 28)",
            "CA_NeuralBTSP": "K^2 + 44*K + 3346 (Phase-1: K^2 + 41*K + 3320; Phase-2: 3*K + 26)",
            "difference": "2*(K - 1) extra scalar parameters in CA-NeuralBTSP (K-1 extra raw_eta + K-1 extra raw_theta)",
        },
        "HAI_K86_exact": {"NeuralBTSP": 14356, "CA_NeuralBTSP": 14526, "diff": 170},
        "K1_exact": {"NeuralBTSP": 3441, "CA_NeuralBTSP": 3441, "diff": 0},
        "programmatic_verification": rows,
    }


def _audit_f8fce07_taxonomy() -> dict[str, Any]:
    return {
        "remediation_commit": "f8fce071605a8ff081befc9abf3c62cfd0f04ffa",
        "current_head": _git_out(["rev-parse", "HEAD"]),
        "implementation_bug_fixes": [
            {
                "id": "BUG-1",
                "name": "Pre-__init__ deterministic seeding",
                "files": ["scripts/run_ca_neural_btsp_benchmark.py", "scripts/run_btsp_hai2204_eval.py", "scripts/run_tnnls_r2_scale_and_regime.py"],
                "description": "Added torch.manual_seed(sd); np.random.seed(sd) immediately prior to model instantiation so initial backbone weights are strictly invariant to preceding RNG calls.",
                "category": "Implementation bug fix",
            },
            {
                "id": "BUG-2",
                "name": "allow_self attribute sync on phase1_source load & stale OLM docstring removal",
                "files": ["src/models/ca_neural_btsp.py", "src/models/neural_btsp.py"],
                "description": "Synced self.allow_self and self.backbone.allow_self from phase1_source in CellAutonomousNeuralBTSPModel (off_diag buffer was already copied via state_dict); dropped stale OLM feedback docstring phrase.",
                "category": "Implementation bug fix / code hygiene",
            },
            {
                "id": "BUG-3",
                "name": "Matched small-drive gain in UnboundedLMS & ablation kernel deduplication",
                "files": ["src/models/neural_btsp_ablations.py", "src/models/neural_btsp.py"],
                "description": "Scaled additive UnboundedLMS update by unbounded_scale=w_max (w_dec + w_max*drive, safety cap 1e6) so small-drive slope matches Eq. (3) bounded update, removing a 2.5x gain confound; deduplicated rollout kernels.",
                "category": "Implementation / experimental-control bug fix",
            },
            {
                "id": "BUG-4",
                "name": "Matched CA Phase-2 schedule for Delta-Rule controls",
                "files": ["src/models/online_adaptive_baselines.py", "src/models/tnnls_revision_controls.py"],
                "description": "Aligned NeuralDeltaFWP and BoundedDeltaFWP to _stride1_phase2_episodes (stride=1, L_ep<=192, warm=12, lr=3e-2, wd=1e-2, eta_l1=0.01) matching CA-NeuralBTSP. (Also aligned SinglePopPlasticBTSP default eta_l1 from 0.05 to 0.01.)",
                "category": "Experimental-control alignment fix",
            },
        ],
        "deliberate_architectural_improvement": [
            {
                "id": "ARCH-1",
                "name": "Global ReLU -> Sigmoid learning-rate parameterization with separate optimizer LR",
                "files": ["src/models/neural_btsp.py", "src/models/neural_btsp_ablations.py"],
                "description": (
                    "Replaced eta = ReLU(alpha_eta) with eta = 0.95*sigmoid(alpha_eta) initialized at alpha_eta = -2.3865 "
                    "(eta_0 ~= 0.08) and trained with a separate AdamW parameter-group learning rate of 0.1 (vs. 0.02 for other "
                    "Phase-2 parameters, weight_decay=0.01). Eliminated dead-ReLU stalls (32.2% Main-118, 37.9% TE-131 -> 0.0% everywhere)."
                ),
                "category": "Deliberate architectural improvement motivated by static code audit and mTSBench stall diagnosis",
            },
        ],
        "hai2204_independence_qualification": {
            "all_changes_independent_of_hai_performance": True,
            "evidence": (
                "Original HAI 22.04 already had 0/3 dead-ReLU stalls for NeuralBTSP. All fixes originated from static code "
                "auditing and mTSBench control fairness. Re-running HAI with the corrected implementation slightly lowered "
                "NeuralBTSP pAUC@5% (0.877 -> 0.870) and pAUC@1% (0.722 -> 0.708), confirming zero hyperparameter tuning to HAI."
            ),
            "recommended_characterization": (
                "External industrial testbed (G=1) with a pre-specified evaluation protocol and a subsequently corrected implementation."
            ),
        },
    }


def _artifact_meta(rel_paths: list[str]) -> list[dict[str, Any]]:
    out = []
    for rp in rel_paths:
        p = ROOT / rp
        rec: dict[str, Any] = {"path": rp, "exists": p.exists()}
        if p.exists():
            rec["bytes"] = int(p.stat().st_size)
            if p.suffix == ".csv":
                rec["n_rows"] = int(len(pd.read_csv(p)))
        out.append(rec)
    return out


def build_manifest() -> dict[str, Any]:
    head = _git_out(["rev-parse", "--short", "HEAD"])
    entries = {
        "Table_I_Datasets": {
            "title": "Dataset & Cohort Summary (282 mTSBench streams + HAI 22.04)",
            "code_revision": head,
            "status": "verified_unaffected",
            "reason_if_unaffected": "Data-only dataset/split statistics from pinned HuggingFace PLAN-Lab/mTSBench snapshot 9ea52adfa86373576f446a7f3f26395e506f1b8b and HAI 22.04; zero model dependency.",
            "seeds": [],
            "runners": ["scripts/run_btsp_upstream_nasa_and_manifest_audit.py", "scripts/run_tnnls_r2_scale_and_regime.py"],
            "artifacts": _artifact_meta(["reports/btsp_mtsbench_348_manifest.csv", "reports/dataset_manifest_282.csv", "reports/btsp_hai2204_frozen_config.json"]),
        },
        "Table_II_Main118_TE131": {
            "title": "Causal Evaluation on Main-118 (n=118) and Tuning-Excluded-131 (n=131)",
            "code_revision": "f8fce07 / " + head,
            "status": "partially_rerun_post_bugfix_rest_verified_unaffected",
            "freshly_rerun_models": ["NeuralBTSP (sigmoid eta, 0/354 Main-118 & 0/393 TE-131 stalls)"],
            "verified_unaffected_models": [
                "CA-NeuralBTSP (already used 0.95*sigmoid eta_k; unchanged Main-118/TE-131)",
                "Online LOO NLMS (deterministic classical baseline, zero RNG, unchanged)",
                "NeuralBTSP (No Plast.) (eta===0 frozen ablation; pre-__init__ seeded in run_neural_btsp_scale_eval.py)",
                "TimesNet (causal) & 6 static baselines (no online plasticity; unchanged)",
                "Analytical random & NLMS circular-shift references (model-independent / deterministic NLMS)",
            ],
            "note_on_delta_rule_scale": (
                "Delta-Rule Control in Table II retains its Main-118/TE-131 stride-4 archive run (ca_neural_btsp_v2_* + tnnls_r2_multiseed_scale.csv); "
                "Pooled-35 (Table III(a)), HAI 22.04 (Table III(b)), Table III(c), and SMAP+MSL Table VI matched-schedule parity are freshly verified."
            ),
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_t3_reruns.py", "scripts/run_ca_neural_btsp_benchmark.py", "scripts/run_tnnls_r2_scale_and_regime.py", "scripts/analyze_btsp_postfix_stats.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_t3_nbtsp_sigmoid_main118.csv", "reports/btsp_t3_nbtsp_sigmoid_te131.csv",
                "reports/ca_neural_btsp_v2_archive118_real.csv", "reports/ca_neural_btsp_v2_prospective131_real.csv",
                "reports/tnnls_r2_multiseed_scale.csv", "reports/nbtsp_scale_archive118_real.csv",
                "reports/nbtsp_scale_prospective131_real.csv", "reports/tnnls_r5_timesnet_causal_archive118.csv",
                "reports/btsp_r3_null_pauc_summary.json", "reports/btsp_postfix_sync_summary.json",
            ]),
        },
        "Table_IIIa_Pooled35_GHL14": {
            "title": "Matched Online Controls on Pooled-35 (n=35, 3 seeds) and GHL-14 (n=14, seed 42)",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix_for_all_affected_models",
            "freshly_rerun_models": ["NeuralBTSP (sigmoid eta)", "Bounded Delta-Rule Control (matched CA P2)", "Delta-Rule Control (matched CA P2)"],
            "verified_unaffected_models": [
                "CA-NeuralBTSP (already sigmoid eta_k + pre-__init__ seeded in run_tnnls_reviewer_controls.py)",
                "BoundedRef NLMS, Online LOO NLMS, Online LOO RLS, Online PAST-PCA (deterministic classical filters)",
                "GHL-14 slow-ramp rows (all online predictors remain at 0.000 ER at cutoff)",
            ],
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_t3_reruns.py", "scripts/run_tnnls_reviewer_controls.py", "scripts/analyze_btsp_postfix_stats.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_t3_nbtsp_sigmoid_pooled35.csv", "reports/btsp_t3_delta_matched_pooled35.csv",
                "reports/tnnls_rev_pooled35_canonical_real.csv", "reports/tnnls_rev_ghl14_controls_real.csv",
                "reports/btsp_postfix_sync_summary.json",
            ]),
        },
        "Table_IIIb_HAI2204": {
            "title": "External HAI 22.04 Industrial Testbed (K=86, 58 attacks pooled, 3 seeds, F=0)",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix",
            "freshly_rerun_models": [
                "NeuralBTSP (sigmoid eta + pre-__init__ seeding + 3-seed max|W|)",
                "CA-NeuralBTSP (pre-__init__ seeding + 3-seed max|W|)",
                "Delta-Rule Control (matched CA P2 + pre-__init__ seeding + 3-seed max|W|)",
            ],
            "verified_unaffected_models": [
                "Online LOO RLS, Online LOO NLMS (deterministic classical filters)",
                "CA (No Plast.) static control (frozen eta===0; uncontended timing from btsp_hai2204_eval.csv)",
            ],
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_t3_reruns.py", "scripts/run_btsp_postfix_sync.py", "scripts/run_btsp_hai2204_eval.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_t3_hai2204_seeded.csv", "reports/btsp_postfix_null_shift_table3c.json",
                "reports/btsp_hai2204_eval.csv", "reports/btsp_r2_hai2204_diag.json", "reports/btsp_r2_single_step_latency.json",
            ]),
        },
        "Table_IIIc_CircularShift": {
            "title": "Seed-42 50-Shift Circular-Shift Null References (Pooled-35 & HAI 22.04)",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix",
            "freshly_rerun_models": ["All 4 models (CA-NeuralBTSP, corrected sigmoid NeuralBTSP, matched-schedule Delta-Rule Control, deterministic Online LOO NLMS) on both Pooled-35 and HAI 22.04"],
            "seeds": [42],
            "runners": ["scripts/run_btsp_postfix_sync.py"],
            "artifacts": _artifact_meta(["reports/btsp_postfix_null_shift_table3c.json", "reports/btsp_postfix_sync_summary.json"]),
        },
        "Table_IV_Ablations_Hsig": {
            "title": "Pooled-35 Drop-One Ablations, Reconciled H_sig Hierarchy, and CA Controls (n=35, 3 seeds)",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix",
            "freshly_rerun_models": [
                "NeuralBTSP (sigmoid eta), NoPlast (parity verified), NoPlateauGate (sigmoid eta), NeuralBTSP_AllowSelf (sigmoid eta), UnboundedLMS (matched w_max*drive), NoCompetition (sigmoid eta), FixedBiophys (sigmoid init), TrueSinglePop (eta_l1=0.01), LinearLOO (sigmoid eta)",
                "V1Sig_RevisedP2Only (Corrected NeuralBTSP + Revised Phase-2 Schedule), H_sig (+ Per-Channel Competition, verified bit-identical to saved btsp_variant_h_sigeta_pooled35.csv), CA_Full & CA_HardArgmin & CA_AllowSelf parity verified, plus 3 stride-4 sigmoid single-change edits",
            ],
            "verified_unaffected_models": [
                "CA_BudgetMatched_s4, CA + Hard Clipping (Scaled), H_sig-Clip, CA Single-Pop. (all already used 0.95*sigmoid + pre-__init__ seeded canonical Phase-1 backbone on Pooled-35)",
            ],
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_postfix_sync.py", "scripts/run_btsp_t3_reruns.py", "scripts/run_btsp_ca_controls.py", "scripts/run_btsp_r2_audit_addons.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_postfix_table4_ablations.csv", "reports/btsp_postfix_table4_hsig.csv",
                "reports/btsp_t3_nbtsp_sigmoid_pooled35.csv", "reports/btsp_t3_unbounded_matched_pooled35.csv",
                "reports/btsp_variant_h_sigeta_pooled35.csv", "reports/btsp_clipped_delta_pooled35.csv",
                "reports/btsp_r2_hsig_clip_casingle_pooled35.csv", "reports/tnnls_r2_ca_isolation.csv",
                "reports/btsp_postfix_sync_summary.json",
            ]),
        },
        "Table_Va_ResidualSplit": {
            "title": "Decomposed Signal Readout Audit on Dev-19, Active-11, and GHL-14",
            "code_revision": head,
            "status": "verified_unaffected",
            "reason_if_unaffected": "Single-pass diagnostic probing decomposed readouts of frozen NeuralBTSP trajectories; qualitative finding (plastic-correction readout catches GHL-14 ramps while spiking Active-11 FPR to 46.6%) is structural and unaffected.",
            "seeds": [42],
            "runners": ["scripts/run_neural_btsp_theory_and_displacement_probe.py"],
            "artifacts": _artifact_meta(["reports/nbtsp_theory_probe_dev19_real.csv", "reports/nbtsp_theory_probe_act11_real.csv", "reports/nbtsp_theory_probe_ghl14_real.csv"]),
        },
        "Table_Vb_SpectralProbe": {
            "title": "Score Filter & Equal-Norm Directional Blind-Spot Probe on Pooled-35",
            "code_revision": head,
            "status": "verified_unaffected",
            "reason_if_unaffected": "Evaluates 8 score filters on identical frozen Pooled-35 CA-NeuralBTSP residuals; CA-NeuralBTSP on Pooled-35 already used 0.95*sigmoid and pre-__init__ seeding (0.0 parity verified).",
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_spectral_fault_probe.py"],
            "artifacts": _artifact_meta(["reports/btsp_spectral_fault_probe_real.csv", "reports/btsp_spectral_fault_probe_dir.csv", "reports/btsp_spectral_fault_probe_summary.json"]),
        },
        "Table_Vc_AdaptiveThresholds": {
            "title": "Fixed p99.5 vs. Causal Adaptive Streaming Quantile Thresholds on Pooled-35",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix",
            "freshly_rerun_models": ["Corrected sigmoid NeuralBTSP (Fixed p99.5, Adaptive Ungated, Adaptive Gated), plus parity-verified CA-NeuralBTSP and Frozen No-Plast."],
            "verified_unaffected_models": ["Online LOO NLMS (deterministic)"],
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_postfix_sync.py", "scripts/run_btsp_r2_audit_addons.py"],
            "artifacts": _artifact_meta(["reports/btsp_postfix_table5c_adapt_z.csv", "reports/btsp_r2_adapt_z_and_episodes_pooled35.csv", "reports/btsp_postfix_sync_summary.json"]),
        },
        "Table_VI_SMAP_MSL_PointContextual": {
            "title": "Causal Detection on 51 Pure-Class SMAP+MSL Streams (Point 36, Contextual 15) + Target-Aware ch0 & Raw L2",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix",
            "freshly_rerun_models": [
                "Corrected sigmoid NeuralBTSP across joint, raw_l2, and target-aware ch0 (verified <=1e-6 joint parity vs btsp_t3_nbtsp_sigmoid_main118.csv)",
                "Matched-schedule pre-__init__-seeded Delta-Rule Control across joint, raw_l2, and ch0_only",
                "Pre-__init__-seeded CA-NeuralBTSP & NoPlast parity check across all 3 rules",
            ],
            "verified_unaffected_models": ["Online LOO NLMS (deterministic)", "Static baselines & marginal controls (Obs_Ch0_AbsZ, Obs_MaxAbsZ)", "Analytical random & NLMS circular-shift references"],
            "seeds": [42, 123, 456],
            "runners": ["scripts/run_btsp_postfix_sync.py", "scripts/analyze_btsp_point_vs_contextual.py", "scripts/analyze_btsp_postfix_stats.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_postfix_table6_smap_msl_3rules.csv", "reports/btsp_t3_nbtsp_sigmoid_main118.csv",
                "reports/btsp_pass2_raw_norm_audit.csv", "reports/btsp_smap_msl_point_vs_contextual.json",
                "reports/btsp_postfix_sync_summary.json",
            ]),
        },
        "Fig_1_Architecture": {
            "title": "NeuralBTSP and CA-NeuralBTSP Architecture Diagram",
            "code_revision": "f8fce07 / " + head,
            "status": "updated_post_bugfix_by_pf_fig1_audit",
            "description": "Updated to remove obsolete global ReLU / zero-stop labels and show global vs. per-sensor predictor competition, slow-error threshold, and sigmoid adaptation rate.",
            "runners": ["scripts/generate_neural_btsp_architecture_figure.py"],
            "artifacts": _artifact_meta(["paper/BTSP Inspired NN/figures/neural_btsp_architecture.svg", "paper/BTSP Inspired NN/figures/neural_btsp_architecture.pdf"]),
        },
        "Fig_2_ScaleFrontier": {
            "title": "Main-118 and TE-131 pAUC@5% vs. Test FPR Frontier",
            "code_revision": "f8fce07 / " + head,
            "status": "synced_with_t3_sigmoid_scale_runs",
            "runners": ["scripts/generate_neural_btsp_results_figures.py"],
            "artifacts": _artifact_meta(["reports/btsp_t3_nbtsp_sigmoid_main118.csv", "reports/btsp_t3_nbtsp_sigmoid_te131.csv", "paper/BTSP Inspired NN/figures/scale_frontier.pdf"]),
        },
        "Fig_3_OnlineControlsBar": {
            "title": "Pooled-35 Matched Online Controls Bar Chart",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_regenerated_in_f8fce07",
            "runners": ["scripts/generate_neural_btsp_results_figures.py"],
            "artifacts": _artifact_meta(["reports/btsp_t3_nbtsp_sigmoid_pooled35.csv", "reports/btsp_t3_delta_matched_pooled35.csv", "reports/tnnls_rev_pooled35_summary.json", "paper/BTSP Inspired NN/figures/online_controls_bar.pdf"]),
        },
        "Fig_4_SlowRampPhaseBoundary": {
            "title": "Slow-Ramp Internal Escape Boundary (4-ch probe) & Decomposed Readouts",
            "code_revision": head,
            "status": "verified_unaffected",
            "reason_if_unaffected": "run_neural_btsp_theory_and_displacement_probe.py sweeps scalar eta directly in {0.02..0.25} without Phase-2 raw_eta optimization or model RNG initialization; exact r=0.974 and 95.3% regime agreement are algebraically invariant.",
            "runners": ["scripts/run_neural_btsp_theory_and_displacement_probe.py", "scripts/generate_neural_btsp_results_figures.py"],
            "artifacts": _artifact_meta(["reports/nbtsp_theory_probe_ramp_sweep.csv", "reports/nbtsp_theory_probe_summary.json", "paper/BTSP Inspired NN/figures/theory_phase_boundary.pdf"]),
        },
        "Fig_5_MultiRegimeSwitching": {
            "title": "10-Seed Synthetic Multi-Regime Switching (A->B->A and A->B->C->A->B->Fault)",
            "code_revision": "f8fce07 / " + head,
            "status": "freshly_rerun_post_bugfix_unified_12_models",
            "freshly_rerun_models": [
                "8 core models in btsp_t3_switching_seeded.json (CUDA, pre-__init__ seeded, sigmoid NeuralBTSP, matched-schedule BoundedDeltaFWP)",
                "4 companion models (Hsig_Clip, CA_SinglePop, BoundedDeltaFWP_CompGlobal, BoundedDeltaFWP_CompPerCh) + 2 anchor parity checks in btsp_postfix_switching_companions.json on identical CUDA pre-__init__-seeded Phase-1 checkpoints",
            ],
            "seeds": list(range(10)),
            "runners": ["scripts/run_btsp_t3_reruns.py", "scripts/run_btsp_postfix_sync.py", "scripts/generate_neural_btsp_results_figures.py"],
            "artifacts": _artifact_meta([
                "reports/btsp_t3_switching_seeded.json", "reports/btsp_postfix_switching_companions.json",
                "paper/BTSP Inspired NN/figures/aba_regime_switching.pdf",
            ]),
        },
    }

    return {
        "schema_version": "1.0",
        "manuscript": "paper/BTSP Inspired NN/NeuralBTSP.tex",
        "code_and_implementation_audit": {
            "warmup_audit": _audit_warmup_sites(),
            "parameter_count_audit": _audit_param_counts(),
            "f8fce07_bugfix_vs_arch_taxonomy": _audit_f8fce07_taxonomy(),
        },
        "tables_and_figures_provenance": entries,
    }


def main() -> None:
    manifest = build_manifest()
    out_path = REP / "btsp_experiment_provenance_manifest.json"
    atomic_write_json(manifest, out_path)
    print(f"[PROVENANCE MANIFEST DONE] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
