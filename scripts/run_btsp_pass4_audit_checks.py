#!/usr/bin/env python3
"""Fourth-pass IEEE TNNLS code, numerical, and reproducibility audit for NeuralBTSP / CA-NeuralBTSP.

Verifies Sections 3.1, 3.4, 5.3, and 11 and writes ``reports/btsp_pass4_audit_checks.json``.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from scripts.run_tnnls_r2_scale_and_regime import _build_multiregime_episodes
from scripts.tnnls_revision.common_eval import atomic_write_json

REP = ROOT / "reports"
OUT_JSON = REP / "btsp_pass4_audit_checks.json"
REPRO_MD = ROOT / "paper" / "BTSP Inspired NN" / "REPRODUCIBILITY.md"


def _find_line(path: Path, needle: str) -> int:
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return lineno
    raise RuntimeError(f"Needle {needle!r} not found in {path}")


def _eta_summary(df: pd.DataFrame, col: str = "learned_eta") -> dict[str, Any]:
    sub = df[df[col].notna()].copy()
    vals = sub[col].to_numpy(dtype=np.float64)
    if len(vals) == 0:
        raise ValueError(f"Empty learned_eta slice for column {col}")
    rec_max = sub.iloc[int(np.argmax(vals))]
    out: dict[str, Any] = {
        "n": int(len(vals)), "min": float(np.min(vals)), "median": float(np.median(vals)),
        "mean": float(np.mean(vals)), "max": float(np.max(vals)),
        "max_stream": str(rec_max.get("stream", "")),
        "max_seed": int(rec_max["seed"]) if "seed" in sub.columns and pd.notna(rec_max["seed"]) else None,
        "n_gt_0_95": int(np.sum(vals > 0.95)), "n_eq_0": int(np.sum(vals <= 1e-12)),
    }
    if "max_eta" in sub.columns and sub["max_eta"].notna().any():
        mv = sub["max_eta"].dropna().to_numpy(dtype=np.float64)
        out["max_channel_eta"], out["n_channel_gt_0_95"] = float(np.max(mv)), int(np.sum(mv > 0.95))
    return out


def audit_section_3_1_learning_rates() -> dict[str, Any]:
    """Section 3.1: Verify exact learning-rate parameterization across all models & observed max(eta)."""
    p_nb, p_ab = ROOT / "src/models/neural_btsp.py", ROOT / "src/models/neural_btsp_ablations.py"
    p_ca, p_ac = ROOT / "src/models/ca_neural_btsp.py", ROOT / "src/models/btsp_audit_controls.py"
    p_on, p_rc = ROOT / "src/models/online_adaptive_baselines.py", ROOT / "src/models/tnnls_revision_controls.py"
    p_cd = ROOT / "src/models/ca_clipped_delta.py"
    p_iso, p_ctl = ROOT / "scripts/run_tnnls_r2_ca_isolation.py", ROOT / "scripts/run_btsp_ca_controls.py"
    p_r2a, p_r3 = ROOT / "scripts/run_btsp_r2_audit_addons.py", ROOT / "scripts/run_tnnls_r3_controls_and_audit.py"

    assert "0.95" not in p_nb.read_text(encoding="utf-8"), "Unexpected 0.95 cap in neural_btsp.py"
    assert "0.95" not in p_ab.read_text(encoding="utf-8"), "Unexpected 0.95 cap in neural_btsp_ablations.py"

    code_audit = {
        "NeuralBTSP": {
            "class": "TwoPopNeuralBTSPModel", "file": "src/models/neural_btsp.py",
            "formula": "F.relu(self.raw_eta)", "range": "[0, +inf)", "shape": "scalar", "has_095_cap": False,
            "lines": {
                "init": _find_line(p_nb, "self.raw_eta = nn.Parameter(torch.tensor(0.08))"),
                "numpy": _find_line(p_nb, "eta = float(F.relu(self.raw_eta).item())"),
                "bptt": _find_line(p_nb, "F.relu(self.raw_eta),"),
            },
        },
        "Ablations_and_LinearLOO": {
            "class": "AblationNeuralBTSPModel / LinearLOONeuralBTSPModel", "file": "src/models/neural_btsp_ablations.py",
            "formula": "F.relu(model.raw_eta)", "range": "[0, +inf)", "shape": "scalar", "has_095_cap": False,
            "lines": {
                "linear_init": _find_line(p_ab, "self.raw_eta = nn.Parameter(torch.tensor(0.08))"),
                "bptt": _find_line(p_ab, "F.relu(model.raw_eta), F.softplus(model.raw_theta)"),
            },
        },
        "SinglePopPlasticBTSP": {
            "class": "SinglePopPlasticBTSP (True Single-Pop.)", "file": "src/models/tnnls_revision_controls.py",
            "formula": "F.relu(self.raw_eta)", "range": "[0, +inf)", "shape": "scalar", "has_095_cap": False,
            "lines": {
                "init": _find_line(p_rc, "self.raw_eta = nn.Parameter(torch.tensor(0.08))"),
                "numpy": _find_line(p_rc, "float(F.relu(self.raw_eta).item()),"),
                "bptt": _find_line(p_rc, "torch.sigmoid(self.logit_lam_e), F.relu(self.raw_eta),"),
            },
        },
        "CA_NeuralBTSP": {
            "class": "CellAutonomousNeuralBTSPModel", "file": "src/models/ca_neural_btsp.py",
            "formula": "0.95 * torch.sigmoid(self.raw_eta)", "range": "(0, 0.95)", "shape": "(K,)", "has_095_cap": True,
            "lines": {
                "init": _find_line(p_ca, "self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))"),
                "numpy": _find_line(p_ca, "eta = (0.95 * torch.sigmoid(self.raw_eta)).cpu().numpy()"),
                "bptt": _find_line(p_ca, "eta_t = 0.95 * torch.sigmoid(self.raw_eta)"),
            },
        },
        "CA_SinglePop": {
            "class": "CASinglePopPlasticBTSP", "file": "src/models/btsp_audit_controls.py",
            "formula": "0.95 * torch.sigmoid(self.raw_eta)", "range": "(0, 0.95)", "shape": "(K,)", "has_095_cap": True,
            "lines": {
                "init": _find_line(p_ac, "self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))"),
                "numpy": _find_line(p_ac, "(0.95 * torch.sigmoid(self.raw_eta)).cpu().numpy()"),
                "bptt": _find_line(p_ac, "eta_t = 0.95 * torch.sigmoid(self.raw_eta)"),
            },
        },
        "H_sig": {
            "config": "VARIANT_H_SIGETA (per_ch_eta=False, sigmoid_eta=True)",
            "files": ["scripts/run_btsp_ca_controls.py", "scripts/run_tnnls_r2_ca_isolation.py"],
            "formula": "0.95 * torch.sigmoid(raw_eta)", "range": "(0, 0.95)", "shape": "scalar", "has_095_cap": True,
            "lines": {
                "config": _find_line(p_ctl, "VARIANT_H_SIGETA = VARIANT_H._replace("),
                "bptt": _find_line(p_iso, "eta_raw_val = 0.95 * torch.sigmoid(raw_eta) if cfg.sigmoid_eta else F.relu(raw_eta)"),
            },
            "contrast_variant_h_relu": {
                "file": "scripts/run_tnnls_r3_controls_and_audit.py",
                "line": _find_line(p_r3, 'VARIANT_H = ArmConfig("V1_PerChanComp_RevisedP2"'),
                "formula": "F.relu(raw_eta) (sigmoid_eta=False)", "range": "[0, +inf)", "has_095_cap": False,
            },
        },
        "H_sig_Clip": {
            "runner": "Hsig_Clip (per_ch_eta=False, per_ch_theta=False)",
            "files": ["scripts/run_btsp_r2_audit_addons.py", "src/models/ca_clipped_delta.py"],
            "formula": "0.95 * torch.sigmoid(raw_eta)", "range": "(0, 0.95)", "shape": "scalar", "has_095_cap": True,
            "lines": {
                "caller": _find_line(p_r2a, "drive_scale=float(p1_cpu.w_max), per_ch_eta=False, per_ch_theta=False"),
                "bptt": _find_line(p_cd, "eta_raw_t = 0.95 * torch.sigmoid(raw_eta)"),
                "export": _find_line(p_cd, "eta_base = 0.95 * torch.sigmoid(raw_eta)"),
            },
        },
        "Delta_Rule_Control": {
            "class": "NeuralDeltaFWP", "file": "src/models/online_adaptive_baselines.py",
            "formula": "0.95 * torch.sigmoid(self.raw_eta)", "range": "(0, 0.95)", "shape": "scalar", "has_095_cap": True,
            "lines": {
                "init": _find_line(p_on, "self.raw_eta, self.raw_rho = nn.Parameter(torch.tensor(-2.0))"),
                "float": _find_line(p_on, "return float((0.95 * torch.sigmoid(self.raw_eta)).item())"),
                "bptt": _find_line(p_on, "eta, rho = 0.95 * torch.sigmoid(self.raw_eta), 0.02 * torch.sigmoid(self.raw_rho)"),
            },
        },
        "Bounded_Delta_Rule_Control": {
            "class": "BoundedDeltaFWP", "file": "src/models/tnnls_revision_controls.py",
            "formula": "0.95 * torch.sigmoid(self.raw_eta)", "range": "(0, 0.95)", "shape": "scalar", "has_095_cap": True,
            "lines": {
                "inherits": _find_line(p_rc, "class BoundedDeltaFWP(NeuralDeltaFWP):"),
                "bptt": _find_line(p_rc, "eta, rho = 0.95 * torch.sigmoid(self.raw_eta), 0.02 * torch.sigmoid(self.raw_rho)"),
            },
        },
    }

    arch118 = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv")
    prosp131 = pd.read_csv(REP / "nbtsp_scale_prospective131_real.csv")
    hai_p = pd.read_csv(REP / "btsp_hai2204_eval.csv")
    hai_p = hai_p[hai_p["scope"] == "pooled_58"]
    p35 = pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")
    ghl = pd.read_csv(REP / "tnnls_rev_ghl14_controls_real.csv")
    varh_p35, varh_131 = pd.read_csv(REP / "tnnls_r3_variant_h.csv"), pd.read_csv(REP / "tnnls_r4_variant_h_prosp.csv")
    hsig_p35 = pd.read_csv(REP / "btsp_variant_h_sigeta_pooled35.csv")
    r2_p35 = pd.read_csv(REP / "btsp_r2_hsig_clip_casingle_pooled35.csv")

    observed = {
        "NeuralBTSP_archive118": _eta_summary(arch118[arch118["arm"] == "NeuralBTSP_Standalone"]),
        "NeuralBTSP_prospective131": _eta_summary(prosp131[prosp131["arm"] == "NeuralBTSP_Standalone"]),
        "NeuralBTSP_hai2204_pooled": _eta_summary(hai_p[hai_p["arm"] == "NeuralBTSP_V1"]),
        "NeuralBTSP_pooled35": _eta_summary(p35[p35["arm"] == "NeuralBTSP"]),
        "NeuralBTSP_ghl14": _eta_summary(ghl[ghl["arm"] == "NeuralBTSP"]),
        "VariantH_ReLU_pooled35": _eta_summary(varh_p35),
        "VariantH_ReLU_prospective131": _eta_summary(varh_131),
        "H_sig_pooled35": _eta_summary(hsig_p35),
        "H_sig_Clip_pooled35": _eta_summary(r2_p35[r2_p35["arm"] == "Hsig_Clip"]),
        "CA_SinglePop_pooled35": _eta_summary(r2_p35[r2_p35["arm"] == "CA_SinglePop"]),
        "CA_NeuralBTSP_hai2204_pooled": _eta_summary(hai_p[hai_p["arm"] == "CA_NeuralBTSP_V2"]),
        "DeltaRule_hai2204_pooled": _eta_summary(hai_p[hai_p["arm"] == "NeuralDeltaFWP"]),
    }
    assert observed["NeuralBTSP_hai2204_pooled"]["n"] == 3
    assert observed["H_sig_pooled35"]["n_gt_0_95"] == 0 and observed["H_sig_Clip_pooled35"]["n_gt_0_95"] == 0
    assert observed["VariantH_ReLU_prospective131"]["n_gt_0_95"] == 130
    return {"code_audit": code_audit, "observed_learned_eta": observed}


def audit_section_3_4_single_pop_bounds() -> dict[str, Any]:
    """Section 3.4: Audit SinglePopPlasticBTSP & CASinglePopPlasticBTSP init bounds & empirical checks."""
    p_rc, p_ac = ROOT / "src/models/tnnls_revision_controls.py", ROOT / "src/models/btsp_audit_controls.py"
    code_audit = {
        "SinglePopPlasticBTSP": {
            "file": "src/models/tnnls_revision_controls.py",
            "method_line": _find_line(p_rc, "def _init_readout_and_bound("),
            "bound_line": _find_line(p_rc, "return w0, b0, float(self.w_max if max_init <= self.w_max else 1.05 * max_init)"),
            "clipped_at_init": False, "decay_target": "0 (not W_base)",
            "formula": "w_bound = w_max if init_max <= w_max else 1.05 * init_max (piecewise; stays 2.5 whenever init_max <= 2.5)",
        },
        "CASinglePopPlasticBTSP": {
            "file": "src/models/btsp_audit_controls.py",
            "init_max_line": _find_line(p_ac, "init_max = max("),
            "bound_line": _find_line(p_ac, "self.w_bound_ = max(self.w_max, 1.5 * init_max)"),
            "clipped_at_init": False, "decay_target": "0 (not W_base)",
            "formula": "w_bound = max(w_max, 1.5 * init_max) (expands above 2.5 if init_max > 2.5/1.5 = 1.6667)",
        },
    }

    p35_sp = pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv").query("arm == 'TrueSinglePop'")
    ghl_sp = pd.read_csv(REP / "tnnls_rev_ghl14_controls_real.csv").query("arm == 'TrueSinglePop'")
    ca_sp = pd.read_csv(REP / "btsp_r2_hsig_clip_casingle_pooled35.csv").query("arm == 'CA_SinglePop'")

    def _sp_stats(df: pd.DataFrame, max_init_implied: float) -> dict[str, Any]:
        wb, mw = df["w_bound"].to_numpy(dtype=np.float64), df["max_abs_w"].to_numpy(dtype=np.float64)
        return {
            "n_runs": int(len(df)), "w_bound_min": float(np.min(wb)), "w_bound_max": float(np.max(wb)),
            "n_w_bound_gt_2_5": int(np.sum(wb > 2.5 + 1e-9)), "all_w_bound_eq_2_5": bool(np.allclose(wb, 2.5)),
            "implied_init_max_upper_bound": float(max_init_implied),
            "max_abs_w_min": float(np.min(mw)), "max_abs_w_max": float(np.max(mw)),
            "all_max_abs_w_le_2_5": bool(np.all(mw <= 2.5 + 1e-9)),
        }

    # Directly measure exact max(|W_base|, |b_base|) on the 10-seed CPU switching Phase-1 backbone
    dev, switch_rows = torch.device("cpu"), []
    for sd in range(10):
        ep = _build_multiregime_episodes(sd)
        torch.manual_seed(42 + sd)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(dev)
        m_v1.fit_two_phase(ep["tr"], ep["sel"], ep["q"], dev, p1_epochs=30, p2_epochs=1, seed=42 + sd)
        w_abs, b_abs = float(m_v1.w_base.detach().abs().max().item()), float(m_v1.b_base.detach().abs().max().item())
        init_max = max(w_abs, b_abs)
        switch_rows.append({
            "seed_idx": sd, "model_seed": 42 + sd, "max_abs_w_base": w_abs, "max_abs_b_base": b_abs,
            "init_max": init_max, "v1_w_bound": 2.5 if init_max <= 2.5 else 1.05 * init_max,
            "ca_w_bound": max(2.5, 1.5 * init_max),
        })
    sw_vals = [r["init_max"] for r in switch_rows]
    sw_summary = {
        "n_seeds": 10,
        "note": "Switching JSONs did not log w_bound; measured directly on the 10-seed Phase-1 CPU switching backbone.",
        "init_max_min": float(min(sw_vals)), "init_max_max": float(max(sw_vals)),
        "all_init_max_le_2_5": bool(all(v <= 2.5 for v in sw_vals)),
        "all_v1_w_bound_eq_2_5": bool(all(r["v1_w_bound"] == 2.5 for r in switch_rows)),
        "all_ca_w_bound_eq_2_5": bool(all(r["ca_w_bound"] == 2.5 for r in switch_rows)),
        "per_seed": switch_rows,
    }
    emp = {
        "pooled35_TrueSinglePop": _sp_stats(p35_sp, 2.5),
        "pooled35_CA_SinglePop": _sp_stats(ca_sp, 2.5 / 1.5),
        "ghl14_TrueSinglePop": _sp_stats(ghl_sp, 2.5),
        "synthetic_switching_10seed": sw_summary,
    }
    assert all(emp[k]["all_w_bound_eq_2_5"] for k in ("pooled35_TrueSinglePop", "pooled35_CA_SinglePop", "ghl14_TrueSinglePop"))
    assert sw_summary["all_init_max_le_2_5"] and sw_summary["all_ca_w_bound_eq_2_5"]
    return {"code_audit": code_audit, "empirical_bounds": emp}


def audit_section_5_3_early64() -> dict[str, Any]:
    """Section 5.3: Confirm Early-64 seed-42 vs 3-seed stream-mean parity (0 stale values)."""
    ca118, ca131 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv"), pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv")
    r2ms = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    nb118, nb131 = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv"), pd.read_csv(REP / "nbtsp_scale_prospective131_real.csv")

    results: dict[str, Any] = {}
    for suite, df42, df_nb in (("archive118", ca118, nb118), ("prospective131", ca131, nb131)):
        cols = ["stream", "seed", "arm", "early64_pauc_05"]
        comb = pd.concat([df42[cols], r2ms[r2ms["suite"] == suite][cols]], ignore_index=True).drop_duplicates(
            ["stream", "seed", "arm"], keep="last"
        )
        suite_out: dict[str, Any] = {}
        for arm, src_df in (
            ("CA_NeuralBTSP_V2", comb), ("NeuralDeltaFWP", comb), ("OnlineLOO_NLMS", comb),
            ("NeuralBTSP_Standalone", df_nb), ("NeuralBTSP_NoPlast_Standalone", df_nb),
        ):
            g = src_df[src_df["arm"] == arm]
            by_seed = {
                int(sd): {"n_non_nan": int(gs["early64_pauc_05"].notna().sum()), "mean": float(gs["early64_pauc_05"].mean())}
                for sd, gs in g.groupby("seed")
            }
            st_means = g.groupby("stream")["early64_pauc_05"].mean()
            suite_out[arm] = {
                "seeds_present": sorted(int(s) for s in g["seed"].unique()),
                "n_rows": int(len(g)), "n_streams_non_nan": int(st_means.notna().sum()),
                "seed42_mean": by_seed[42]["mean"], "seed42_round3": round(by_seed[42]["mean"], 3),
                "three_seed_stream_mean": float(st_means.mean()), "three_seed_round3": round(float(st_means.mean()), 3),
                "per_seed": by_seed,
            }
        results[suite] = suite_out

    for suite, arm, exp_s42, exp_3s in (
        ("archive118", "CA_NeuralBTSP_V2", 0.706, 0.703), ("archive118", "NeuralDeltaFWP", 0.711, 0.708),
        ("prospective131", "CA_NeuralBTSP_V2", 0.540, 0.539), ("prospective131", "NeuralDeltaFWP", 0.534, 0.531),
    ):
        rec = results[suite][arm]
        assert rec["seed42_round3"] == exp_s42 and rec["three_seed_round3"] == exp_3s, f"Parity mismatch: {suite} {arm} {rec}"
    return {"suites": results, "verified_transitions_parity": True}


def audit_section_11_reproducibility() -> dict[str, Any]:
    """Section 11: Audit REPRODUCIBILITY.md & workspace artifacts against all 12 checklist items."""
    repro_txt = REPRO_MD.read_text(encoding="utf-8")
    manifest = pd.read_csv(REP / "btsp_mtsbench_348_manifest.csv")
    assert len(manifest) == 348 and int(manifest["included_282"].sum()) == 282

    # Eq. 7 (1 - gamma*) * kappa << rho sensitivity check
    rho, kappa = 0.00022, 0.2
    base_frac = rho / (rho + kappa)
    eq7_sens = {}
    for g in (1.0, 0.99, 0.95, 0.515):
        sf = (rho + (1.0 - g) * kappa) / (rho + kappa)
        eq7_sens[f"gamma_{g:.3f}"] = {
            "slope_frac": sf, "slope_pct": 100.0 * sf,
            "ratio_vs_gamma1": sf / base_frac, "one_minus_gamma_times_kappa": (1.0 - g) * kappa,
        }
    assert round(eq7_sens["gamma_1.000"]["slope_pct"], 3) == 0.110
    assert round(eq7_sens["gamma_0.990"]["slope_pct"], 3) == 1.109
    assert round(eq7_sens["gamma_0.990"]["ratio_vs_gamma1"], 2) == 10.09

    sd_dir = REP / "score_dumps"
    sd_models = Counter(p.name.split("__")[3] for p in sd_dir.iterdir() if len(p.name.split("__")) >= 4) if sd_dir.exists() else {}
    btsp_in_sd = [k for k in sd_models if "btsp" in k.lower() or "delta" in k.lower()]

    raw_paths = sorted(set(re.findall(r"(?<![A-Za-z0-9_./\-])(?:reports|scripts|src|tests)/[A-Za-z0-9_./\-]+", repro_txt)))
    missing_refs = [p for p in raw_paths if not (ROOT / p.split(":")[0].rstrip(".,);")).exists()]
    assert not missing_refs, f"Broken paths in REPRODUCIBILITY.md: {missing_refs}"

    test_files = [
        "tests/experiments/test_pauc_integration.py", "tests/models/test_ca_clipped_delta.py",
        "tests/models/test_neural_btsp.py", "tests/experiments/test_btsp_hai2204.py",
    ]
    assert all((ROOT / t).exists() for t in test_files)

    gaps_for_editor = [
        {"item": "3 (chronological split indices)", "gap": "Section 3 states `n_fit_total = floor(0.65 * N)` and `post_raw = train[n_fit : n_fit_total]`; exact code in `_split_nominal_5block_post` uses `n_val = int(0.35 * N)`, `n_tr = N - n_val` (`ceil(0.65 * N)`), `offset_va = max(416, int(0.22 * N))`, `n_fit = n_tr - offset_va`, `post_s = train[n_fit:]`, `n_sel_w = max(96, int(0.38 * (offset_va - 128)))`, `q_end = offset_va - 64`, `q_start = max(n_sel_w + 64, q_end - 2048)` so `X_q` target indices end at `n_tr + 254` (64-step gap ahead of `X_cal` target `n_tr + 319`)."},
        {"item": "5 (Eq. 7 derivation + (1-gamma*)kappa << rho sensitivity)", "gap": "Section 4 Step 5 reports gamma*=0.515 (48.6%) but omits the stronger asymptotic-slope condition `(1 - gamma*) * kappa << rho` and illustrative `gamma* = 0.99` sensitivity (`1.109%` vs. `0.110%`, `10.09x` at `rho=0.00022, kappa=0.2`)."},
        {"item": "6 (switching & slow-ramp generators)", "gap": "Section 5 covers the slow-ramp probe (Fig. 4) but omits the 8-channel multi-regime switching generator (`scripts/run_tnnls_r2_scale_and_regime.py::_build_multiregime_episodes`: latent drivers u1/u2/u3, sigma=0.04 noise, regimes A/B/C, X_tr/X_sel/X_q/X_cal splits, `aba_4000` & `abcab_5800` layouts, moderate/sharp fault amplitudes, and 10-seed RNGs `default_rng(1000+s)`/`2000+s`)."},
        {"item": "7 (all ablation configs, rate caps & single-pop formula)", "gap": "Section 4 omits BoundedDeltaFWP, H_sig, H_sig-Clip, SinglePopPlasticBTSP (ReLU), CASinglePopPlasticBTSP (0.95*sigmoid), and the 8-arm CA isolation / revised Phase-2 schedule matrix (`ARM_CONFIGS`, `VARIANT_H`, `VARIANT_H_SIGETA`, `CA_ClippedDelta`). Section 6 writes one combined `max(W_max, c * init_max)` formula, whereas `SinglePopPlasticBTSP` uses piecewise `w_max if init_max <= w_max else 1.05 * init_max` and `CASinglePopPlasticBTSP` uses `max(w_max, 1.5 * init_max)`."},
        {"item": "9 (statistical families + adjusted p-values)", "gap": "Section 6 prints the complete Table VI contextual Holm table (`m=7, 2, 3`), and should also index the remaining Holm family sizes & artifact JSONs (`m=4` Table II in `tnnls_r2_scale_audit.json`, `m=14` Tables III-IV in `tnnls_rev_pooled35_summary.json`, `m=8` CA isolation in `tnnls_r2_ca_isolation.json`/`tnnls_r3_variant_h.json`, follow-ups in `btsp_r2_hsig_clip_casingle_pooled35.json`/`btsp_pass2_audit_checks.json`)."},
        {"item": "10 (pAUC unit tests)", "gap": "Section 8 command #1 says `Run all 25 unit tests`, whereas the 4 test files contain and pass 26 unit tests (4 pAUC integration + 9 CA clipped delta + 11 NeuralBTSP + 2 HAI 22.04)."},
        {"item": "11 (saved score trajectories status)", "gap": "Missing explicit disclosure: synthetic switching trajectories are saved (`reports/tnnls_r2_multiregime.json`, `reports/btsp_r3_fig4_trajectories.json`, `reports/tnnls_rev_aba_trajectories.csv`), whereas `reports/score_dumps/` contains only legacy static/JEPA baselines (`0` BTSP files) and real-stream per-timestep BTSP scores are omitted due to size and reproduced deterministically via Section 8 CLI commands."},
        {"item": "12 (reproduction CLI commands)", "gap": "Section 8 lists 10 audit/figure commands but omits core benchmark/control runners (`run_neural_btsp_scale_eval.py`, `run_ca_neural_btsp_benchmark.py`, `run_tnnls_r2_scale_and_regime.py`, `run_tnnls_reviewer_controls.py`, `run_tnnls_r2_ca_isolation.py`, `run_tnnls_r3_controls_and_audit.py`, `run_btsp_ca_controls.py`, `run_btsp_r2_audit_addons.py`, `run_btsp_hai2204_eval.py`, `run_btsp_adaptive_thresholds.py`, `run_btsp_wmax_sensitivity.py`, and `run_btsp_pass4_audit_checks.py`)."},
    ]
    return {
        "manifest_348_rows": int(len(manifest)),
        "manifest_cohort_counts": {str(k): int(v) for k, v in manifest["cohort"].value_counts().items()},
        "manifest_exclusion_counts": {str(k): int(v) for k, v in manifest["exclusion_reason"].value_counts().items()},
        "eq7_partial_competition_sensitivity": eq7_sens,
        "saved_trajectories_status": {
            "btsp_synthetic_trajectories": [
                "reports/tnnls_r2_multiregime.json", "reports/btsp_r3_fig4_trajectories.json",
                "reports/tnnls_rev_aba_trajectories.csv",
            ],
            "score_dumps_total_npz": int(sum(sd_models.values())),
            "score_dumps_btsp_count": int(len(btsp_in_sd)),
            "real_stream_per_step_scores_on_disk": False,
        },
        "reproducibility_md_checked_paths": int(len(raw_paths)),
        "reproducibility_md_missing_path_refs": missing_refs,
        "test_files_verified_present": test_files,
        "has_switching_spec_in_repro_md": "default_rng(1000" in repro_txt,
        "has_gamma_099_sens_in_repro_md": "1.109" in repro_txt or "(1-\\gamma^*)\\kappa \\ll \\rho" in repro_txt,
        "has_saved_traj_status_in_repro_md": "score_dumps" in repro_txt or "per-timestep" in repro_txt.lower(),
        "mentions_25_tests_typo": "25 unit tests" in repro_txt,
        "gaps_for_pass4_editor": gaps_for_editor,
    }


def main() -> None:
    payload = {
        "section_3_1_learning_rates": audit_section_3_1_learning_rates(),
        "section_3_4_single_pop_bounds": audit_section_3_4_single_pop_bounds(),
        "section_5_3_early64_aggregation": audit_section_5_3_early64(),
        "section_11_reproducibility_checklist": audit_section_11_reproducibility(),
    }
    atomic_write_json(payload, OUT_JSON)
    obs = payload["section_3_1_learning_rates"]["observed_learned_eta"]
    sw = payload["section_3_4_single_pop_bounds"]["empirical_bounds"]["synthetic_switching_10seed"]
    print(f"Saved -> {OUT_JSON}")
    print("Sec 3.1 max(eta):", {k: round(obs[k]["max"], 6) for k in ("NeuralBTSP_archive118", "NeuralBTSP_prospective131", "NeuralBTSP_hai2204_pooled", "VariantH_ReLU_prospective131")})
    print(f"Sec 3.4 switching init_max: [{sw['init_max_min']:.4f}, {sw['init_max_max']:.4f}], all_ca_wb_2.5={sw['all_ca_w_bound_eq_2_5']}")
    print("Sec 5.3 Early-64 parity:", payload["section_5_3_early64_aggregation"]["verified_transitions_parity"])
    print("Sec 11 gaps flagged:", len(payload["section_11_reproducibility_checklist"]["gaps_for_pass4_editor"]))


if __name__ == "__main__":
    main()
