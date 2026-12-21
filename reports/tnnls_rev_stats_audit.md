# IEEE TNNLS Revision: Statistical, Calibration, Metric & Reproducibility Audit

## 1. Issue 3.1 — Exact `pAUC@alpha`, `mean_delay`, & Duration-Stratified Recall

- **Formula:** `pAUC@alpha = (1 / alpha) * integral_0^alpha ER_tilde(f) df, in [0, 1]` (Divided by alpha (0.05 or 0.01) in _trapz_up_to (line 36).)
- **Event Peak & Recall:** p_m = max_{t in [a_m, b_m)} s_t; event m detected at tau iff p_m > tau (strict >). Zero point-adjustment, zero boundary tolerance: ER = (1/M) sum_m 1[exists t in [a_m, b_m): y_hat_t=1].
- **Integration & Ties:** Piecewise-linear trapezoidal integration (NOT step-function); vertical jumps (x1<=x0) skipped; linear interpolation at alpha if x0<alpha<x1. Deterministic trapezoidal diagonal interpolation across simultaneous (FPR, ER) jumps (randomized_ties=False default; optional U[0, 1e-10*std] jitter).
- **`mean_delay`:** Detection-conditioned delay d_m = min{t - a_m : t in [a_m, b_m), y_hat_t=1} >= 0 averaged ONLY over detected events; undetected events are excluded (NaN if 0 detected, omitted from mean).
- **Exact vs. Grid (`r9_factorial`, n=4212):** mean diff `exact-grid` = +0.0047 (@5%), +0.0107 (@1%); deterministic vs randomized ties mean |diff| = 0.0035 (@5%).

| Suite | Model | Early64 ER/p05 | Short (<=100) ER/p05 | Med (101-500) ER/p05 | Long (>500) ER/p05 | Macro S/L p05 |
|---|---|---:|---:|---:|---:|---:|
| Archive-118 | CA_NeuralBTSP_V2 | 0.491/0.706 | 0.625/0.766 | 0.691/0.880 | 0.863/0.943 | 0.681/0.895 |
| Archive-118 | NeuralBTSP_Standalone | 0.498/0.671 | 0.612/0.725 | 0.697/0.849 | 0.837/0.926 | 0.645/0.886 |
| Archive-118 | NeuralDeltaFWP | 0.528/0.711 | 0.665/0.801 | 0.728/0.870 | 0.886/0.949 | 0.709/0.920 |
| Archive-118 | OnlineLOO_NLMS | 0.504/0.696 | 0.623/0.761 | 0.731/0.871 | 0.887/0.960 | 0.695/0.946 |
| Archive-118 | NeuralBTSP_NoPlast_Standalone | 0.619/0.577 | 0.701/0.566 | 0.765/0.749 | 0.875/0.821 | 0.484/0.779 |
| Archive-118 | Lite_RelTrans | 0.461/0.568 | 0.489/0.578 | 0.714/0.821 | 0.856/0.852 | 0.462/0.846 |
| Prospective-131 | CA_NeuralBTSP_V2 | 0.340/0.540 | 0.471/0.713 | 0.607/0.853 | 0.800/0.932 | 0.469/0.842 |
| Prospective-131 | NeuralBTSP_Standalone | 0.394/0.539 | 0.477/0.676 | 0.706/0.878 | 0.808/0.914 | 0.406/0.714 |
| Prospective-131 | NeuralDeltaFWP | 0.382/0.534 | 0.482/0.667 | 0.675/0.860 | 0.777/0.926 | 0.405/0.811 |
| Prospective-131 | OnlineLOO_NLMS | 0.310/0.489 | 0.415/0.645 | 0.597/0.808 | 0.797/0.911 | 0.408/0.764 |
| Prospective-131 | NeuralBTSP_NoPlast_Standalone | 0.413/0.515 | 0.484/0.646 | 0.712/0.842 | 0.791/0.875 | 0.323/0.687 |

## 2. Issues 3.5 & 3.8 — Table II Stream vs. Benchmark-Macro, Cluster CIs (2,000), & Holm-Bonferroni

### Archive-118 (n=118, G=9)
| Model | Stream p05/p01/ER/F1/FPR% | Macro p05/p01/ER/F1/FPR% |
|---|---:|---:|
| CA_NeuralBTSP_V2 | 0.852/0.665/0.698/0.052/3.83% | 0.817/0.628/0.664/0.081/2.27% |
| NeuralBTSP_Standalone | 0.825/0.626/0.695/0.082/3.72% | 0.804/0.597/0.667/0.108/2.53% |
| NeuralDeltaFWP | 0.865/0.662/0.733/0.059/2.15% | 0.839/0.635/0.712/0.094/1.84% |
| OnlineLOO_NLMS | 0.846/0.660/0.708/0.048/2.02% | 0.838/0.668/0.714/0.078/1.73% |
| NeuralBTSP_NoPlast_Standalone | 0.727/0.564/0.765/0.104/22.77% | 0.658/0.489/0.746/0.138/31.12% |
| Lite_RelTrans | 0.724/0.495/0.646/0.062/9.42% | 0.636/0.413/0.485/0.077/5.30% |
| NCAD | 0.597/0.344/0.436/0.037/3.57% | 0.464/0.242/0.292/0.048/2.17% |
| DCdetector | 0.437/0.260/0.449/0.081/10.23% | 0.330/0.178/0.291/0.078/6.60% |
| PCA-LinPred-LN | 0.422/0.246/0.365/0.028/5.18% | 0.310/0.177/0.245/0.039/3.52% |
| AnomalyTransformer | 0.353/0.182/0.578/0.127/20.32% | 0.260/0.147/0.480/0.089/24.79% |
| TimesNet | 0.327/0.186/0.663/0.173/33.06% | 0.237/0.138/0.522/0.117/32.97% |
| CATCH | 0.324/0.211/0.595/0.167/27.42% | 0.257/0.143/0.463/0.127/18.65% |
| TranAD | 0.322/0.187/0.642/0.158/29.95% | 0.233/0.146/0.503/0.112/31.63% |

| Contrast (`CA_V2` vs 5) | Metric | Stream Diff | Macro Diff | Macro 95% CI | Stream 95% CI | p_Wil | p_Holm(m) | p_Holm(all) |
|---|---|---:|---:|---|---|---:|---:|---:|
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | exact_pauc_05 | +0.0268 | +0.0139 | [-0.0155, +0.0380] | [+0.0124, +0.0472] | 5.10e-02 | 1.53e-01 | 7.14e-01 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | exact_pauc_01 | +0.0389 | +0.0313 | [+0.0062, +0.0608] | [+0.0055, +0.0717] | 5.75e-02 | 1.72e-01 | 7.14e-01 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | f1 | -0.0295 | -0.0268 | [-0.0441, -0.0117] | [-0.0460, -0.0095] | 1.17e-07 | 5.83e-07 | 3.15e-06 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | test_fpr | +0.0011 | -0.0026 | [-0.0087, +0.0034] | [-0.0115, +0.0113] | 1.91e-07 | 7.65e-07 | 4.98e-06 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | exact_pauc_05 | -0.0125 | -0.0219 | [-0.0429, -0.0032] | [-0.0301, -0.0006] | 1.11e-01 | 2.22e-01 | 9.99e-01 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | exact_pauc_01 | +0.0030 | -0.0072 | [-0.0288, +0.0150] | [-0.0215, +0.0261] | 9.69e-01 | 1.00e+00 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | f1 | -0.0068 | -0.0130 | [-0.0263, -0.0010] | [-0.0264, +0.0045] | 9.51e-05 | 3.80e-04 | 2.09e-03 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | test_fpr | +0.0168 | +0.0043 | [-0.0039, +0.0175] | [-0.0054, +0.0395] | 3.94e-02 | 7.88e-02 | 6.31e-01 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | exact_pauc_05 | +0.0066 | -0.0202 | [-0.0533, +0.0126] | [-0.0538, +0.0444] | 5.34e-01 | 5.34e-01 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | exact_pauc_01 | +0.0047 | -0.0404 | [-0.1374, +0.0441] | [-0.0889, +0.0667] | 8.74e-01 | 1.00e+00 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | f1 | +0.0044 | +0.0035 | [-0.0352, +0.0497] | [-0.0230, +0.0239] | 3.92e-01 | 7.85e-01 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | test_fpr | +0.0181 | +0.0053 | [-0.0027, +0.0185] | [-0.0031, +0.0396] | 6.20e-01 | 6.20e-01 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | exact_pauc_05 | +0.1254 | +0.1593 | [+0.0691, +0.2583] | [+0.0612, +0.2207] | 4.74e-05 | 1.90e-04 | 1.09e-03 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | exact_pauc_01 | +0.1014 | +0.1385 | [+0.0059, +0.2751] | [-0.0204, +0.2120] | 4.85e-04 | 1.94e-03 | 9.70e-03 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | f1 | -0.0514 | -0.0568 | [-0.1753, +0.0577] | [-0.0964, -0.0204] | 1.98e-04 | 5.95e-04 | 4.16e-03 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | test_fpr | -0.1894 | -0.2885 | [-0.5154, -0.1002] | [-0.4122, -0.0575] | 1.09e-11 | 5.46e-11 | 3.28e-10 |
| CA_NeuralBTSP_V2 vs Lite_RelTrans | exact_pauc_05 | +0.1280 | +0.1813 | [+0.0728, +0.2957] | [+0.0304, +0.1908] | 1.56e-09 | 7.78e-09 | 4.51e-08 |
| CA_NeuralBTSP_V2 vs Lite_RelTrans | exact_pauc_01 | +0.1697 | +0.2149 | [+0.1052, +0.3264] | [+0.0581, +0.2373] | 1.73e-08 | 8.66e-08 | 4.85e-07 |
| CA_NeuralBTSP_V2 vs Lite_RelTrans | f1 | -0.0092 | +0.0041 | [-0.0353, +0.0423] | [-0.0577, +0.0135] | 5.01e-01 | 7.85e-01 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs Lite_RelTrans | test_fpr | -0.0559 | -0.0304 | [-0.0887, +0.0051] | [-0.1268, +0.0060] | 3.03e-06 | 9.10e-06 | 7.58e-05 |

### Prospective-131 (n=131, G=3)
| Model | Stream p05/p01/ER/F1/FPR% | Macro p05/p01/ER/F1/FPR% |
|---|---:|---:|
| NeuralBTSP_Standalone | 0.855/0.631/0.685/0.061/0.82% | 0.637/0.454/0.493/0.039/0.89% |
| CA_NeuralBTSP_V2 | 0.842/0.564/0.604/0.016/0.60% | 0.657/0.441/0.477/0.011/0.66% |
| NeuralDeltaFWP | 0.845/0.598/0.655/0.033/0.73% | 0.655/0.456/0.473/0.021/0.78% |
| OnlineLOO_NLMS | 0.798/0.508/0.581/0.020/0.69% | 0.634/0.389/0.428/0.015/0.60% |
| NeuralBTSP_NoPlast_Standalone | 0.820/0.592/0.693/0.086/1.44% | 0.610/0.424/0.498/0.059/1.44% |
| Lite_128Dial_RelTrans | 0.844/0.639/0.810/0.170/2.53% | 0.675/0.503/0.621/0.120/1.87% |
| NCAD | 0.665/0.382/0.474/0.036/0.96% | 0.522/0.316/0.386/0.028/0.88% |
| CATCH | 0.554/0.352/0.668/0.205/10.67% | 0.426/0.273/0.475/0.140/7.39% |
| PCA-LinPred-LN | 0.513/0.259/0.447/0.057/2.56% | 0.419/0.227/0.368/0.045/1.85% |

| Contrast (`CA_V2` vs 5) | Metric | Stream Diff | Macro Diff | Macro 95% CI | Stream 95% CI | p_Wil | p_Holm(m) | p_Holm(all) |
|---|---|---:|---:|---|---|---:|---:|---:|
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | exact_pauc_05 | -0.0136 | +0.0200 | [-0.0196, +0.0972] | [-0.0196, +0.0972] | 4.95e-02 | 1.98e-01 | 4.46e-01 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | exact_pauc_01 | -0.0669 | -0.0131 | [-0.0857, +0.1160] | [-0.0857, +0.1160] | 4.44e-03 | 1.77e-02 | 5.77e-02 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | f1 | -0.0457 | -0.0284 | [-0.0637, +0.0001] | [-0.0637, +0.0001] | 1.16e-19 | 3.49e-19 | 3.26e-18 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_Standalone | test_fpr | -0.0022 | -0.0023 | [-0.0027, -0.0021] | [-0.0027, -0.0021] | 1.09e-06 | 3.27e-06 | 2.51e-05 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | exact_pauc_05 | -0.0036 | +0.0017 | [-0.0060, +0.0128] | [-0.0060, +0.0128] | 8.63e-01 | 1.00e+00 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | exact_pauc_01 | -0.0343 | -0.0150 | [-0.0520, +0.0361] | [-0.0520, +0.0361] | 1.02e-01 | 2.03e-01 | 7.11e-01 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | f1 | -0.0169 | -0.0106 | [-0.0234, -0.0001] | [-0.0234, -0.0001] | 9.21e-19 | 1.84e-18 | 2.49e-17 |
| CA_NeuralBTSP_V2 vs NeuralDeltaFWP | test_fpr | -0.0013 | -0.0012 | [-0.0016, -0.0007] | [-0.0016, -0.0007] | 1.97e-05 | 3.94e-05 | 4.14e-04 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | exact_pauc_05 | +0.0437 | +0.0227 | [-0.0155, +0.0608] | [-0.0155, +0.0608] | 3.68e-06 | 1.84e-05 | 8.09e-05 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | exact_pauc_01 | +0.0559 | +0.0520 | [+0.0003, +0.0885] | [+0.0003, +0.0885] | 2.86e-04 | 1.43e-03 | 5.73e-03 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | f1 | -0.0043 | -0.0048 | [-0.0057, -0.0036] | [-0.0057, -0.0036] | 2.53e-03 | 2.53e-03 | 4.05e-02 |
| CA_NeuralBTSP_V2 vs OnlineLOO_NLMS | test_fpr | -0.0009 | +0.0006 | [-0.0012, +0.0038] | [-0.0012, +0.0038] | 1.46e-03 | 1.46e-03 | 2.49e-02 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | exact_pauc_05 | +0.0216 | +0.0471 | [+0.0041, +0.0958] | [+0.0041, +0.0958] | 4.69e-01 | 1.00e+00 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | exact_pauc_01 | -0.0279 | +0.0171 | [-0.0413, +0.1168] | [-0.0413, +0.1168] | 4.54e-01 | 4.54e-01 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | f1 | -0.0707 | -0.0485 | [-0.0779, +0.0001] | [-0.0779, +0.0001] | 1.07e-20 | 4.28e-20 | 3.11e-19 |
| CA_NeuralBTSP_V2 vs NeuralBTSP_NoPlast_Standalone | test_fpr | -0.0084 | -0.0078 | [-0.0141, -0.0040] | [-0.0141, -0.0040] | 3.27e-10 | 1.31e-09 | 7.86e-09 |
| CA_NeuralBTSP_V2 vs Lite_128Dial_RelTrans | exact_pauc_05 | -0.0026 | -0.0185 | [-0.0392, +0.0211] | [-0.0392, +0.0211] | 5.64e-01 | 1.00e+00 | 1.00e+00 |
| CA_NeuralBTSP_V2 vs Lite_128Dial_RelTrans | exact_pauc_01 | -0.0755 | -0.0618 | [-0.1387, -0.0039] | [-0.1387, -0.0039] | 2.10e-02 | 6.29e-02 | 2.52e-01 |
| CA_NeuralBTSP_V2 vs Lite_128Dial_RelTrans | f1 | -0.1546 | -0.1097 | [-0.1675, -0.0100] | [-0.1675, -0.0100] | 6.61e-23 | 3.31e-22 | 1.98e-21 |
| CA_NeuralBTSP_V2 vs Lite_128Dial_RelTrans | test_fpr | -0.0193 | -0.0121 | [-0.0238, +0.0020] | [-0.0238, +0.0020] | 7.48e-15 | 3.74e-14 | 1.94e-13 |

## 3. Issues 3.6 & 3.7 — Split Proof, 282-Stream `n_cal`, & Pooled-35 Quantile Sensitivity

- **Denominator:** Denominator is total nominal training length N=len(train). train splits 65% leading (n_tr=N-int(0.35*N)) / 35% trailing (n_val=int(0.35*N)), with trailing 35% split evenly into 17.5% X_cal and 17.5% X_hold (64-step gap). Inside the leading 65%, the final offset_va=max(416, int(0.22*N)) (~22% of N) holds X_sel and X_q, leaving n_fit=n_tr-offset_va (~43% of N) for offline Phase-1 X_tr (mu, sd fit strictly on train[:n_fit]).
- **Point-wise Disjointness:** NeuralBTSP, CA-NeuralBTSP, NeuralDeltaFWP, and OnlineLOO read ONLY trailing points wins[:,-1,:] in X_sel/X_q/X_cal/X_hold/X_te (and tr_wins[:,-16:,:] inside train[:n_fit]), resetting recurrent state to 0 per block -> 100% sample-disjoint across all 6 blocks (gaps: tr->sel>=319 [W-1], sel->q>=64, q->cal=64, cal->hold=64).
- **Windowed W=320 Nuance:** W=320 baselines (256 context + 64 suspect) are 100% sample-disjoint on X_tr and X_te; S=64 gaps isolate 64-step target horizons strictly across internal validation sub-blocks while sharing <=256 nominal context steps (R4 Audit-6 W=320 widened gap confirms negligible shift).

- **SMAP:P-1** (N=2872, K=25): fit=1236 (43.04%), post_buf=631 (21.97%), val=1005 (34.99%), X_tr=[0, 1235], X_sel=[1555, 1745], X_q=[1810, 2121], X_cal=[2186, 2528] (n_cal=343, 0.005*n_cal=1.72), X_hold=[2593, 2871]; gaps={'tr_to_sel': 319, 'sel_to_q': 64, 'q_to_cal': 64, 'cal_to_hold': 64}.
- **MITDB:100** (N=128264, K=2): fit=55154 (43.0%), post_buf=28218 (22.0%), val=44892 (35.0%), X_tr=[0, 55153], X_sel=[64099, 66146], X_q=[81579, 83626], X_cal=[83691, 105976] (n_cal=22286, 0.005*n_cal=111.43), X_hold=[106041, 128263]; gaps={'tr_to_sel': 8945, 'sel_to_q': 15432, 'q_to_cal': 64, 'cal_to_hold': 64}.

| Cohort / Dataset | n | min | Q10 | Q25 | med | Q75 | max | 0.005*n_cal med [min, max] | % tail<5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Overall-282 | 282 | 176 | 299 | 489 | 4665 | 7896 | 23024 | 23.3 [0.88, 115.1] | 31.9% |
| Archive-118 | 118 | 176 | 258 | 327 | 494 | 1411 | 23024 | 2.5 [0.88, 115.1] | 64.4% |
| Dev-19 | 19 | 203 | 225 | 342 | 408 | 1100 | 4053 | 2.0 [1.02, 20.3] | 73.7% |
| GHL-14 | 14 | 14739 | 20840 | 20840 | 20840 | 20840 | 20840 | 104.2 [73.70, 104.2] | 0.0% |
| Prospective-131 | 131 | 3547 | 5357 | 6980 | 7752 | 19322 | 22590 | 38.8 [17.73, 113.0] | 0.0% |
| Pooled-35 | 35 | 199 | 937 | 1331 | 3985 | 3987 | 23024 | 19.9 [0.99, 115.1] | 11.4% |
| Daphnet | 21 | 176 | 180 | 355 | 736 | 1400 | 2329 | 3.7 [0.88, 11.6] | 66.7% |
| Exathlon | 17 | 199 | 1121 | 1122 | 1347 | 1473 | 4059 | 6.7 [0.99, 20.3] | 5.9% |
| GECCO | 1 | 4663 | 4663 | 4663 | 4663 | 4663 | 4663 | 23.3 [23.32, 23.3] | 0.0% |
| GHL | 14 | 14739 | 20840 | 20840 | 20840 | 20840 | 20840 | 104.2 [73.70, 104.2] | 0.0% |
| Genesis | 1 | 408 | 408 | 408 | 408 | 408 | 408 | 2.0 [2.04, 2.0] | 100.0% |
| MITDB | 47 | 4942 | 14661 | 18736 | 21719 | 22554 | 22590 | 108.6 [24.71, 113.0] | 0.0% |
| MSL | 17 | 196 | 200 | 218 | 238 | 344 | 535 | 1.2 [0.98, 2.7] | 100.0% |
| OPPORTUNITY | 12 | 509 | 558 | 580 | 778 | 827 | 1182 | 3.9 [2.54, 5.9] | 91.7% |
| PSM | 1 | 23024 | 23024 | 23024 | 23024 | 23024 | 23024 | 115.1 [115.12, 115.1] | 0.0% |
| SMAP | 46 | 266 | 290 | 300 | 342 | 344 | 344 | 1.7 [1.33, 1.7] | 100.0% |
| SMD | 18 | 3985 | 3985 | 3986 | 3987 | 3988 | 4867 | 19.9 [19.93, 24.3] | 0.0% |
| SVDB | 78 | 3547 | 5109 | 6171 | 7229 | 7643 | 7904 | 36.1 [17.73, 39.5] | 0.0% |
| cicids | 6 | 4352 | 5024 | 5903 | 8155 | 9898 | 11524 | 40.8 [21.76, 57.6] | 0.0% |
| creditcard | 1 | 9781 | 9781 | 9781 | 9781 | 9781 | 9781 | 48.9 [48.91, 48.9] | 0.0% |
| metro | 1 | 4053 | 4053 | 4053 | 4053 | 4053 | 4053 | 20.3 [20.27, 20.3] | 0.0% |
| swan | 1 | 3283 | 3283 | 3283 | 3283 | 3283 | 3283 | 16.4 [16.41, 16.4] | 0.0% |

### Pooled-35 Causal Quantile Sensitivity (`p99.0`, `p99.5`, `p99.9`, seed=42)
| Model | Quantile | ER | Point F1 | Test FPR% | Hold FPR% | Cal Rate% | Delay |
|---|---:|---:|---:|---:|---:|---:|---:|
| CA_NeuralBTSP | p99.0 | 0.874 | 0.097 | 1.72% | 1.34% | 0.96% | 38.1 |
| CA_NeuralBTSP | p99.5 | 0.777 | 0.078 | 1.02% | 0.74% | 0.45% | 71.3 |
| CA_NeuralBTSP | p99.9 | 0.538 | 0.040 | 0.35% | 0.27% | 0.07% | 166.9 |
| NeuralBTSP | p99.0 | 0.869 | 0.148 | 2.99% | 2.01% | 0.96% | 82.8 |
| NeuralBTSP | p99.5 | 0.819 | 0.130 | 1.80% | 1.34% | 0.45% | 100.2 |
| NeuralBTSP | p99.9 | 0.610 | 0.071 | 0.57% | 0.64% | 0.07% | 166.7 |
| OnlineLOO_NLMS | p99.0 | 0.856 | 0.108 | 1.84% | 1.51% | 0.96% | 129.2 |
| OnlineLOO_NLMS | p99.5 | 0.828 | 0.093 | 1.02% | 0.96% | 0.45% | 163.1 |
| OnlineLOO_NLMS | p99.9 | 0.645 | 0.044 | 0.37% | 0.36% | 0.07% | 199.5 |

### Small-`n_cal` vs. FPR Inflation Audit (Archive-118 & Prospective-131)
- `Archive-118_NeuralBTSP`: Spearman(`n_cal`, `|hold_fpr-0.005|`)=-0.152 (p=1.01e-01), `hold_fpr` r=+0.083; `n_cal<1k` vs `>=1k`: hold=1.68% vs 1.33%, test=5.02% vs 1.35%.
- `Archive-118_CA_NeuralBTSP`: Spearman(`n_cal`, `|hold_fpr-0.005|`)=-0.292 (p=1.32e-03), `hold_fpr` r=-0.187; `n_cal<1k` vs `>=1k`: hold=2.13% vs 0.73%, test=5.49% vs 0.82%.
- `Archive-118_OnlineLOO_NLMS`: Spearman(`n_cal`, `|hold_fpr-0.005|`)=-0.327 (p=3.00e-04), `hold_fpr` r=+0.075; `n_cal<1k` vs `>=1k`: hold=2.29% vs 0.90%, test=2.73% vs 0.72%.
- `Prospective-131_NeuralBTSP`: Spearman(`n_cal`, `|hold_fpr-0.005|`)=-0.083 (p=3.43e-01), `hold_fpr` r=-0.054; `n_cal<1k` vs `>=1k`: hold=nan% vs 0.62%, test=nan% vs 0.82%.
- `Prospective-131_CA_NeuralBTSP`: Spearman(`n_cal`, `|hold_fpr-0.005|`)=-0.184 (p=3.52e-02), `hold_fpr` r=+0.022; `n_cal<1k` vs `>=1k`: hold=nan% vs 0.54%, test=nan% vs 0.60%.

## 4. Issues 4.1, 4.2, 4.4 — Parameter Formulas, Memory, Dead-ReLU `eta`, Inits, & Hardware

- **Formulas:** `P_V1(K) = K^2 + 42*K + 3348  (Phase-1: K^2 + 41K + 3320; Phase-2: K + 28)` | `P_CA(K) = K^2 + 44*K + 3346  (Phase-1: K^2 + 41K + 3320; Phase-2: 3K + 26)` (0 mismatch K>=2). At K=1, both register 3,441 params (+50 from uni_proj [48] + logit_lam_uni [2]), of which 2,880 are active (node_mlp [560] and mix_w [1] bypassed).
- **Means:** Archive-118 V1=5481.4, CA=5535.7; Prospective-131 V1=3807.9, CA=3816.3.
- **Memory:** Recurrent `O(K*d_ca3) = 2*K*d_ca3 + 3*K = 51*K floats (W_btsp, e, b_btsp, V_d, q)` vs. Deployment `O(K^2 + K*d_ca3) = P(K) + K^2+K whitener + 2K std + K^2 off_diag (+ K sig_nom for CA) + 51*K state`.

| Cohort | V1 Runs | V1 eta==0 (%) | V1 mean/med eta | CA Runs | CA eta==0 (%) | CA min/mean eta |
|---|---:|---:|---:|---:|---:|---:|
| Dev-19 | 57 | 33 (57.89%) | 0.0760/0.0000 | 57 | 0.00% | 0.0820/0.1317 |
| Archive-118 | 354 | 114 (32.20%) | 0.1290/0.0897 | 118 | 0.00% | 0.0793/0.1483 |
| Prospective-131 | 393 | 149 (37.91%) | 0.0874/0.0467 | 131 | 0.00% | 0.0853/0.3506 |
| GHL-14 | 42 | 0 (0.00%) | 0.4285/0.4278 | 14 | 0.00% | 0.1904/0.2300 |

- **HW/SW:** GPU `NVIDIA GeForce RTX 5090` (31.84 GiB), CPU `Intel(R) Core(TM) i9-14900KF` (32T), RAM `127.76 GiB`, Python `3.10.19`, PyTorch `2.10.0+cu130` (CUDA `13.0`), Numba `0.64.0`, NumPy `2.2.6`, SciPy `1.15.3`, Pandas `2.3.3`.
- **Timing:** run_neural_btsp_scale_eval.py uses explicit torch.cuda.synchronize()+time.perf_counter(); run_ca_neural_btsp_benchmark.py uses wall-clock time.perf_counter() with implicit sync at .cpu().numpy()/.item() and @njit(cache=True) CPU Numba rollouts (CA fit_sec includes shared Phase-1 fit).
  - `Archive-118_V1`: fit mean=16.40s (med=12.95s), score mean=0.120s (med=0.065s).
  - `Archive-118_CA`: fit mean=27.88s (med=27.50s), score mean=0.134s (med=0.080s).
  - `Prospective-131_V1`: fit mean=39.16s (med=37.78s), score mean=0.822s (med=0.423s).
  - `Prospective-131_CA`: fit mean=31.81s (med=29.94s), score mean=0.645s (med=0.323s).
