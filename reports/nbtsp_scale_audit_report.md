# Neural BTSP Scale, Onset-vs-Duration, and Failure-Mode Audit

Standalone `TwoPopNeuralBTSPModel` (`NeuralBTSP_Standalone` vs `NeuralBTSP_NoPlast_Standalone`) evaluated across Archive-118 (`118` streams, `9` datasets) and untouched Prospective-131 (`131` streams, `3` datasets) under strict 5-block causality, trailing point alignment, and independent `X_cal` `p99.5` thresholding.

## 1. Archive-118 Overall & Baseline Comparison

| Model / Arm | Streams | pAUC@5% | pAUC@1% | Event Recall | F1 | Test FPR | Hold FPR | Early64 ER | Short ER | Long ER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeuralBTSP_NoPlast_Standalone | 118 | 0.727 | 0.564 | 0.765 | 0.104 | 0.2277 | 0.0818 | 0.619 | 0.701 | 0.875 |
| NeuralBTSP_Standalone | 118 | 0.825 | 0.626 | 0.695 | 0.082 | 0.0372 | 0.0156 | 0.498 | 0.612 | 0.837 |
| AnomalyTransformer | 118 | 0.353 | 0.182 | 0.578 | 0.127 | 0.2032 | 0.1342 | nan | nan | nan |
| BTSP_StaticDual_RelTrans | 118 | 0.685 | 0.468 | 0.646 | 0.064 | 0.1245 | 0.0590 | nan | nan | nan |
| BTSP_StaticDual_ZCA_Softmax | 118 | 0.688 | 0.466 | 0.679 | 0.079 | 0.1290 | 0.0620 | nan | nan | nan |
| CATCH | 118 | 0.324 | 0.211 | 0.595 | 0.167 | 0.2742 | 0.2456 | nan | nan | nan |
| DCdetector | 118 | 0.437 | 0.260 | 0.449 | 0.081 | 0.1023 | 0.0860 | nan | nan | nan |
| Lite_RelTrans | 118 | 0.724 | 0.495 | 0.646 | 0.062 | 0.0942 | 0.0665 | 0.461 | 0.489 | 0.856 |
| Lite_ZCA_Softmax | 118 | 0.689 | 0.458 | 0.638 | 0.068 | 0.1039 | 0.0611 | 0.470 | 0.463 | 0.864 |
| NCAD | 118 | 0.597 | 0.344 | 0.436 | 0.037 | 0.0357 | 0.0383 | nan | nan | nan |
| PCA-LinPred-LN | 118 | 0.422 | 0.246 | 0.365 | 0.028 | 0.0518 | 0.0184 | nan | nan | nan |
| PCA3H_RelTrans | 118 | 0.564 | 0.397 | 0.454 | 0.043 | 0.0740 | 0.0325 | 0.314 | 0.370 | 0.600 |
| TCNObs3H_RelTrans | 118 | 0.583 | 0.369 | 0.639 | 0.136 | 0.1968 | 0.0869 | 0.487 | 0.545 | 0.841 |
| TimesNet | 118 | 0.327 | 0.186 | 0.663 | 0.173 | 0.3306 | 0.2645 | nan | nan | nan |
| TranAD | 118 | 0.322 | 0.187 | 0.642 | 0.158 | 0.2995 | 0.2541 | nan | nan | nan |

### Key Paired Contrasts (Stream-Averaged Wilcoxon & Dataset-Clustered Sign-Flip)

- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [exact_pauc_05]: diff=+0.0986 (cand=0.8253, base=0.7267, n=117, p_wil=1.037e-05, p_c=0.0352, 95% CI [+0.0458, +0.2537])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [exact_pauc_01]: diff=+0.0625 (cand=0.6261, base=0.5636, n=117, p_wil=1.395e-03, p_c=0.1328, 95% CI [-0.0074, +0.2247])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [event_recall]: diff=-0.0704 (cand=0.6950, base=0.7654, n=117, p_wil=6.355e-05, p_c=0.0078, 95% CI [-0.1116, -0.0449])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [f1]: diff=-0.0219 (cand=0.0819, base=0.1038, n=118, p_wil=5.492e-02, p_c=0.5664, 95% CI [-0.1629, +0.0928])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [test_fpr]: diff=-0.1906 (cand=0.0372, base=0.2277, n=118, p_wil=1.068e-09, p_c=0.0156, 95% CI [-0.5068, -0.0995])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [early64_er_op]: diff=-0.1213 (cand=0.4980, base=0.6193, n=117, p_wil=2.361e-06, p_c=0.0078, 95% CI [-0.2044, -0.0564])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [dur_short_er_op]: diff=-0.0888 (cand=0.6120, base=0.7009, n=53, p_wil=3.282e-03, p_c=0.0312, 95% CI [-0.2694, -0.0331])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [dur_long_er_op]: diff=-0.0386 (cand=0.8366, base=0.8752, n=46, p_wil=1.137e-01, p_c=0.2500, 95% CI [-0.1417, +0.0045])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [exact_pauc_05]: diff=+0.1012 (cand=0.8253, base=0.7241, n=117, p_wil=1.327e-05, p_c=0.0352, 95% CI [+0.0444, +0.3010])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [exact_pauc_01]: diff=+0.1309 (cand=0.6261, base=0.4952, n=117, p_wil=2.357e-05, p_c=0.0156, 95% CI [+0.0853, +0.2840])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [event_recall]: diff=+0.0490 (cand=0.6950, base=0.6460, n=117, p_wil=3.615e-02, p_c=0.0469, 95% CI [+0.0381, +0.3601])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [f1]: diff=+0.0203 (cand=0.0819, base=0.0615, n=118, p_wil=8.521e-02, p_c=0.2344, 95% CI [-0.0112, +0.0724])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [test_fpr]: diff=-0.0570 (cand=0.0372, base=0.0942, n=118, p_wil=1.538e-03, p_c=0.4922, 95% CI [-0.0813, +0.0113])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [early64_er_op]: diff=+0.0365 (cand=0.4980, base=0.4615, n=117, p_wil=2.020e-01, p_c=0.0820, 95% CI [+0.0166, +0.3594])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [dur_short_er_op]: diff=+0.1227 (cand=0.6120, base=0.4893, n=53, p_wil=2.027e-02, p_c=0.1250, 95% CI [-0.0112, +0.4338])
- `NeuralBTSP_Standalone vs Lite_RelTrans` [dur_long_er_op]: diff=-0.0197 (cand=0.8366, base=0.8563, n=46, p_wil=9.358e-01, p_c=0.8750, 95% CI [-0.1814, +0.0632])
- `NeuralBTSP_Standalone vs NCAD` [exact_pauc_05]: diff=+0.2280 (cand=0.8253, base=0.5973, n=117, p_wil=6.090e-12, p_c=0.0078, 95% CI [+0.1983, +0.4876])
- `NeuralBTSP_Standalone vs NCAD` [exact_pauc_01]: diff=+0.2817 (cand=0.6261, base=0.3444, n=117, p_wil=7.674e-12, p_c=0.0039, 95% CI [+0.2520, +0.4613])
- `NeuralBTSP_Standalone vs NCAD` [event_recall]: diff=+0.2589 (cand=0.6950, base=0.4361, n=117, p_wil=2.133e-07, p_c=0.0039, 95% CI [+0.2141, +0.5475])
- `NeuralBTSP_Standalone vs NCAD` [f1]: diff=+0.0452 (cand=0.0819, base=0.0366, n=118, p_wil=5.857e-06, p_c=0.0703, 95% CI [+0.0102, +0.1137])
- `NeuralBTSP_Standalone vs NCAD` [test_fpr]: diff=+0.0014 (cand=0.0372, base=0.0357, n=118, p_wil=4.193e-02, p_c=0.7734, 95% CI [-0.0113, +0.0225])
- `NeuralBTSP_Standalone vs CATCH` [exact_pauc_05]: diff=+0.5015 (cand=0.8253, base=0.3238, n=117, p_wil=1.947e-19, p_c=0.0039, 95% CI [+0.4853, +0.6024])
- `NeuralBTSP_Standalone vs CATCH` [exact_pauc_01]: diff=+0.4147 (cand=0.6261, base=0.2114, n=117, p_wil=5.298e-18, p_c=0.0039, 95% CI [+0.3790, +0.5318])
- `NeuralBTSP_Standalone vs CATCH` [event_recall]: diff=+0.0996 (cand=0.6950, base=0.5954, n=117, p_wil=1.057e-02, p_c=0.0234, 95% CI [+0.0672, +0.3458])
- `NeuralBTSP_Standalone vs CATCH` [f1]: diff=-0.0850 (cand=0.0819, base=0.1669, n=118, p_wil=3.068e-05, p_c=0.6562, 95% CI [-0.0978, +0.0657])
- `NeuralBTSP_Standalone vs CATCH` [test_fpr]: diff=-0.2370 (cand=0.0372, base=0.2742, n=118, p_wil=1.199e-19, p_c=0.0039, 95% CI [-0.2296, -0.0917])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [exact_pauc_05]: diff=+0.4030 (cand=0.8253, base=0.4223, n=117, p_wil=1.127e-15, p_c=0.0039, 95% CI [+0.3431, +0.6438])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [exact_pauc_01]: diff=+0.3803 (cand=0.6261, base=0.2458, n=117, p_wil=2.597e-14, p_c=0.0039, 95% CI [+0.3212, +0.5148])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [event_recall]: diff=+0.3299 (cand=0.6950, base=0.3651, n=117, p_wil=1.068e-07, p_c=0.0039, 95% CI [+0.2777, +0.5765])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [f1]: diff=+0.0537 (cand=0.0819, base=0.0282, n=118, p_wil=5.636e-05, p_c=0.0352, 95% CI [+0.0200, +0.1245])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [test_fpr]: diff=-0.0146 (cand=0.0372, base=0.0518, n=118, p_wil=7.092e-02, p_c=0.4375, 95% CI [-0.0312, +0.0066])

## 2. Untouched Prospective-131 Overall & Baseline Comparison

| Model / Arm | Streams | pAUC@5% | pAUC@1% | Event Recall | F1 | Test FPR | Hold FPR | Early64 ER | Short ER | Long ER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeuralBTSP_NoPlast_Standalone | 131 | 0.820 | 0.592 | 0.693 | 0.086 | 0.0144 | 0.0085 | 0.413 | 0.484 | 0.791 |
| NeuralBTSP_Standalone | 131 | 0.855 | 0.631 | 0.685 | 0.061 | 0.0082 | 0.0062 | 0.394 | 0.477 | 0.808 |
| CATCH | 131 | 0.554 | 0.352 | 0.668 | 0.205 | 0.1067 | 0.0234 | nan | nan | nan |
| Lite_128Dial_RelTrans | 131 | 0.844 | 0.639 | 0.810 | 0.170 | 0.0253 | 0.0091 | nan | nan | nan |
| Lite_128Dial_SSM | 131 | 0.815 | 0.585 | 0.794 | 0.174 | 0.0295 | 0.0095 | nan | nan | nan |
| Lite_Raw_L2 | 131 | 0.728 | 0.467 | 0.727 | 0.121 | 0.0326 | 0.0096 | nan | nan | nan |
| Lite_ZCA_Mahal_L2 | 131 | 0.720 | 0.490 | 0.768 | 0.219 | 0.0611 | 0.0171 | nan | nan | nan |
| Lite_ZCA_Quorum | 131 | 0.709 | 0.471 | 0.770 | 0.200 | 0.0609 | 0.0157 | nan | nan | nan |
| Lite_ZCA_Softmax | 131 | 0.806 | 0.574 | 0.794 | 0.179 | 0.0340 | 0.0103 | nan | nan | nan |
| NCAD | 131 | 0.665 | 0.382 | 0.474 | 0.036 | 0.0096 | 0.0070 | nan | nan | nan |
| PCA-LinPred-LN | 131 | 0.513 | 0.259 | 0.447 | 0.057 | 0.0256 | 0.0083 | nan | nan | nan |

### Key Paired Contrasts (Stream-Averaged Wilcoxon & Dataset-Clustered Sign-Flip)

- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [exact_pauc_05]: diff=+0.0352 (cand=0.8551, base=0.8200, n=131, p_wil=1.626e-04, p_c=0.5000, 95% CI [-0.0014, +0.0589])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [exact_pauc_01]: diff=+0.0390 (cand=0.6309, base=0.5918, n=131, p_wil=1.718e-03, p_c=0.2500, 95% CI [+0.0008, +0.0616])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [event_recall]: diff=-0.0087 (cand=0.6848, base=0.6934, n=131, p_wil=5.845e-01, p_c=1.0000, 95% CI [-0.0161, +0.0023])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [f1]: diff=-0.0250 (cand=0.0615, base=0.0865, n=131, p_wil=1.785e-09, p_c=0.5000, 95% CI [-0.0462, +0.0000])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [test_fpr]: diff=-0.0061 (cand=0.0082, base=0.0144, n=131, p_wil=3.631e-07, p_c=0.2500, 95% CI [-0.0121, -0.0014])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [early64_er_op]: diff=-0.0192 (cand=0.3936, base=0.4127, n=131, p_wil=2.182e-02, p_c=0.5000, 95% CI [-0.0234, +0.0015])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [dur_short_er_op]: diff=-0.0073 (cand=0.4772, base=0.4845, n=49, p_wil=1.698e-01, p_c=0.7500, 95% CI [-0.0342, +0.3333])
- `NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone` [dur_long_er_op]: diff=+0.0170 (cand=0.8083, base=0.7913, n=54, p_wil=3.391e-01, p_c=0.5000, 95% CI [+0.0000, +0.0183])
- `NeuralBTSP_Standalone vs Lite_128Dial_RelTrans` [exact_pauc_05]: diff=+0.0109 (cand=0.8551, base=0.8442, n=131, p_wil=1.083e-01, p_c=0.7500, 95% CI [-0.1365, +0.0407])
- `NeuralBTSP_Standalone vs Lite_128Dial_RelTrans` [exact_pauc_01]: diff=-0.0086 (cand=0.6309, base=0.6394, n=131, p_wil=5.783e-01, p_c=0.5000, 95% CI [-0.1199, +0.0268])
- `NeuralBTSP_Standalone vs Lite_128Dial_RelTrans` [event_recall]: diff=-0.1255 (cand=0.6848, base=0.8103, n=131, p_wil=1.218e-10, p_c=0.2500, 95% CI [-0.1370, -0.1177])
- `NeuralBTSP_Standalone vs Lite_128Dial_RelTrans` [f1]: diff=-0.1090 (cand=0.0615, base=0.1704, n=131, p_wil=1.051e-20, p_c=0.2500, 95% CI [-0.1301, -0.0101])
- `NeuralBTSP_Standalone vs Lite_128Dial_RelTrans` [test_fpr]: diff=-0.0171 (cand=0.0082, base=0.0253, n=131, p_wil=6.798e-12, p_c=0.5000, 95% CI [-0.0215, +0.0046])
- `NeuralBTSP_Standalone vs NCAD` [exact_pauc_05]: diff=+0.1900 (cand=0.8551, base=0.6651, n=131, p_wil=2.946e-19, p_c=0.5000, 95% CI [-0.0473, +0.2177])
- `NeuralBTSP_Standalone vs NCAD` [exact_pauc_01]: diff=+0.2493 (cand=0.6309, base=0.3815, n=131, p_wil=1.148e-16, p_c=0.5000, 95% CI [-0.1117, +0.2745])
- `NeuralBTSP_Standalone vs NCAD` [event_recall]: diff=+0.2107 (cand=0.6848, base=0.4740, n=131, p_wil=2.569e-13, p_c=0.5000, 95% CI [-0.1152, +0.2493])
- `NeuralBTSP_Standalone vs NCAD` [f1]: diff=+0.0250 (cand=0.0615, base=0.0365, n=131, p_wil=8.100e-04, p_c=1.0000, 95% CI [-0.0071, +0.0467])
- `NeuralBTSP_Standalone vs NCAD` [test_fpr]: diff=-0.0014 (cand=0.0082, base=0.0096, n=131, p_wil=7.170e-02, p_c=1.0000, 95% CI [-0.0022, +0.0032])
- `NeuralBTSP_Standalone vs CATCH` [exact_pauc_05]: diff=+0.3008 (cand=0.8551, base=0.5543, n=131, p_wil=1.939e-19, p_c=0.2500, 95% CI [+0.0639, +0.3982])
- `NeuralBTSP_Standalone vs CATCH` [exact_pauc_01]: diff=+0.2785 (cand=0.6309, base=0.3523, n=131, p_wil=2.517e-16, p_c=0.2500, 95% CI [+0.0106, +0.3677])
- `NeuralBTSP_Standalone vs CATCH` [event_recall]: diff=+0.0167 (cand=0.6848, base=0.6680, n=131, p_wil=1.824e-01, p_c=0.5000, 95% CI [-0.0005, +0.0295])
- `NeuralBTSP_Standalone vs CATCH` [f1]: diff=-0.1434 (cand=0.0615, base=0.2049, n=131, p_wil=1.763e-18, p_c=0.2500, 95% CI [-0.1502, -0.0041])
- `NeuralBTSP_Standalone vs CATCH` [test_fpr]: diff=-0.0985 (cand=0.0082, base=0.1067, n=131, p_wil=8.712e-20, p_c=0.2500, 95% CI [-0.1431, -0.0170])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [exact_pauc_05]: diff=+0.3421 (cand=0.8551, base=0.5131, n=131, p_wil=2.878e-20, p_c=0.5000, 95% CI [-0.0200, +0.4275])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [exact_pauc_01]: diff=+0.3724 (cand=0.6309, base=0.2585, n=131, p_wil=3.915e-18, p_c=0.5000, 95% CI [-0.0623, +0.4579])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [event_recall]: diff=+0.2374 (cand=0.6848, base=0.4473, n=131, p_wil=3.646e-10, p_c=0.5000, 95% CI [-0.0917, +0.3115])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [f1]: diff=+0.0043 (cand=0.0615, base=0.0572, n=131, p_wil=3.754e-01, p_c=0.7500, 95% CI [-0.0548, +0.0405])
- `NeuralBTSP_Standalone vs PCA-LinPred-LN` [test_fpr]: diff=-0.0174 (cand=0.0082, base=0.0256, n=131, p_wil=1.282e-07, p_c=0.5000, 95% CI [-0.0249, +0.0039])

## 3. Onset-Delay (Early-64/128) & Duration-Stratified Analysis

| Suite | Model / Arm | Early64 ER | Early64 pAUC5 | Early128 ER | Early128 pAUC5 | Short ER | Short pAUC5 | Med ER | Long ER | Point F1 | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| archive118 | NeuralBTSP_NoPlast_Standalone | 0.619 | 0.577 | 0.678 | 0.634 | 0.701 | 0.566 | 0.765 | 0.875 | 0.104 | 0.2277 |
| archive118 | NeuralBTSP_Standalone | 0.498 | 0.671 | 0.565 | 0.734 | 0.612 | 0.725 | 0.697 | 0.837 | 0.082 | 0.0372 |
| archive118 | Lite_RelTrans | 0.461 | 0.568 | 0.578 | 0.662 | 0.489 | 0.578 | 0.714 | 0.856 | 0.062 | 0.0942 |
| archive118 | Lite_ZCA_Softmax | 0.470 | 0.525 | 0.568 | 0.621 | 0.463 | 0.495 | 0.710 | 0.864 | 0.068 | 0.1039 |
| archive118 | PCA3H_RelTrans | 0.314 | 0.428 | 0.368 | 0.482 | 0.370 | 0.357 | 0.567 | 0.600 | 0.043 | 0.0740 |
| archive118 | TCNObs3H_RelTrans | 0.487 | 0.421 | 0.554 | 0.500 | 0.545 | 0.382 | 0.637 | 0.841 | 0.136 | 0.1968 |
| prospective131 | NeuralBTSP_NoPlast_Standalone | 0.413 | 0.515 | 0.556 | 0.667 | 0.484 | 0.646 | 0.712 | 0.791 | 0.086 | 0.0144 |
| prospective131 | NeuralBTSP_Standalone | 0.394 | 0.539 | 0.548 | 0.695 | 0.477 | 0.676 | 0.706 | 0.808 | 0.061 | 0.0082 |

## 4. Weak-Coupling & Univariate Failure-Mode Audit

Neither Archive-118 (`K in [9, 55]`) nor Prospective-131 (`K in [2, 72]`) contains native `K=1` streams; `MITDB` and `SVDB` (`K=2`) test minimal single-peer coupling, `Daphnet` (`K=9`) tests weak/regime-switching coupling, and `metro` (`K=5` in `dev19` plus an explicit `K=1` single-channel slice) tests the univariate causal EMA path.

### archive118: `w_skill_r2` Stratification & Correlations
- `low_lt_0.15` (n=23): pAUC@5%=0.872, ER=0.693, F1=0.039, FPR=0.0206, Early64=0.443, eta=0.060, delta_pAUC=+0.018, delta_FPR=-0.0315
- `mid_0.15_0.50` (n=15): pAUC@5%=0.845, ER=0.796, F1=0.045, FPR=0.0650, Early64=0.527, eta=0.109, delta_pAUC=+0.022, delta_FPR=-0.1372
- `high_ge_0.50` (n=80): pAUC@5%=0.809, ER=0.677, F1=0.101, FPR=0.0367, Early64=0.508, eta=0.153, delta_pAUC=+0.135, delta_FPR=-0.2463
- Corr(`w_skill_r2`, `exact_pauc_05`): Spearman r=-0.011 (p=9.03e-01), Pearson r=-0.005
- Corr(`w_skill_r2`, `event_recall`): Spearman r=-0.025 (p=7.92e-01), Pearson r=+0.019
- Corr(`w_skill_r2`, `f1`): Spearman r=+0.337 (p=1.88e-04), Pearson r=+0.287
- Corr(`w_skill_r2`, `early64_er_op`): Spearman r=+0.119 (p=2.01e-01), Pearson r=+0.097
- Corr(`w_skill_r2`, `test_fpr`): Spearman r=+0.066 (p=4.77e-01), Pearson r=-0.021
- Corr(`w_skill_r2`, `delta_pauc_05`): Spearman r=+0.250 (p=6.46e-03), Pearson r=+0.300
- Corr(`w_skill_r2`, `delta_fpr`): Spearman r=-0.199 (p=3.11e-02), Pearson r=-0.268

### prospective131: `w_skill_r2` Stratification & Correlations
- `low_lt_0.15` (n=9): pAUC@5%=0.841, ER=0.618, F1=0.031, FPR=0.0084, Early64=0.300, eta=0.042, delta_pAUC=+0.035, delta_FPR=-0.0028
- `mid_0.15_0.50` (n=50): pAUC@5%=0.893, ER=0.730, F1=0.069, FPR=0.0084, Early64=0.499, eta=0.068, delta_pAUC=+0.016, delta_FPR=-0.0060
- `high_ge_0.50` (n=72): pAUC@5%=0.830, ER=0.662, F1=0.060, FPR=0.0081, Early64=0.332, eta=0.107, delta_pAUC=+0.049, delta_FPR=-0.0066
- Corr(`w_skill_r2`, `exact_pauc_05`): Spearman r=-0.037 (p=6.72e-01), Pearson r=-0.276
- Corr(`w_skill_r2`, `event_recall`): Spearman r=-0.083 (p=3.48e-01), Pearson r=-0.155
- Corr(`w_skill_r2`, `f1`): Spearman r=-0.164 (p=6.16e-02), Pearson r=-0.085
- Corr(`w_skill_r2`, `early64_er_op`): Spearman r=-0.168 (p=5.50e-02), Pearson r=-0.157
- Corr(`w_skill_r2`, `test_fpr`): Spearman r=+0.033 (p=7.06e-01), Pearson r=-0.025
- Corr(`w_skill_r2`, `delta_pauc_05`): Spearman r=+0.101 (p=2.49e-01), Pearson r=+0.127
- Corr(`w_skill_r2`, `delta_fpr`): Spearman r=+0.021 (p=8.12e-01), Pearson r=-0.120

### Metro (`dev19` K=5 and Explicit K=1 Causal EMA Slice)
- `metro:traffic-volume` [LJEPA_Base]: pAUC@5%=0.040, ER=0.000, F1=0.000, FPR=0.0044, w_skill_r2=0.000, eta=0.000
- `metro:traffic-volume` [NeuralBTSP_Standalone]: pAUC@5%=0.023, ER=0.000, F1=0.000, FPR=0.0006, w_skill_r2=0.425, eta=0.064
- `metro:traffic-volume[ch0_K1]` [NeuralBTSP_NoPlast_Standalone]: pAUC@5%=0.000, ER=0.000, F1=0.000, FPR=0.0109, w_skill_r2=0.000, eta=0.000
- `metro:traffic-volume[ch0_K1]` [NeuralBTSP_Standalone]: pAUC@5%=0.000, ER=0.000, F1=0.000, FPR=0.0031, w_skill_r2=0.000, eta=0.025
