Table 1: Baseline comparison (test split, mean ± std over seeds) — method = codeattn-hybrid
| Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |
|---|---|---|---|---|
| Baseline (RNN) | 0.3952 ± 0.0210 (n=3) | 0.8654 ± 0.0064 (n=3) | 0.2886 ± 0.0076 (n=3) | 0.5963 ± 0.0093 (n=3) |
| CodeAttn-Hybrid (attention + sum) | 0.4008 ± 0.0031 (n=3) | 0.8614 ± 0.0038 (n=3) | 0.2816 ± 0.0068 (n=3) | 0.6004 ± 0.0049 (n=3) |
| Δ (Method − Baseline) | +0.0056 | -0.0040 | -0.0069 | +0.0041 |

Table 2: Ablations on mortality (test split, mean ± std over seeds)
| Variant | AUPRC | AUROC | Params | Train s/run |
|---|---|---|---|---|
| CodeAttn-Hybrid (attention + sum) | 0.4008 ± 0.0031 (n=3) | 0.8614 ± 0.0038 (n=3) | 747,649 | 339 |
| Hybrid w/o attention (sum only) | 0.3031 ± 0.0254 (n=3) | 0.8296 ± 0.0159 (n=3) | 714,113 | 23 |
| CodeAttn (attention) | 0.3984 ± 0.0157 (n=3) | 0.8609 ± 0.0108 (n=3) | 743,425 | 339 |
| CodeAttn w/o attention (mean pool) | 0.2545 ± 0.0103 (n=3) | 0.8358 ± 0.0019 (n=3) | 709,953 | 27 |
| CodeAttn w/o code-type embedding | 0.4015 ± 0.0169 (n=3) | 0.8627 ± 0.0108 (n=3) | 743,425 | 328 |
| Baseline (RNN) | 0.3952 ± 0.0210 (n=3) | 0.8654 ± 0.0064 (n=3) | 1,716,609 | 36 |

Model selection (VALIDATION AUROC, mean ± std) — choose your method here, not from the test tables
| Model | Mortality val AUROC | Prolonged stay val AUROC |
|---|---|---|
| Baseline (RNN) | 0.8683 ± 0.0028 (n=3) | 0.5806 ± 0.0023 (n=3) |
| CodeAttn (attention) | 0.8628 ± 0.0064 (n=3) | 0.5853 ± 0.0038 (n=3) |
| CodeAttn w/o attention (mean pool) | 0.8419 ± 0.0116 (n=3) | — |
| CodeAttn w/o code-type embedding | 0.8591 ± 0.0064 (n=3) | — |
| CodeAttn-Hybrid (attention + sum) | 0.8618 ± 0.0158 (n=3) | 0.5944 ± 0.0057 (n=3) |
| Hybrid w/o attention (sum only) | 0.8379 ± 0.0091 (n=3) | — |
