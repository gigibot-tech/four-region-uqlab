# Fast Uncertainty Classification Results

## Setup
- Noise type: `clean_label`
- Under-supported classes: `[4, 5]`
- Train size: `4200`
- Eval clean: `200`
- Eval aleatoric-like: `200`
- Eval epistemic-like: `200`
- DINOv2 backbone: `small`

## One-vs-Rest AUROC

| Signal | Aleatoric-like AUROC | Epistemic-like AUROC | OOD-like AUROC |
| --- | ---: | ---: | ---: |
| attribution_signed_split_dualxda | 0.7632 | 0.4318 | 0.3975 |
| attribution_participation_dualxda | 0.6663 | 0.4407 | 0.3615 |
| inverse_coherence_dualxda | 0.3650 | 0.4983 | 0.4412 |
| attribution_variance_dualxda | 0.5912 | 0.4966 | 0.4477 |
| inverse_mass_dualxda | 0.7211 | 0.4380 | 0.3774 |
| inverse_dominance_dualxda | 0.8520 | 0.3674 | 0.4198 |
| coherence_dualxda | 0.6350 | 0.5017 | 0.5588 |
| attribution_entropy_dualxda | 0.6257 | 0.4198 | 0.3705 |
| expected_entropy | 0.8397 | 0.2981 | 0.5298 |
| mutual_info | 0.5963 | 0.3245 | 0.7315 |
| inverse_logit_magnitude | 0.8328 | 0.3043 | 0.5391 |

## 3-Way Signal Classifier

| Signal set | Macro-F1 |
| --- | ---: |
| predictive_only | 0.4015 |
| attribution_only | 0.6079 |
| combined | 0.6263 |
