# Fast Uncertainty Classification Results

## Setup
- Noise type: `clean_label`
- Under-supported classes: `[4, 5]`
- Train size: `4000`
- Eval clean: `200`
- Eval aleatoric-like: `200`
- Eval epistemic-like: `200`
- DINOv2 backbone: `small`

## One-vs-Rest AUROC

| Signal | Aleatoric-like AUROC | Epistemic-like AUROC | OOD-like AUROC |
| --- | ---: | ---: | ---: |
| attribution_signed_split_dualxda | 0.4367 | 0.6539 | 0.4810 |
| attribution_participation_dualxda | 0.6113 | 0.4161 | 0.6104 |
| inverse_coherence_dualxda | 0.4250 | 0.7705 | 0.3236 |
| attribution_variance_dualxda | 0.4365 | 0.6915 | 0.3017 |
| inverse_mass_dualxda | 0.5738 | 0.3120 | 0.7102 |
| inverse_dominance_dualxda | 0.6087 | 0.2444 | 0.7348 |
| coherence_dualxda | 0.5749 | 0.2295 | 0.6764 |
| attribution_entropy_dualxda | 0.6230 | 0.4270 | 0.6156 |
| expected_entropy | 0.5693 | 0.4700 | 0.5975 |
| mutual_info | 0.5945 | 0.4699 | 0.5871 |
| inverse_logit_magnitude | 0.5727 | 0.4549 | 0.6123 |

## 3-Way Signal Classifier

| Signal set | Macro-F1 |
| --- | ---: |
| predictive_only | 0.2883 |
| attribution_only | 0.4331 |
| combined | 0.4494 |
