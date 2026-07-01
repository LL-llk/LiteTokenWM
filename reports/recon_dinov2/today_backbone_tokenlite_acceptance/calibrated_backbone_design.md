# Calibrated TokenLite Backbone Design

Candidate: `A3_tokenlite_calibrated_basenorm_g050`.

This is a calibrated TokenLite backbone. It is inference-safe but still indicates raw TokenLite amplitude calibration is imperfect.

## Formula

```text
base = A3_small_base_rollout(z_t, a_1:H)
raw = TokenLite_rollout(z_t, a_1:H)

n_raw = ||raw||
n_base = ||base||
n_new = (1 - gamma) * n_raw + gamma * n_base
out = raw * clamp(n_new / (n_raw + eps), 0.75, 1.50)

gamma = 0.50
```

## Interpretation

The base prediction is the A3-small branch inside the TokenLite model before the TokenLite adapter contribution. The raw prediction is the normal TokenLite output. BaseNormBlend changes only each token vector norm using model-produced quantities available at inference. It does not read the target latent, future ground truth, endpoint labels, planner scores, ranker outputs, CEM/MPC candidates, or image reconstruction signals.

## Risks

BaseNormBlend is still a calibration mechanism. It can fix amplitude without fixing direction, so radial alpha and angular/cosine diagnostics remain mandatory. It also adds a dependency on the base branch norm, so a native low-blend or no-blend TokenLite remains preferable if it passes the same gates.

## Acceptance

It can be accepted only if val and test agree, trajectory-level results do not collapse, hard subsets remain improved, action ablations stay positive, and all reproducibility artifacts are present. Planner/ranker/CEM/MPC remains untouched because this stage is still backbone validation only.
