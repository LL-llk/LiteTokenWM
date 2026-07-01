# Radial Diagnostics Schema

For each token:

```text
target_norm2 = sum_c(target^2) + eps
alpha = sum_c(pred * target) / target_norm2
parallel = alpha * target
tangent = pred - parallel
```

Reported metrics include H1-H8 NMSE, H1-H8 norm ratio, H1/H4/H6/H8 cosine similarity, H1/H4/H6/H8 radial alpha, H8 radial alpha p10/p50/p90, H8 parallel NMSE, H8 tangent energy ratio, H8 angular cosine mean, H8 pred-to-target norm ratio, H8 log norm error, and H8 token norm MSE.

For calibrated TokenLite, base/raw/blend diagnostics additionally report base/raw/blend H8 NMSE, base/raw/blend H8 norm ratio, raw-to-blend scale mean/p10/p50/p90, and base/raw/blend cosine to target. Scaling raw by BaseNormBlend does not materially change direction; if cosine stays low, the blend fixed amplitude but not representation direction.
