# Validation guardrails

Apply these constraints without taking method choice away from the user.

1. Split by the independent experimental unit when replicates or related samples exist. If the selected library method cannot do this, disclose it and offer a group-aware implementation.
2. Fit supervised or data-dependent operations on calibration data only. This includes OSC, learned MSC references, outlier thresholds, scaling across samples, PCA, wavelength selection, and hyperparameter tuning.
3. Keep an untouched test set separate from model and preprocessing selection. If the user chooses cross-validation only, label results as internal validation.
4. When comparing methods or tuning parameters, recommend nested or otherwise properly separated validation. Do not report the best selection score as an unbiased final performance estimate.
5. Preserve all excluded samples and variables in the decision log with the selected rule and reason.
6. Refit the accepted workflow on the chosen final calibration data only after decisions are complete.

If a requested procedure violates one of these constraints, explain the likely bias, ask for explicit confirmation, and record the limitation. Do not silently repair or reinterpret the user's choice.
