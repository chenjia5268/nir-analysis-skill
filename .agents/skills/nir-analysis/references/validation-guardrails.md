# Validation guardrails

Apply these constraints without taking method choice away from the user.

1. Before splitting a classification dataset, identify the classification label, intended independent prediction unit, and available physical/source-batch information. Confirm grouping semantics with the researcher when necessary; do not infer source-batch relationships from spectra, class labels, acquisition times, measurement sessions, or replicate labels.
2. If source-batch metadata are absent, incomplete, or unresolved, pause and request clarification. Record-wise stratified CV may proceed only after explicit acknowledgement that it is internal record-level closed-set validation and that batch-level independence is unassessed.
3. If any closed-set class has fewer than two independent source batches, report that batch-independent closed-set validation is infeasible. Do not use leave-one-class/product-out CV as a closed-set classification performance score. When independent source batches are available, use a group-aware split that keeps all records from a batch together and retains every class in each training fold.
4. Split by the independent experimental unit when replicates or related samples exist. If the selected library method cannot do this, disclose it and offer a group-aware implementation.
5. Fit supervised or data-dependent operations on calibration data only. This includes OSC, learned MSC references, outlier thresholds, scaling across samples, PCA, wavelength selection, and hyperparameter tuning.
6. Keep an untouched test set separate from model and preprocessing selection. If the user chooses cross-validation only, label results as internal validation.
7. When comparing methods or tuning parameters, recommend nested or otherwise properly separated validation. Do not report the best selection score as an unbiased final performance estimate.
8. Preserve all excluded samples and variables in the decision log with the selected rule and reason.
9. Refit the accepted workflow on the chosen final calibration data only after decisions are complete.

If a requested procedure violates one of these constraints, explain the likely bias, ask for explicit confirmation, and record the limitation. Do not silently repair or reinterpret the user's choice.
