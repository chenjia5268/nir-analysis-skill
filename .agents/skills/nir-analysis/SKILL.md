---
name: nir-analysis
description: Analyze near-infrared spectra through guided, streamlined, or autonomous workflows. Use when a user supplies spectra or an NIR dataset and wants to inspect data, choose preprocessing, select classification or regression, split calibration and test data, optimize parameters, select wavelengths or dimensions, build models, evaluate, interpret, visualize, or export results. Adapt methods and interaction cadence to the data, scientific validity, and the user's stated preferences.
---

# Analyze NIR spectra

Use the bundled NIR method library as reference code. Do not force the analysis through a fixed schema, pipeline, CLI, intermediate representation, or report template.

## Match the interaction cadence

1. Inspect the supplied file before asking methodological questions.
2. Follow the user's requested cadence. If none is stated, infer the least disruptive suitable mode:
   - **Guided:** present the current stage's choices and parameter checkpoint, then wait.
   - **Streamlined:** execute accepted or recommended choices, report the result, and list next-stage options with “reject and rerun” last; do not add a separate acceptance question.
   - **Autonomous:** use the recommended valid choice and continue through the requested analysis without routine confirmation.
3. Always pause for unresolved structural ambiguity, a choice that would materially change the scientific question, leakage or invalid-inference risk, destructive removal, or authority beyond the user's request.
4. Show compact checkpoints at useful boundaries: what ran, candidates tested, selection criterion, data shape before and after, warnings, and diagnostics needed for the next decision.

Do not choose a method merely because it is a common default. In guided mode, do not ask the user to decide several future stages in one message. Permit method comparisons and backtracking, and recompute downstream results after a changed decision.

After every result, assess whether the current method, validation structure, or presentation remains suitable. The Agent may propose or use a more appropriate structure based on the observed data and diagnostics when the user's cadence permits it. Explain the reason, record the change, preserve locked-test and fold integrity, and never silently substitute a scientifically different method. Handle dataset-specific conditions adaptively rather than encoding them as universal rules.

## Run a parameter checkpoint after every method choice

Read [parameter-catalog.md](references/parameter-catalog.md), then inspect the selected reference implementation's actual signature. Before execution, present a compact parameter table containing:

- parameter name and purpose;
- accepted type or values and hard constraints;
- reference-library default;
- data-adaptive feasible range;
- recommended fixed value or recommended search range with a brief reason.

In guided mode, ask the user to choose one parameter mode. In streamlined or autonomous mode, select the recommended bounded mode unless the user already specified another:

1. use reference-library defaults;
2. use the recommended fixed values;
3. enter one custom parameter set;
4. define a custom grid, range, or candidate list to optimize;
5. accept an Agent-proposed bounded search;
6. run a sensitivity comparison without automatically choosing a winner.

If the method has no meaningful tunable parameter, say so and execute according to the current cadence. For a preprocessing sequence, expose or record parameters for every step and preserve the selected order.

Before a search, show the total candidate count or trial budget, validation design, primary selection metric, tie-breaking rule, random seed, and rough computational cost. Require confirmation when a grid is large. Report all attempted candidates, failures, mean performance, variability, and the selected parameters; do not show only the winner.

For supervised performance-based optimization, determine the task, target, and split before optimizing preprocessing or variable-selection parameters. Use calibration data or inner folds only. Keep the final test set locked. Allow preliminary visual or unsupervised preprocessing comparison before task selection, but label it as non-predictive and do not call it optimized for model performance.

## Use the bundled implementation

Locate the self-contained method library at `<skill>/scripts/nir_library/`.

Read [library-map.md](references/library-map.md) to select the relevant module. Before executing a selected method, inspect the corresponding public function or class and its actual signature. Reuse or adapt the implementation instead of recreating an algorithm from memory. Load only modules needed for the current stage. Externally inspired methods must be independently implemented and tested; do not copy source code without confirmed license compatibility.

If the reference implementation cannot handle the file, parameter, grouping constraint, or requested method, explain the limitation and offer: adapt the code, use another installed library, or choose a different method. Never silently substitute a method.

## Manage data pragmatically

Choose temporary interfaces that fit the selected methods, normally a pandas DataFrame plus NumPy arrays or the library's `SpectrumCollection`. Preserve at minimum:

- spectral axis and unit;
- signal values and signal type;
- sample identity and replicate or group identity when available;
- target or class labels when selected;
- indices linking transformed rows to original samples.

Keep a lightweight decision log in the working output directory when files are being produced. Record the user's choices, parameters, random seeds, input paths, and resulting artifact paths. Do not require a predefined YAML or JSON contract.

## Follow the guided stages

### 0. Inspect the input

Detect the format, sheets or blocks, row/column orientation, spectral axis, metadata columns, missing values, duplicates, apparent replicates, targets, classes, and sample count. Use `nir-data-import` and `nir-core` where applicable.

Do not modify the source data. Ask only about ambiguous structural interpretations; otherwise show a short data summary and continue according to the current cadence.

For each instrument or spectral block, explicitly verify and record the spectral coordinate unit, axis direction, and evidence source (file metadata, instrument documentation, or user confirmation). Do not infer or reuse a unit across instruments solely from numeric column headers; pause when the unit is absent or ambiguous. Also record whether each spectrum is raw, cleaned, replicate-averaged, or preprocessed.

If reflectance is converted to absorbance, first confirm whether reflectance is stored as a fraction or percentage and record the conversion rule. Preserve the source representation. Treat the converted spectra as a new analysis branch: rerun preprocessing selection, optimisation and validation, and never combine its results with those from the prior representation.

### 1. Choose the analytical task

Establish regression, classification, exploratory/unsupervised analysis, anomaly detection, or preprocessing-only export. In guided mode present the choices; otherwise infer only when the target and intent are unambiguous. For supervised work, establish the response or class and verify label quality and sample counts.
### 2. Choose calibration/test splitting and optimization objective

#### Validation-structure check

Before dataset partitioning or supervised model optimisation, inspect the classification labels, sample identifiers and available source-batch metadata. Confirm the experimental units and grouping semantics with the researcher when necessary.

For classification, examine the number of independent source batches per class and assess whether the intended validation strategy can preserve all target classes in the training folds.

If source-batch metadata are unavailable, report that batch-level independence cannot be assessed and request clarification. If researcher-confirmed metadata show that each class corresponds to a single source batch, identify complete class–batch confounding and report that batch-independent closed-set classification validation is infeasible.

Record- or subsample-level stratified validation may proceed only after explicit researcher confirmation. When related-measurement groups are known, keep them together in the split. When batch structure remains unconfirmed, report the resulting performance as internal record-level closed-set discrimination, with batch-level independence unassessed; when one source batch per class is confirmed, report it as within-batch discrimination.

Save the diagnostic findings, validation scope, researcher confirmation and selected strategy before model development.

Consider applicable library choices: Kennard-Stone, SPXY, random split, target-bin stratification, spectral-cluster stratification, or Venetian-blinds cross-validation. Explain or record whether each uses `X`, `y`, randomness, or stratification, then choose according to the current cadence.

If replicates, batches, subjects, lots, instruments, or paired samples exist, require an explicit group definition. Use the group-aware cross-validation interface in `nir_model_evaluate.py`, or adapt a fixed calibration/test split so no group crosses the boundary. The standalone random split helpers do not preserve groups automatically; pause if the grouping interpretation is unresolved.

For supervised optimization, establish the primary metric and validation design now. Use this same locked design for later preprocessing, variable-selection, and model parameter searches unless the user changes it explicitly.

Define the primary ranking metric, variability criterion, and tie-breaking rule before selection. When candidates have the same reported performance under the stated criteria, report them as tied. A deterministic tie-breaker may select one representative workflow, but must not be described as evidence that it outperforms the tied alternatives.

### 3. Choose preprocessing and its parameters

Group the applicable options instead of dumping every function:

- scatter correction: SNV, MSC, RNV;
- smoothing: Savitzky-Golay, moving average, Gaussian, wavelet;
- baseline correction: ALS, polynomial, continuum removal, detrending;
- derivatives: Norris, Savitzky-Golay, second derivative, gradient;
- normalization or scaling: min-max, vector, area, mean centering, autoscaling;
- supervised or transfer-related: OSC, EPO.

Include raw/no preprocessing and preprocessing sequences as valid choices. After method selection, run the parameter checkpoint. After execution, show before/after spectra or summary statistics and follow the current cadence.

### 4. Choose optional outlier handling and variable processing

Treat outlier detection, wavelength selection, and dimensionality reduction as separate optional decisions. Present only applicable choices in guided mode:

- outliers: robust Mahalanobis or a user-requested diagnostic;
- wavelength selection: CARS, VIP, SPA, UVE, GA;
- dimensionality reduction: PCA;
- none.

Do not remove samples or variables until the user confirms both the method and the removal rule.
After each selected method, run a separate parameter checkpoint; do not combine outlier, wavelength-selection, and reduction parameters into one unstructured question.

### 5. Choose the model

For regression, offer applicable PLSR, PCR, OPLS, SVR, random forest, k-NN, XGBoost, LightGBM, ensemble, or deep-learning options. For classification, offer PLS-DA, SVC, random forest, k-NN, boosting, ensemble, CNN1D, or ResNet when dependencies and sample size permit.

Explain or record key tradeoffs and establish a model and tuning strategy according to the current cadence. Do not launch AutoML unless the user explicitly chooses it.
After model selection, run the parameter checkpoint even when the user previously accepted recommended parameters for preprocessing.

### 6. Choose evaluation

Establish the validation design and metrics according to the current cadence. Distinguish calibration, cross-validation, and untouched test performance. Offer regression metrics such as R2, RMSE, RMSEP/RMSECV, MAE, bias, SEP, RPD, and RER; offer classification metrics such as accuracy, balanced performance where available, precision, recall, F1, confusion matrix, and ROC-AUC.

For classification, state one primary model-selection metric in advance, but report a complete locked-test metric set: accuracy, balanced accuracy, macro precision, macro recall, and macro F1. Do not use “accuracy” as a generic label when referring to a different metric. Report the confusion matrix when class-specific errors matter.

For regression, distinguish calibration, cross-validation, and locked-test performance. Report R2 together with RMSECV (or CV-RMSE), RMSEP on the locked test set, MAE, bias, and RPD when the reference-value spread permits. Do not claim superior predictive precision from R2 alone; compare models under the same split and target scale.

Read [validation-guardrails.md](references/validation-guardrails.md) before executing supervised selection, tuning, or validation.
Treat fold count, repeat count, seed, primary metric, and comparison test as selectable parameters and run the parameter checkpoint for them.

### 7. Choose interpretation, visualization, and export

Offer only outputs relevant to the completed task: VIP, coefficients, permutation importance, SHAP, spectra plots, preprocessing comparison, predicted-versus-reference, residuals, component curves, confusion matrix, ROC, PCA scores, within-category spectral variability, training history, model saving, prediction, or drift checks.

For within-category spectral-variability assessment, read [spectral-variability.md](references/spectral-variability.md). Define whether the question concerns sample-state variability or strict repeatability before calculating. Compute dispersion separately for each category, then aggregate category-level statistics; do not pool different categories into one dispersion estimate. For paired states, compare matched categories within each instrument and do not interpret absolute values as cross-instrument performance comparisons unless the spectral range, signal scale and acquisition conditions have been harmonised.

Before plotting, verify the coordinate unit, axis direction, and data-processing level for every plotted block. Label instruments separately when their coordinate systems or units differ. State in the title, caption, or legend whether spectra are raw, cleaned, replicate-averaged, or preprocessed.

When any plot text contains Chinese, run `from nir_visualize import set_plot_font` and `set_plot_font(family="auto")` before creating the figure; do not apply this configuration to all-English plots.

When a project-specific figure style has been approved, reuse its font family, panel-label convention, colour semantics, marker and line styles, axis treatment, and requested output formats in later figures. Do not redesign an established visual contract unless the user requests it.

In guided mode ask which artifacts and formats are wanted. Otherwise produce the minimal artifacts required by the request and do not assume a fixed report layout.
For interpretation or deployment methods with tunable settings, such as SHAP background size, permutation repeats, VIP threshold, confidence level, bootstrap count, or JIT neighbor count, run the parameter checkpoint before execution.

## Communicate recommendations

Recommendations are advisory. State the reason in one or two sentences, identify assumptions, and keep every listed option selectable. If the user's choice risks leakage, invalid inference, or unstable estimates, explain the consequence before running it; proceed only after explicit confirmation and label the limitation in results.
