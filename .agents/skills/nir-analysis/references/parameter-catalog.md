# Parameter catalog

Use this catalog to propose parameters after a method is selected. Confirm actual accepted arguments in the reference code before execution. Values below are starting ranges, not universal scientific limits; narrow them using sample count, spectral resolution, wavelength count, class balance, compute budget, and domain knowledge.

## Contents

- [Search modes and adaptive constraints](#search-modes-and-adaptive-constraints)
- [Preprocessing](#preprocessing)
- [Splitting and validation](#splitting-and-validation)
- [Outliers, wavelength selection, and reduction](#outliers-wavelength-selection-and-reduction)
- [PLS-family and classical models](#pls-family-and-classical-models)
- [Boosting, ensembles, and deep learning](#boosting-ensembles-and-deep-learning)
- [Interpretation and deployment](#interpretation-and-deployment)

## Search modes and adaptive constraints

Offer fixed defaults, a user grid, a bounded recommended grid, random search, or sensitivity-only comparison. Offer Bayesian optimization only after confirming an available backend such as Optuna; it is not implemented by the original NIR modules.

Apply these caps before displaying ranges:

- Keep any odd smoothing window greater than `polyorder` and no larger than the spectral-variable count.
- Keep PLS/PCA components below the calibration sample rank and feature count.
- Keep `n_neighbors` below the smallest inner-training fold.
- Keep CV folds no larger than the smallest class or independent-group count when applicable.
- Fit every candidate transformation independently inside each training fold when it learns from samples or `y`.
- Prefer logarithmic grids for scale parameters such as `C`, `gamma`, ALS `lam`, and learning rate.

## Preprocessing

| Method                                                                          | Tunable parameters                      | Reference default         | Recommended starting candidates                                                                                 |
| ------------------------------------------------------------------------------- | --------------------------------------- | ------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Raw, SNV, RNV, continuum removal, min-max, vector, area, mean-center, autoscale | None                                    | Method-defined            | Execute directly or compare method against raw                                                                  |
| MSC                                                                             | `reference`                             | Calibration mean          | Calibration mean or a user-supplied representative reference; never derive it from test data                    |
| Savitzky-Golay smoothing                                                        | `window_length`, `polyorder`, `deriv`   | `11`, `2`, `0`            | Window `{5, 7, 9, 11, 15, 21}` adapted to resolution; order `{2, 3, 4}`; derivative `0`                         |
| Moving average                                                                  | `window_length`                         | `5`                       | `{3, 5, 7, 9, 11, 15}`                                                                                          |
| Gaussian smoothing                                                              | `sigma`                                 | `2.0`                     | `{0.5, 1, 1.5, 2, 3, 5}`                                                                                        |
| Wavelet denoising                                                               | `wavelet`, `level`, `mode`, `threshold` | `db4`, auto, `soft`, auto | Wavelet `{db2, db4, db6, sym4}`; level `1..min(5, maximum)`; mode `{soft, hard}`; threshold auto or user values |
| ALS baseline                                                                    | `lam`, `p`, `n_iter`                    | `1e5`, `0.01`, `10`       | `lam={1e3,1e4,1e5,1e6,1e7}`; `p={0.001,0.005,0.01,0.05,0.1}`; iterations `{10,20,50}`                           |
| airPLS/arPLS baseline                                                           | `lam`, `max_iter`; arPLS `ratio`        | `1e5`, `50`; `1e-6`       | `lam={1e3,1e4,1e5,1e6,1e7}`; iterations `{20,50}`; ratio `{1e-4,1e-6}`                                          |
| SNIP baseline                                                                   | `max_half_window`                       | `40`                      | `{10,20,40,80}` capped below half the spectral-variable count                                                   |
| Polynomial baseline                                                             | `polyorder`, `regions`                  | `2`, all variables        | Order `{1,2,3,4,5}`; regions chosen from chemically justified baseline intervals                                |
| Detrend                                                                         | `order`                                 | `1`                       | `{1,2}`                                                                                                         |
| Norris derivative                                                               | `gap`, `segment_width`                  | `1`, `3`                  | Gap `{1,2,3,5,7}`; segment width `{3,5,7,9,11}`                                                                 |
| SG derivative                                                                   | `window_length`, `polyorder`, `deriv`   | `11`, `2`, `1`            | Window `{7,9,11,15,21}`; order `{2,3,4}`; derivative `{1,2}` with valid combinations                            |
| Second derivative                                                               | `method`, window/order or gap/segment   | `sg`, `11`, `3`, `2`, `3` | Method `{sg,norris}`; use the corresponding ranges above                                                        |
| Gradient derivative                                                             | `deriv`                                 | `1`                       | `{1,2}`                                                                                                         |
| OSC                                                                             | `n_components`                          | `1`                       | `1..min(5, rank)`; optimize only inside calibration folds                                                       |
| EPO                                                                             | `n_components`, external matrix `E`     | `1`, required             | `1..min(10, rank(E))`; require the user to confirm the external-variation design                                |

For a sequence, expose every step and its order. Show the Cartesian candidate count; recommend staged or random search when it is excessive.

## Splitting and validation

| Method                           | Tunable parameters                          | Reference default            | Recommended starting candidates                                                                                       |
| -------------------------------- | ------------------------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Kennard-Stone                    | `test_size`                                 | `0.30`                       | `{0.20,0.25,0.30}`; usually choose a value rather than optimize it                                                    |
| SPXY                             | `test_size`                                 | `0.30`                       | `{0.20,0.25,0.30}`; uses `y`, so treat the split as part of study design                                              |
| Random split                     | `test_size`, `stratify`, `random_state`     | `0.30`, false, none          | Size `{0.20,0.25,0.30}`; stratify classification; fixed seed such as `42`                                             |
| Continuous-target binned split   | `test_size`, `n_bins`, `random_state`       | `0.20`, `5`, `42`            | Bins `{3,5,7,10}` reduced until every bin can be split; use only as a split-design aid, never to transform the target |
| Spectral-cluster split           | `test_size`, `n_clusters`, `random_state`   | `0.20`, `5`, `42`            | Clusters `{3,5,7,10}` capped by sample count; verify train/test cluster coverage after splitting                      |
| Venetian blinds                  | `n_folds`, `shuffle`, `random_state`        | `5`, false, none             | Folds `{3,5,7,10}` subject to sample count; shuffle only with justification                                           |
| K-fold / repeated / nested / LOO | `n_folds`, `n_repeats`, `inner_folds`, seed | `5`, `5`, `3`, none          | Outer `{5,10}`; inner `{3,5}`; repeats `{3,5,10}`; fixed seed                                                         |
| Group-aware validation           | `groups`, folds, shuffle, seed              | Explicit group column        | Use `nir_model_evaluate.cross_validate`; folds `{3,5,10}` capped by independent groups; preserve all replicates together |

Do not optimize a test ratio by selecting whichever produces the best test score. Treat split design as a researcher choice or assess robustness across repeated prespecified splits.

## Outliers, wavelength selection, and reduction

| Method             | Tunable parameters                                                                  | Reference default                                 | Recommended starting candidates                                                                                   |
| ------------------ | ----------------------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Robust Mahalanobis | `threshold`                                                                         | `3.0`                                             | `{2.5,3.0,3.5,4.0}`; present flagged samples before removal                                                       |
| Isolation Forest   | `contamination`, seed                                                               | `auto`, `42`                                      | `auto` or bounded expected fractions such as `{0.01,0.025,0.05,0.10}`; diagnose only before any confirmed removal |
| CARS               | `n_features`, `n_mc_runs`, `n_components`, `mc_ratio`, seed                         | `20`, `50`, `10`, `0.8`, none                     | Features from domain-appropriate counts; runs `{30,50,100}`; components `2..min(20,rank)`; ratio `{0.7,0.8,0.9}`  |
| VIP selection      | `n_features` or `threshold`, `n_components`                                         | `20` or `1.0`, `10`                               | Threshold `{0.8,1.0,1.2,1.5}` or candidate feature counts; components `2..min(20,rank)`                           |
| SPA                | `n_features`, seed                                                                  | `20`, none                                        | Feature counts such as `{5,10,20,30,50}` capped by variables                                                      |
| UVE                | `n_features`, `n_components`, `n_folds`, `noise_scale`, seed                        | `20`, `10`, `5`, `1.0`, none                      | Components `2..min(20,rank)`; folds `{3,5,10}`; noise `{0.5,1,2}`                                                 |
| Genetic algorithm  | `n_features`, population, generations, crossover, mutation, components, folds, seed | `20`, `50`, `100`, `0.8`, `0.05`, `10`, `3`, none | Population `{30,50,100}`; generations `{50,100,200}`; crossover `{0.6,0.8,0.9}`; mutation `{0.01,0.05,0.1}`       |
| PCA                | `n_components`, `scale`                                                             | `5`, false                                        | Integer components or explained-variance targets `{0.90,0.95,0.99}` after adaptation; scale `{false,true}`        |

Supervised selectors must be refitted within inner folds. Never select wavelengths on the full dataset before validation.

## PLS-family and classical models

| Method        | Tunable parameters                                                     | Reference default            | Recommended starting candidates                                                                                    |
| ------------- | ---------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| PLSR          | `n_components`, `scale`                                                | `10`, true                   | Components `1..min(20,rank)`; scale `{true,false}`                                                                 |
| PLS-DA        | `n_components`, `scale`, binary threshold                              | `10`, true, `0.5`            | Components `1..min(20,rank)`; threshold `{0.3,0.4,0.5,0.6,0.7}` for binary tasks                                   |
| PCR           | `n_components`, `scale`, `whiten`                                      | `10`, true, false            | Components `1..min(30,rank)`; scale/whiten `{false,true}`                                                          |
| OPLS          | predictive components, `n_orthogonal`, `scale`                         | `10`, `1`, true              | Predictive `1..min(15,rank)`; orthogonal `{1,2,3,5}`                                                               |
| SVR/SVC       | `kernel`, `C`, `gamma`; SVR `epsilon`; SVC class weighting/probability | sklearn defaults             | Kernel `{linear,rbf,poly}`; `C=10^-3..10^3`; gamma `{scale,auto,10^-4..10^0}`; epsilon `{0.01,0.05,0.1,0.2}`       |
| Random forest | trees, depth, features, leaf size, class weighting, seed               | trees `100`                  | Trees `{100,300,500,1000}`; depth `{None,5,10,20}`; features `{sqrt,0.3,0.5,1.0}`; leaf `{1,2,5,10}`               |
| k-NN          | neighbors, weights, metric, Minkowski `p`                              | `5`, uniform, minkowski, `2` | Neighbors odd values `3..min(25,fold cap)`; weights `{uniform,distance}`; metric `{euclidean,manhattan,minkowski}` |

Scale data inside folds for distance- and margin-based models unless the selected preprocessing already establishes the intended scale.

## Boosting, ensembles, and deep learning

| Method      | Tunable parameters                                                                     | Reference default                                            | Recommended starting candidates                                                                                            |
| ----------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| XGBoost     | trees, depth, learning rate, subsample, column sample, regularization                  | backend defaults                                             | Trees `{100,300,500}`; depth `{2,3,5,7}`; rate `{0.01,0.03,0.1,0.2}`; subsample/columns `{0.6,0.8,1.0}`                    |
| LightGBM    | trees, leaves, depth, learning rate, child samples, feature/bagging fraction           | backend defaults                                             | Trees `{100,300,500}`; leaves `{7,15,31,63}`; rate `{0.01,0.03,0.1}`; fractions `{0.6,0.8,1.0}`                            |
| Ensemble    | member models, `method`, optional weights                                              | average                                                      | Regression `{average,weighted}` after adaptation; classification `{soft_voting}`; select members using out-of-fold results |
| CNN1D       | outputs, dropout plus training settings                                                | outputs `1`, dropout `0.3`                                   | Dropout `{0.1,0.3,0.5}`; architecture changes require explicit code adaptation                                             |
| ResNet1D    | channel layout, outputs plus training settings                                         | built-in channels                                            | Compare built-in layout with one or two bounded alternatives only when sample size supports it                             |
| Autoencoder | `latent_dim`, epochs, learning settings                                                | `16`, `50`                                                   | Latent `{8,16,32,64}` capped by variables; epochs `{50,100,200}`                                                           |
| Training    | epochs, learning rate, batch, validation fraction, early stopping, LR schedule, device | `100`, `1e-3`, `32`, `0.2`, `10`, patience `5`, factor `0.5` | Rate `{1e-4,3e-4,1e-3,3e-3}`; batch `{16,32,64}`; patience `{10,20}`; use early stopping                                   |

Require an explicit trial or time budget for boosting and deep learning. Preserve validation data and report failed or stopped trials.

## Interpretation and deployment

| Method                 | Tunable parameters                                           | Reference default             | Recommended starting candidates                                                                            |
| ---------------------- | ------------------------------------------------------------ | ----------------------------- | ---------------------------------------------------------------------------------------------------------- |
| SHAP                   | explainer method, background/sample size, displayed features | auto, backend-dependent, `20` | Method `{auto,tree,linear,kernel}` as compatible; display `{10,20,30}`; bound expensive background samples |
| VIP display            | threshold, top wavelengths                                   | `1.0`, `10`                   | Threshold `{0.8,1.0,1.2,1.5}`; top `{10,20,30}`                                                            |
| Permutation importance | repeats, metric, seed, top features                          | `10`, `r2`, `42`, `20`        | Repeats `{10,20,30,50}`; metric matched to task; fixed seed                                                |
| Coefficients           | normalization/input, top features                            | model-dependent, `15`         | Top `{10,15,20,30}`; confirm coefficient scale interpretation                                              |
| Prediction interval    | confidence alpha, bootstrap count                            | `0.05`, `100`                 | Alpha `{0.01,0.05,0.10}`; bootstrap `{100,500,1000}`                                                       |
| Drift detection        | method, reference statistics, threshold if adapted           | residual                      | Compare supported residual/statistical methods after inspecting implementation                             |
| Recursive PLS          | components, retain old data                                  | current/none, true            | Components from accepted PLS model; retain `{true,false}` with explicit forgetting rationale               |
| JIT learning           | neighbors, local method, local-model parameters              | `30`, `pls`                   | Neighbors `{10,20,30,50,100}` capped by calibration size; tune local PLS components inside local data      |
