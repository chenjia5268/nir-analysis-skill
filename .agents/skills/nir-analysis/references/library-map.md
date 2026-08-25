# NIR reference library map

Resolve all modules relative to `<skill>/scripts/nir_library/`.

| Stage                 | Module                   | Public reference interfaces                                                                                     |
| --------------------- | ------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Data representation   | `nir_core.py`            | `Spectrum`, `SpectrumCollection`, `load_spectrum`, `load_spectra`, `to_dataframe`, `from_dataframe`, `resample` |
| Import and validation | `nir_data_import.py`     | `import_csv`, `import_opus`, `import_jcamp`, `auto_import`, `validate_spectra`                                  |
| Preprocessing         | `nir_preprocessing.py`   | `get_preprocessing_options`, `apply_preprocessing`, individual functions and sklearn-style transformers         |
| Splitting             | `nir_dataset_split.py`   | `split`, `cross_val_indices`, `detect_outliers`, `get_split_options`                                            |
| Variables             | `nir_feature_select.py`  | `select_wavelengths`, `reduce_dimensions`, option discovery functions                                           |
| PLS family            | `nir_model_pls.py`       | PLSR, PLS-DA, PCR, OPLS builders and component optimization                                                     |
| Classical ML          | `nir_model_ml.py`        | SVM, random forest, k-NN, XGBoost, LightGBM, ensemble builders                                                  |
| Deep learning         | `nir_model_dl.py`        | CNN1D, ResNet1D, autoencoder, training and transfer functions                                                   |
| AutoML                | `nir_automl.py`          | templates, `auto_optimize`, `compare_pipelines`, `pipeline_report`                                              |
| Evaluation            | `nir_model_evaluate.py`  | regression/classification evaluation, cross-validation, model comparison                                        |
| Interpretation        | `nir_model_interpret.py` | SHAP, VIP, permutation importance, coefficients                                                                 |
| Visualization         | `nir_visualize.py`       | spectra, diagnostics, PCA, interpretation, and training plots                                                   |
| Deployment            | `nir_model_deploy.py`    | save/load, predict, drift detection, recursive PLS update, JIT learning                                         |
| Additional methods    | `nir_extended.py`        | reflectance transforms, airPLS/arPLS/SNIP baselines, Isolation Forest diagnostics, adaptive split helpers       |

## Loading pattern

Add `scripts/nir_library` to `sys.path`, import only the chosen module, and call its option-discovery function before presenting choices when one exists. Inspect the selected function's signature and implementation before execution because not all options share the same input type or fit semantics.

Use small adapters in the analysis output directory when two selected modules expose incompatible interfaces. Preserve sample indices, spectral-axis order, metadata, and fitted preprocessing state across the adapter. Fix the bundled library only for confirmed general defects, not to encode one dataset's special case.

## Known integration boundaries

- The split module provides Kennard-Stone, SPXY, random splitting, Venetian blinds, and robust Mahalanobis outlier detection; it does not provide group-aware splitting.
- OSC and EPO require extra supervised or transfer information.
- XGBoost, LightGBM, SHAP, wavelets, and deep learning may require optional dependencies.
- Feature-selection and preprocessing functions may accept arrays directly while modeling modules may return wrappers. Inspect actual return values instead of assuming a universal pipeline API.
