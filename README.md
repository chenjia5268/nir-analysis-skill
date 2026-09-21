# NIR-analysis

NIR-analysis is a domain-specific Agent Skill for near-infrared (NIR) spectral analysis. It translates researcher-defined analytical tasks into an organised chemometric workflow while preserving essential data checks, validation boundaries, parameter decisions and analysis outputs.

It is a workflow implementation rather than a new chemometric algorithm. Researchers define the analytical question, candidate methods, parameter-search ranges and evaluation criteria; the Skill then helps inspect data, execute the specified analyses and generate traceable figures and tables.

## What's new

### v1.1.0

- Added a pre-modelling validation-structure check for classification tasks.
- When source-batch metadata are unavailable or insufficient, the Skill requests clarification rather than inferring batch relationships from spectra or class labels.
- When confirmed metadata show that each class originates from a single source batch, the Skill identifies class–batch confounding and states that batch-independent closed-set classification validation is infeasible.
- Clarified the reporting scope for record- or subsample-level stratified validation.

## Scope

The Skill supports NIR classification, regression and exploratory analysis, including:

- inspection of spectral coordinates, axis direction, signal representation and metadata;
- verification of wavelength versus wavenumber, and reflectance versus absorbance;
- preprocessing selection and parameter management;
- calibration/validation partitioning and cross-validation-aware model optimisation;
- stratified classification validation, group-aware cross-validation and nested candidate selection;
- PLS/PLS-DA, RBF-SVC, PLSR and RBF-SVR workflows, with additional supported model families where appropriate;
- classification and regression performance reporting;
- PCA, VIP, variable importance and within-category spectral-variability assessment;
- spectra, PCA, confusion-matrix, prediction, residual and paired-variability visualisation;
- decision logging and export of selected settings and results.

The Skill does not replace experimental design, reference-method verification, domain interpretation, literature appraisal or author responsibility for scientific claims.

## Core safeguards

NIR-analysis is designed to require or record the following checks before a result is interpreted:

1. Verify the spectral coordinate unit and direction for every instrument or spectral block.
2. Record whether spectra are raw, replicate-averaged, converted or preprocessed.
3. Confirm reflectance storage convention before conversion to absorbance; a converted representation is treated as a new analysis branch.
4. Establish the modelling target, experimental unit, calibration/validation split and primary optimisation metric before supervised optimisation.
5. Select preprocessing and model parameters using calibration data or inner folds only; keep the final validation set locked.
6. Report complete classification or regression metrics rather than relying on a single generic “accuracy” value.
7. State interpretation limits when results concern sample heterogeneity, within-category variability, instrument transfer or non-independent replicates.

## Example natural-language tasks

- “Inspect this NIR workbook. Confirm whether the spectral axis is wavelength or wavenumber, whether the values are reflectance or absorbance, and identify replicate records before modelling.”
- “Use only the calibration set to compare raw spectra, SNV, MSC and SNV+SG first derivative. Optimise PLSR and RBF-SVR by four-fold cross-validation and retain the validation set for final moisture prediction.”
- “Classify sample origin with PLS-DA and RBF-SVC. Report accuracy, balanced accuracy, macro precision, macro recall, macro F1 and confusion matrices on the locked validation set.”
- “Compare within-category spectral dispersion before and after grinding using STD RMS. Calculate one value per category, use a paired test within each instrument and do not compare absolute values across instruments.”
- “Export English SVG figures using the project’s approved font, panel-label convention, colour semantics and axis style.”

## Repository layout

```text
.agents/skills/nir-analysis/
├── SKILL.md                         # workflow instructions
├── agents/openai.yaml               # client-facing Skill metadata
├── references/                      # parameter, validation and variability guidance
└── scripts/nir_library/             # reusable analysis modules
```

The portable Skill is contained in `.agents/skills/nir-analysis/`. Repository-root files provide dependency, citation and licensing information.

## Installation

NIR-analysis targets Python 3.10--3.13, which are included in the repository's continuous-test matrix. A dedicated environment is recommended.

Clone this repository and copy or link `.agents/skills/nir-analysis/` into a Skill directory supported by your Agent client. Clients that scan `.agents/skills/` can discover the Skill directly from a cloned repository.

Create or activate a Python environment, then install the core runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

For development and testing:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest .agents/skills/nir-analysis/scripts/tests -q
```

Optional methods may require additional packages: `PyWavelets` for wavelet processing, `brukeropusreader` for OPUS files, `xgboost` or `lightgbm` for boosting, `shap` for SHAP interpretation, `seaborn` for optional styling, and `torch` for deep-learning models.

## Model-file security

Model bundles saved as `.joblib` or `.pkl` use Python object deserialization. Load only model files created by you or obtained from a trusted source. Do not open an untrusted model bundle merely to inspect its contents.

## Data and third-party-material policy

This repository intentionally contains **no** private spectra, experimental datasets, fitted models, manuscript files or generated project outputs. Do not commit any third-party raw or processed dataset, model file, figure or derived data table unless its licence explicitly permits redistribution and all attribution requirements have been met.

Public availability does not itself grant permission to redistribute a dataset. For public-dataset demonstrations, the default practice is to provide the original dataset citation and download link, while requiring users to download the data from the source repository under its own terms. If a public dataset is used in a paper or example, cite both the dataset record and any requested associated publication.

The following sources were used only as externally hosted examples during development and are **not** included in this repository:

- Tobacco NIR dataset: Chen *et al.*, Mendeley Data, DOI: [10.17632/9z7dgdtggk.1](https://doi.org/10.17632/9z7dgdtggk.1). The source record identifies the version used as CC BY 4.0; cite the record when using it.
- Milk transmittance NIR dataset: Diaz-Olivares *et al.*, Zenodo, DOI: [10.5281/zenodo.8263430](https://doi.org/10.5281/zenodo.8263430). Check the current record licence and terms before any redistribution.
- Corn multi-instrument NIR dataset: [Eigenvector Research data archive](https://eigenvector.com/resources/data-sets/#corn-sec). The archive provides the dataset for download; do not mirror the files or infer redistribution permission without an explicit licence from the provider.

## Citation

Please cite the version of the Skill used in a study. GitHub will render a “Cite this repository” panel from [CITATION.cff](CITATION.cff). Before the first public release, replace the contributor-group entry with the preferred author or organisation identity and add the final repository URL. Add an ORCID when available.

## License

The Skill is released under the [MIT License](LICENSE). Third-party dependencies and externally hosted datasets remain subject to their own licences and terms.
