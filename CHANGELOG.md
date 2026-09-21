# Changelog

All notable changes to NIR-analysis are documented in this file.

## [1.1.0] - 2026-09-21

### Added

- A validation-structure check before classification dataset partitioning and supervised model optimisation.
- A requirement to request clarification when available source-batch metadata cannot establish batch-level independence.
- Guidance to identify confirmed class–batch confounding and report when batch-independent closed-set classification validation is infeasible.

### Changed

- Clarified the scope and reporting of record- or subsample-level stratified validation.
- Clarified that source-batch relationships must not be inferred from spectra, class labels, acquisition times, measurement sessions, or replicate labels.
- Clarified that known related measurements should remain in the same data split.

## [1.0.0]

### Added

- Initial public release of the NIR-analysis Skill.
