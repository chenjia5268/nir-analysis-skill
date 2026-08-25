# Within-category spectral variability

Use this optional analysis to quantify dispersion among spectra from the same class, batch, sample state or material category. It assesses variability in the analysed records; it is not a strict instrument-repeatability test unless measurement conditions and the physical sample are controlled accordingly.

## STD RMS

For a category with \(N\) spectra and \(p\) wavelengths, the unnormalised standard deviation of the root mean square residual (STD RMS) is:

\[
\operatorname{STD\ RMS}=\sqrt{\frac{\sum_{j=1}^{N}\sum_{i=1}^{p}(y_{ij}-\bar y_i)^2}{p(N-1)}}.
\]

Here, \(y_{ij}\) is the signal at wavelength \(i\) in spectrum \(j\), and \(\bar y_i\) is the category mean at wavelength \(i\). Lower values denote lower overall within-category spectral dispersion. Record the signal representation and whether raw or transformed spectra were used.

## Required workflow

1. Define the grouping variable and ensure that every category contains enough comparable records.
2. Calculate one STD RMS value for each category and condition; retain category identifiers and record counts.
3. Summarise condition-level results from the category-level values (for example, median and interquartile range). Do not instead pool records from different categories.
4. If two states are matched within categories, use a paired comparison such as a two-sided paired Wilcoxon signed-rank test. Set and report the significance threshold before inference, and report exact P values.
5. Display paired category values with connecting lines and condition-level summaries. State that the comparison is within instrument when ranges, signal scales or optical configurations differ.

## Interpretation boundaries

- A reduction after a sample-preparation step supports lower spectral dispersion within the evaluated dataset; it does not alone establish a causal instrument-design advantage.
- Do not compare absolute STD RMS values between instruments without an explicitly justified harmonised spectral domain and signal scale.
- If a category moves in the opposite direction, retain and report the exception rather than describing the effect as universal.

## Literature basis

- Martínez, M. L., Garrido-Varo, A., De Pedro, E. & Sánchez, L. *J. Near Infrared Spectrosc.* **6**, A313–A320 (1998): RMS-statistic framework for sample heterogeneity.
- Turgut, S. S. *et al.* *Food Control* **142**, 109260 (2022): example of RMS-derived spectral variability reporting for tea NIR measurements.
