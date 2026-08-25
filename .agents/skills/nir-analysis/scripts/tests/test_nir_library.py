from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")

LIBRARY = Path(__file__).resolve().parents[1] / "nir_library"
sys.path.insert(0, str(LIBRARY))

from nir_core import Spectrum, SpectrumCollection
from nir_data_import import validate_spectra
from nir_extended import (
    absorbance_to_reflectance,
    airpls_baseline,
    arpls_baseline,
    binned_stratified_split,
    isolation_forest_outliers,
    kmeans_stratified_split,
    kubelka_munk,
    reflectance_to_absorbance,
    snip_baseline,
)
from nir_automl import _PLSDAWrapper, auto_optimize, pipeline_report
from nir_model_evaluate import (
    _make_cv_splits,
    cross_validate,
    evaluate_classification,
    evaluate_regression,
)
from nir_model_pls import PLSDAModel, PLSRModel
from nir_preprocessing import (
    AutoScaleTransformer,
    MeanCenterTransformer,
    auto_scale,
    mean_center,
    msc,
    sg_derivative,
    snv,
)
from nir_visualize import plot_vip_scores


class TestImports(unittest.TestCase):
    def test_every_library_module_imports(self):
        optional_dependencies = {"nir_model_dl": "torch"}
        modules = [p.stem for p in LIBRARY.glob("nir_*.py")]
        for module in modules:
            with self.subTest(module=module):
                dependency = optional_dependencies.get(module)
                if dependency and importlib.util.find_spec(dependency) is None:
                    with self.assertRaisesRegex(ImportError, dependency):
                        importlib.import_module(module)
                else:
                    importlib.import_module(module)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.X = np.array(
            [[1.0, 3.0, 8.0, 4.0], [2.0, 7.0, 4.0, 9.0], [5.0, 2.0, 6.0, 3.0]]
        )

    def test_snv_is_per_spectrum(self):
        result = snv(self.X)
        np.testing.assert_allclose(result.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(result.std(axis=1), 1.0, atol=1e-12)

    def test_mean_center_and_autoscale_are_per_variable(self):
        centered = mean_center(self.X)
        scaled = auto_scale(self.X)
        np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), 1.0, atol=1e-12)

    def test_fitted_transformers_use_training_statistics(self):
        test = self.X + 10.0
        mc = MeanCenterTransformer().fit(self.X)
        scaler = AutoScaleTransformer().fit(self.X)
        np.testing.assert_allclose(mc.transform(test), test - self.X.mean(axis=0))
        np.testing.assert_allclose(
            scaler.transform(test),
            (test - self.X.mean(axis=0)) / self.X.std(axis=0),
        )

    def test_msc_collection_is_fitted_jointly(self):
        axis = np.arange(self.X.shape[1], dtype=float)
        collection = SpectrumCollection(
            [Spectrum(axis, row, {"id": i}) for i, row in enumerate(self.X)]
        )
        expected = msc(self.X)
        actual = np.vstack([s.y for s in msc(collection)])
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertFalse(np.allclose(actual, self.X))

    def test_sg_derivatives_match_scipy_reference(self):
        for derivative in (1, 2):
            with self.subTest(derivative=derivative):
                expected = savgol_filter(
                    self.X, window_length=3, polyorder=2, deriv=derivative, axis=1
                )
                actual = sg_derivative(
                    self.X, window_length=3, polyorder=2, deriv=derivative
                )
                np.testing.assert_allclose(actual, expected, atol=1e-12)


class TestModelsAndMetrics(unittest.TestCase):
    def test_plsr_scale_false_matches_sklearn(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(30, 7)) * np.array([1, 10, 100, 1, 0.1, 5, 50])
        y = X @ np.array([1.0, -0.2, 0.03, 0.4, -2.0, 0.1, 0.02])
        ours = PLSRModel(n_components=3, scale=False).fit(X, y)
        reference = PLSRegression(n_components=3, scale=False).fit(X, y)
        np.testing.assert_allclose(ours.predict(X), reference.predict(X).ravel(), atol=1e-10)

    def test_plsda_components_not_limited_by_class_count(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(40, 10))
        y = np.array([0, 1] * 20)
        model = PLSDAModel(n_components=5, scale=False).fit(X, y)
        self.assertEqual(model.n_components_, 5)

    def test_automl_plsda_components_not_limited_by_class_count(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(40, 10))
        y = np.array([0, 1] * 20)
        model = _PLSDAWrapper(n_components=5).fit(X, y)
        self.assertEqual(model.n_components_, 5)

    def test_balanced_accuracy_is_explicit(self):
        result = evaluate_classification(
            np.array([0, 0, 0, 1]),
            np.array([0, 0, 0, 0]),
        )
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)

    def test_classification_cross_validation_is_stratified(self):
        rng = np.random.default_rng(13)
        X = rng.normal(size=(30, 4))
        y = np.array([0] * 20 + [1] * 10)

        def builder(X_train, y_train):
            return DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

        result = cross_validate(
            builder,
            X,
            y,
            task="classification",
            method="kfold",
            n_folds=5,
            random_state=3,
        )
        offset = 0
        for fold in result["per_fold_metrics"]:
            size = fold["n_test"]
            fold_y = result["all_y_true"][offset : offset + size]
            np.testing.assert_array_equal(np.bincount(fold_y), np.array([4, 2]))
            offset += size

    def test_group_aware_splits_keep_groups_intact(self):
        X = np.arange(48, dtype=float).reshape(12, 4)
        y = np.array([0, 1] * 6)
        groups = np.repeat(np.arange(6), 2)
        splits = _make_cv_splits(
            X,
            y,
            task="classification",
            method="kfold",
            n_folds=3,
            random_state=4,
            groups=groups,
        )
        for train_idx, test_idx in splits:
            self.assertTrue(
                set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
            )

    def test_nested_cv_selects_candidate_inside_outer_training_data(self):
        rng = np.random.default_rng(14)
        X = rng.normal(size=(120, 5))
        y = (2.0 * X[:, 0] - 0.2 * X[:, 1] > 0).astype(int)

        def good_builder(X_train, y_train):
            return LogisticRegression(C=10.0, random_state=0).fit(X_train, y_train)

        def bad_builder(X_train, y_train):
            return DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

        result = cross_validate(
            good_builder,
            X,
            y,
            task="classification",
            method="nested",
            n_folds=4,
            inner_folds=3,
            random_state=5,
            candidate_builders={"good": good_builder, "bad": bad_builder},
            selection_metric="balanced_accuracy",
        )
        self.assertEqual(
            result["inner_cv"]["selected_candidates"], ["good"] * 4
        )

    def test_automl_is_reproducible_and_reports_attempts(self):
        rng = np.random.default_rng(15)
        X = rng.normal(size=(60, 15))
        y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.05, size=60)
        kwargs = dict(
            task="regression",
            time_budget=60,
            n_trials=3,
            verbose=False,
            cv=3,
            random_state=9,
        )
        first = auto_optimize(X, y, **kwargs)
        second = auto_optimize(X, y, **kwargs)
        self.assertEqual(first["comparison_table"], second["comparison_table"])
        self.assertEqual(first["n_attempted"], 3)
        self.assertEqual(len(first["comparison_table"]), 3)

        failure_report = pipeline_report(
            {
                "best_model": None,
                "comparison_table": [
                    {
                        "preprocessing": "SG",
                        "model": "PLSR",
                        "status": "failed",
                        "score": None,
                        "std": None,
                        "error": "example failure",
                    }
                ],
            }
        )
        self.assertIn("FAILED", failure_report)
        self.assertIn("example failure", failure_report)

    def test_sep_is_bias_corrected(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.0, 4.0, 4.0, 8.0])
        residuals = y_pred - y_true
        expected = np.sqrt(np.sum((residuals - residuals.mean()) ** 2) / 3)
        result = evaluate_regression(y_true, y_pred, metrics=["sep", "bias"])
        self.assertAlmostEqual(result["sep"], expected)
        self.assertAlmostEqual(result["bias"], residuals.mean())


class TestAxisAndExtensions(unittest.TestCase):
    def test_descending_axis_is_valid(self):
        x = np.array([10000.0, 9000.0, 8000.0])
        result = validate_spectra(x, [np.array([1.0, 2.0, 3.0])], [{}])
        self.assertTrue(result["valid"])
        self.assertEqual(result["details"]["axis_direction"], "decreasing")

    def test_nonmonotonic_axis_is_invalid(self):
        x = np.array([8000.0, 9000.0, 8500.0])
        result = validate_spectra(x, [np.array([1.0, 2.0, 3.0])], [{}])
        self.assertFalse(result["valid"])

    def test_reflectance_transforms_round_trip(self):
        R = np.array([0.2, 0.5, 0.9])
        A = reflectance_to_absorbance(R)
        np.testing.assert_allclose(absorbance_to_reflectance(A), R)
        np.testing.assert_allclose(kubelka_munk(np.ones(3)), 0.0)

    def test_percentage_reflectance_requires_explicit_representation(self):
        percent = np.array([20.0, 50.0, 90.0])
        with self.assertRaisesRegex(ValueError, "representation='percent'"):
            reflectance_to_absorbance(percent)
        np.testing.assert_allclose(
            reflectance_to_absorbance(percent, representation="percent"),
            reflectance_to_absorbance(percent / 100.0),
        )

    def test_baseline_estimators_are_finite_and_shape_preserving(self):
        x = np.linspace(0, 1, 80)
        spectrum = 0.2 + 0.3 * x + np.exp(-((x - 0.55) / 0.05) ** 2)
        for estimator in (airpls_baseline, arpls_baseline, snip_baseline):
            with self.subTest(estimator=estimator.__name__):
                baseline = estimator(spectrum)
                self.assertEqual(baseline.shape, spectrum.shape)
                self.assertTrue(np.isfinite(baseline).all())

    def test_diagnostic_and_split_helpers(self):
        rng = np.random.default_rng(19)
        X = np.r_[rng.normal(size=(40, 5)), np.full((1, 5), 12.0)]
        mask, scores = isolation_forest_outliers(X, contamination=0.05)
        self.assertEqual(mask.shape, (41,))
        self.assertEqual(scores.shape, (41,))
        self.assertTrue(mask[-1])

        y = np.linspace(0, 1, 40)
        train, test = binned_stratified_split(y, test_size=0.25, n_bins=5)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(len(test), 10)

        train, test = kmeans_stratified_split(X[:-1], test_size=0.25, n_clusters=4)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(len(test), 10)

    def test_vip_plot_detects_wavenumber(self):
        fig = plot_vip_scores(np.ones(4), np.array([10000, 9000, 8000, 7000]))
        self.assertIn("Wavenumber", fig.axes[0].get_xlabel())


if __name__ == "__main__":
    unittest.main()
