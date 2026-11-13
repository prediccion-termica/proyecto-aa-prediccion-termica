"""Pruebas pequeñas y sintéticas: no leen mediciones ni ejecutan modelos."""

from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.evaluation import (
    METRICS, ExperimentRecord, bootstrap_by_home, comparison_figure,
    export_comparison, load_records, metrics, metrics_by, save_record, skill,
)


class MetricsTests(unittest.TestCase):
    def test_hand_calculated_values_and_sign(self):
        # Errores −1, +2, +2, −4; absolutos ordenados 1, 2, 2, 4.
        result = metrics([1, 2, 4, 8], [0, 4, 6, 4])
        self.assertEqual(METRICS, ("n", "mae", "rmse", "bias", "abs_p90", "max_abs"))
        expected = dict(n=4, mae=2.25, rmse=2.5, bias=-0.25, abs_p90=3.4,
                        max_abs=4, n_discarded=0)
        for name, value in expected.items():
            self.assertAlmostEqual(result[name], value, msg=name)

    def test_nan_and_infinity_are_counted_once_per_pair(self):
        result = metrics([1, np.nan, 3, np.inf, 5, 6],
                         [2, 3, np.nan, 4, np.inf, 9])
        self.assertEqual((result["n"], result["n_discarded"]), (2, 4))
        self.assertAlmostEqual(result["mae"], 2)
        self.assertAlmostEqual(result["rmse"], math.sqrt(5))
        self.assertAlmostEqual(result["bias"], 2)
        self.assertAlmostEqual(result["abs_p90"], 2.8)

    def test_empty_or_all_invalid_is_not_perfect(self):
        for true, pred, discarded in (([], [], 0), ([np.nan, 1], [0, np.nan], 2)):
            result = metrics(true, pred)
            self.assertEqual(result["n"], 0)
            self.assertEqual(result["n_discarded"], discarded)
            self.assertTrue(all(math.isnan(result[key]) for key in METRICS[1:]))

    def test_nullable_series_and_positional_pairs(self):
        true = pd.Series([1, pd.NA, 3], index=[10, 11, 12], dtype="Float64")
        pred = pd.Series([2, 4, 5], index=[30, 31, 32], dtype="Float64")
        result = metrics(true, pred)
        self.assertEqual((result["mae"], result["n_discarded"]), (1.5, 1))

    def test_shapes_are_checked_without_broadcasting(self):
        for true, pred in (([1, 2], [1]), ([[1]], [1]), (1, 1)):
            with self.assertRaises(ValueError):
                metrics(true, pred)

    def test_common_rows_with_different_missing_predictions(self):
        frame = pd.DataFrame({"season": ["a"] * 4 + ["b"] * 3, "real": [0] * 7,
                              "physical": [1, np.nan, 3, 4, 5, np.nan, np.inf],
                              "previous": [np.nan, 2, 6, 8, 10, 7, 8]})
        original = frame.copy(deep=True)
        result = metrics_by(frame, "real", ["physical", "previous"], ["season"])
        self.assertEqual(result["predictor"].tolist(), ["physical", "previous"] * 2)
        self.assertEqual(result["n"].tolist(), [2, 2, 1, 1])
        self.assertEqual(result["n_discarded"].tolist(), [2, 2, 2, 2])
        self.assertEqual(result["mae"].tolist(), [3.5, 7, 5, 10])
        pooled = metrics_by(frame, "real", ["physical", "previous"])
        self.assertEqual(pooled["n"].tolist(), [3, 3])
        self.assertEqual(pooled["n_discarded"].tolist(), [4, 4])
        assert_frame_equal(frame, original)

    def test_groups_with_null_keys_multiple_columns_and_no_valid_pairs(self):
        frame = pd.DataFrame({"home": [1, 1, 2], "season": ["a", "a", None],
                              "real": [0, 0, 0], "p": [np.nan, np.inf, 2]})
        result = metrics_by(frame, "real", ["p"], ["home", "season"])
        self.assertEqual(len(result), 2)
        self.assertEqual(result["n"].tolist(), [0, 1])
        self.assertEqual(result["n_discarded"].tolist(), [2, 0])
        self.assertTrue(math.isnan(result.iloc[0]["mae"]))
        self.assertTrue(pd.isna(result.iloc[1]["season"]))
        single = metrics_by(frame, "real", ["p"], ["season"])
        self.assertEqual(len(single), 2)

    def test_empty_tables_and_unobserved_categories(self):
        frame = pd.DataFrame({"g": pd.Categorical(["a"], categories=["a", "b"]),
                              "real": [0], "p": [1]})
        self.assertEqual(len(metrics_by(frame, "real", ["p"], ["g"])), 1)
        self.assertTrue(metrics_by(frame.iloc[:0], "real", ["p"], ["g"]).empty)
        empty = metrics_by(frame.iloc[:0], "real", ["p"])
        self.assertEqual(empty["n"].tolist(), [0])

    def test_invalid_column_requests(self):
        frame = pd.DataFrame({"real": [0], "p": [1]})
        for predictors, groups in (([], None), (["p", "p"], None), ("p", None),
                                    (["missing"], None), (["p"], "p"),
                                    (["p"], ["p", "p"]), (["p"], ["real", "mae"])):
            with self.subTest(predictors=predictors, groups=groups):
                with self.assertRaises(ValueError):
                    metrics_by(frame, "real", predictors, groups)
        with self.assertRaises(ValueError):
            metrics_by(pd.DataFrame([[0, 1]], columns=["p", "p"]), "p", ["p"])


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"homeid": [11, 11, 22, 33, 33],
                                   "real": [10, 11, 12, 13, 14],
                                   "perfect": [10, 11, 12, 13, 14],
                                   "reference": [11, 12, 13, 14, 15]})

    def test_perfect_predictor_and_paired_difference_sign(self):
        result = bootstrap_by_home(self.frame, "real", ["perfect", "reference"], n_boot=40)
        perfect, reference, difference = [row for _, row in result.iterrows()]
        for name in ("estimate", "ci_low", "ci_high"):
            self.assertEqual(perfect[name], 0)
            self.assertEqual(reference[name], 1)
            self.assertEqual(difference[name], -1)
        self.assertEqual(difference["kind"], "diff")
        self.assertEqual((difference["predictor_a"], difference["predictor_b"]),
                         ("perfect", "reference"))
        reversed_result = bootstrap_by_home(self.frame, "real", ["reference", "perfect"], n_boot=20)
        self.assertEqual(reversed_result.iloc[-1]["estimate"], 1)

    def test_seed_reproducibility_without_global_random_state_changes(self):
        self.frame["reference"] = [9, 10, 14, 16, 18]
        before = np.random.get_state()
        a = bootstrap_by_home(self.frame, "real", ["reference"], n_boot=50, seed=42)
        b = bootstrap_by_home(self.frame, "real", ["reference"], n_boot=50, seed=42)
        after = np.random.get_state()
        assert_frame_equal(a, b)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_unequal_home_sizes_are_two_resampling_units(self):
        # Dos viviendas, 9 y 1 filas. Cada réplica tiene DOS sorteos equiprobables.
        # Las réplicas posibles tienen MAE 0 (AA), 1 (AB/BA) o 10 (BB).
        frame = pd.DataFrame({"homeid": ["A"] * 9 + ["B"], "real": [0] * 10,
                              "p": [0] * 9 + [10]})
        result = bootstrap_by_home(frame, "real", ["p"], n_boot=200, seed=4).iloc[0]
        self.assertEqual((result["estimate"], result["ci_low"], result["ci_high"]), (1, 0, 10))
        self.assertEqual(result["n_homes"], 2)

    def test_all_metrics_against_explicit_complete_home_resampling(self):
        frame = pd.DataFrame({"homeid": ["A", "A", "A", "B", "C", "C"],
                              "real": [0] * 6, "a": [-2, 1, 4, 8, -3, 6],
                              "b": [1, -3, 2, 5, -1, 9]})
        errors = frame[["a", "b"]].to_numpy()
        blocks = [np.array([0, 1, 2]), np.array([3]), np.array([4, 5])]

        def independent_stat(error, metric):
            return {"n": lambda: len(error),
                    "mae": lambda: np.mean(np.abs(error)),
                    "rmse": lambda: np.sqrt(np.mean(error ** 2)),
                    "bias": lambda: np.mean(error),
                    "abs_p90": lambda: np.quantile(np.abs(error), 0.9),
                    "max_abs": lambda: np.max(np.abs(error))}[metric]()

        for metric in METRICS:
            with self.subTest(metric=metric):
                rng = np.random.default_rng(17)
                explicit = []
                for _ in range(37):
                    chosen = np.concatenate([blocks[h] for h in rng.integers(0, 3, size=3)])
                    explicit.append([independent_stat(errors[chosen, j], metric) for j in range(2)])
                explicit = np.asarray(explicit)
                result = bootstrap_by_home(frame, "real", ["a", "b"],
                                           metric=metric, n_boot=37, seed=17)
                distributions = [explicit[:, 0], explicit[:, 1], explicit[:, 0] - explicit[:, 1]]
                for j, distribution in enumerate(distributions):
                    np.testing.assert_allclose(result.iloc[j][["ci_low", "ci_high"]].to_numpy(float),
                                               np.quantile(distribution, [0.025, 0.975]))
                expected = [independent_stat(errors[:, j], metric) for j in range(2)]
                np.testing.assert_allclose(result["estimate"], [*expected, expected[0] - expected[1]])

    def test_common_rows_and_incomplete_homes(self):
        frame = self.frame.copy()
        frame.loc[0, "perfect"] = np.nan
        frame.loc[2, "reference"] = np.nan
        frame.index = [1] * len(frame)  # Los índices duplicados no deben alinear mal.
        result = bootstrap_by_home(frame, "real", ["perfect", "reference"], n_boot=20)
        self.assertEqual(result["n"].tolist(), [3] * 3)
        self.assertEqual(result["n_discarded"].tolist(), [2] * 3)
        self.assertEqual(result["n_homes"].tolist(), [2] * 3)
        self.assertEqual(result.iloc[-1]["ci_low"], -1)

    def test_three_predictors_have_each_unique_pair(self):
        self.frame["third"] = self.frame["real"] + 2
        result = bootstrap_by_home(self.frame, "real", ["perfect", "reference", "third"], n_boot=10)
        self.assertEqual(result["kind"].tolist(), ["predictor"] * 3 + ["diff"] * 3)
        self.assertEqual(result.loc[result["kind"] == "diff", "estimate"].tolist(), [-1, -2, -1])

    def test_single_home_and_custom_column(self):
        frame = self.frame.iloc[:2].rename(columns={"homeid": "house"})
        result = bootstrap_by_home(frame, "real", ["perfect"], home_col="house", n_boot=1)
        self.assertEqual(result.iloc[0]["ci_high"], 0)
        self.assertEqual(result.iloc[0]["n_homes"], 1)

    def test_invalid_bootstrap_inputs(self):
        for kwargs in ({"n_boot": 0}, {"n_boot": -1}, {"n_boot": 1.5},
                       {"n_boot": True}, {"metric": "unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bootstrap_by_home(self.frame, "real", ["perfect"], **kwargs)
        with self.assertRaises(ValueError):
            bootstrap_by_home(self.frame.iloc[:0], "real", ["perfect"])
        self.frame.loc[0, "homeid"] = np.nan
        with self.assertRaises(ValueError):
            bootstrap_by_home(self.frame, "real", ["perfect"])


class SkillTests(unittest.TestCase):
    def test_skill_improvement_equality_and_worsening(self):
        self.assertEqual(skill(2, 4), 0.5)
        self.assertEqual(skill(4, 4), 0)
        self.assertEqual(skill(6, 4), -0.5)
        self.assertEqual(skill(0, 4), 1)

    def test_zero_reference_is_undefined_and_invalid_mae_is_rejected(self):
        self.assertTrue(math.isnan(skill(0, 0)))
        self.assertTrue(math.isnan(skill(1, 0)))
        for model, reference in ((-1, 1), (1, -1), (np.nan, 1), (1, np.inf)):
            with self.assertRaises(ValueError):
                skill(model, reference)


class RecordsTests(unittest.TestCase):
    def setUp(self):
        self.record = ExperimentRecord(
            experiment_id="fisica_previo_termico_h4", question="¿Qué error tiene la predicción?",
            hypothesis="El error es menor que la referencia.", dataset="tabla_sintetica@sha256:abc",
            split="validation", predictors=["physical", "previous"], parameters={"horizon_h": 4},
            git_commit="abc123", created_utc="2026-10-21T10:11:12Z",
            metrics=[{"predictor": "physical", "n": 2, "mae": 1.5}], notes="Solo prueba sintética.")

    def test_round_trip_readable_json_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "records"
            first = save_record(self.record, directory)
            original = first.read_bytes()
            second = save_record(replace(self.record, notes="Otra anotación."), directory)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            self.assertIn("20261021T101112", first.name)
            self.assertIn(self.record.experiment_id, first.name)
            self.assertEqual(json.loads(original), asdict(self.record))
            self.assertIn("¿Qué error", first.read_text(encoding="utf-8"))
            self.assertIn("\n  ", first.read_text(encoding="utf-8"))
            loaded = load_records(directory)
            self.assertEqual(len(loaded), 2)
            row = loaded.loc[loaded["notes"] == self.record.notes].iloc[0]
            self.assertEqual(row.to_dict(), asdict(self.record))

    def test_test_split_requires_explicit_boolean_permission(self):
        record = replace(self.record, split="test")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "records"
            with self.assertRaises(PermissionError):
                save_record(record, directory)
            self.assertFalse(directory.exists())
            with self.assertRaises(PermissionError):
                save_record(record, directory, allow_test="yes")
            with self.assertRaises(TypeError):
                save_record(record, directory, True)
            self.assertTrue(save_record(record, directory, allow_test=True).exists())

    def test_json_supports_numpy_values_and_null_for_undefined_metrics(self):
        record = replace(self.record, parameters={"h": np.int64(4)},
                         metrics=[{"mae": np.float64(2), "rmse": np.nan, "bias": np.inf}])
        with TemporaryDirectory() as tmp:
            path = save_record(record, tmp)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            data = json.loads(text)
            self.assertEqual(data["parameters"], {"h": 4})
            self.assertEqual(data["metrics"], [{"mae": 2, "rmse": None, "bias": None}])

    def test_invalid_record_and_utc_are_rejected_before_writing(self):
        with TemporaryDirectory() as tmp:
            for record in (replace(self.record, split="train"),
                           replace(self.record, created_utc="2026-10-21T10:00:00"),
                           replace(self.record, created_utc="2026-10-21T10:00:00+02:00"),
                           replace(self.record, experiment_id="../..")):
                with self.assertRaises(ValueError):
                    save_record(record, tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_identifier_cannot_escape_directory(self):
        with TemporaryDirectory() as tmp:
            path = save_record(replace(self.record, experiment_id="../../fuera\\id"), tmp)
            self.assertEqual(path.parent, Path(tmp))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["experiment_id"],
                             "../../fuera\\id")

    def test_empty_and_malformed_records(self):
        with TemporaryDirectory() as tmp:
            empty = load_records(Path(tmp) / "missing")
            self.assertTrue(empty.empty)
            self.assertIn("metrics", empty.columns)
            path = Path(tmp) / "broken.json"
            for content in ("{", '{"experiment_id": "incompleto"}'):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "broken.json"):
                    load_records(tmp)


class ExportTests(unittest.TestCase):
    def test_csv_and_markdown_preserve_results_and_escape_cells(self):
        frame = pd.DataFrame({"predictor": ["física|base", "previo\nconstante"],
                              "n": [2, 2], "mae": [0.5, 1.25]})
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "tables" / "comparison.csv"
            md = Path(tmp) / "reports" / "comparison.md"
            export_comparison(frame, csv, md)
            assert_frame_equal(pd.read_csv(csv), frame)
            text = md.read_text(encoding="utf-8")
            self.assertIn("| predictor | n | mae |", text)
            self.assertIn("física\\|base", text)
            self.assertIn("previo<br>constante", text)
            self.assertIn("1.25", text)
            with self.assertRaises(ValueError):
                export_comparison(frame, csv, csv)

    def test_figures_with_groups_intervals_and_units(self):
        # La caché de fuentes se mantiene en el temporal y no en la cuenta del usuario.
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"MPLCONFIGDIR": tmp}):
            from matplotlib.figure import Figure

            frame = metrics_by(pd.DataFrame({"season": ["frío", "calor"],
                                             "real": [0, 0], "p": [1, 2]}),
                               "real", ["p"], ["season"])
            frame.attrs["unit"] = "kWh"
            saved_axes = []
            save = Figure.savefig

            def capture(figure, *args, **kwargs):
                saved_axes.append(figure.axes[0])
                return save(figure, *args, **kwargs)

            with patch.object(Figure, "savefig", capture):
                path = Path(tmp) / "plots" / "groups.png"
                self.assertEqual(comparison_figure(frame, path, title="Prueba sintética"), path)
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                ax = saved_axes[-1]
                self.assertEqual(ax.get_ylabel(), "MAE (kWh)")
                self.assertEqual(ax.get_title(), "Prueba sintética")
                self.assertIn("season=frío", ax.get_xticklabels()[0].get_text())
                self.assertEqual(ax.get_facecolor(), (1, 1, 1, 1))

                intervals = pd.DataFrame({"homeid": [1, 2], "real": [0, 0],
                                          "p": [1, 3], "q": [2, 4]})
                result = bootstrap_by_home(intervals, "real", ["p", "q"], n_boot=20)
                comparison_figure(result, Path(tmp) / "intervals.png")
                ax = saved_axes[-1]
                self.assertEqual(len(ax.patches), 2)  # No dibuja la diferencia como predictor.
                self.assertEqual(ax.get_ylabel(), "MAE (°C)")
                self.assertTrue(ax.collections)  # Los intervalos son elementos reales del gráfico.

                # Un IC percentil puede quedar fuera de la estimación puntual.
                outside = pd.DataFrame({"predictor": ["p"], "mae": [1],
                                        "ci_low": [2], "ci_high": [3]})
                comparison_figure(outside, Path(tmp) / "outside.png")
                comparison_figure(frame, Path(tmp) / "counts.png", metric="n")
                self.assertEqual(saved_axes[-1].get_ylabel(), "Número de pares (pares)")

    def test_invalid_figures_fail_clearly(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"MPLCONFIGDIR": tmp}):
            path = Path(tmp) / "invalid.png"
            for frame, metric in ((pd.DataFrame(), "mae"),
                                  (pd.DataFrame({"predictor": ["p"], "mae": [1]}), "unknown"),
                                  (pd.DataFrame({"predictor": ["p"], "mae": [1], "ci_low": [0]}), "mae"),
                                  (pd.DataFrame({"predictor": ["p"], "mae": [1],
                                                 "ci_low": [3], "ci_high": [2]}), "mae")):
                with self.subTest(metric=metric), self.assertRaises(ValueError):
                    comparison_figure(frame, path, metric=metric)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()