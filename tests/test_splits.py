"""Pruebas de las particiones: reproducibles, disjuntas, estratificadas y protegidas."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.splits import calibration_windows, fit_scaler, load_manifest, make_splits, manifest, save_manifest, split_of  # noqa: E402


def homes(n=50):
    return pd.DataFrame(
        {
            "homeid": range(1, n + 1),
            "install_type": ["enhanced" if i % 5 == 0 else "standard" for i in range(n)],
            "hometype": ["flat" if i % 2 else "house_or_bungalow" for i in range(n)],
        }
    )


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.h = homes()
        self.el = pd.Series(True, index=self.h.homeid)
        self.el.loc[[3, 7]] = False

    def test_disjoint_complete_and_reproducible(self):
        a = make_splits(self.h, self.el, seed=7)
        b = make_splits(self.h, self.el, seed=7)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 48)
        self.assertFalse({3, 7} & set(a.homeid))
        self.assertEqual(a.homeid.nunique(), len(a))  # cada vivienda en un solo conjunto
        self.assertNotEqual(list(make_splits(self.h, self.el, seed=8).split), list(a.split))

    def test_stratified_proportions(self):
        a = make_splits(self.h, self.el, seed=1)
        for _, g in a.groupby("stratum"):
            n = len(g)
            self.assertLessEqual(abs((g.split == "train").sum() - 0.6 * n), 1)
            self.assertLessEqual(abs((g.split == "test").sum() - 0.2 * n), 1)

    def test_manifest_round_trip_and_tamper_detection(self):
        a = make_splits(self.h, self.el, seed=1)
        cal = calibration_windows(pd.Series({1: 1_000_000, 2: 2_000_000}), 14)
        self.assertEqual(int(cal[1]), 1_000_000 + 14 * 86400)
        m = manifest(a, seed=1, fractions=(0.6, 0.2, 0.2), strata=("install_type", "hometype"), criteria={"x": 1}, calibration_until=cal, calibration_days=14)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.json"
            save_manifest(m, p)
            self.assertEqual(split_of(load_manifest(p)), dict(zip(a.homeid, a.split)))
            data = json.loads(p.read_text(encoding="utf-8"))
            data["homes"]["test"].append(999)  # alguien mueve una vivienda a mano
            p.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(p)

    def test_scaler_uses_only_the_data_given(self):
        s = fit_scaler(pd.DataFrame({"x": [1.0, 3.0], "c": [5.0, 5.0]}), ["x", "c"])
        self.assertEqual(s["x"], (2.0, 1.0))
        self.assertEqual(s["c"], (5.0, 1.0))  # desviación 0 → 1 para no dividir por cero

    def test_no_eligible_home_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "ninguna vivienda elegible"):
            make_splits(self.h, pd.Series(False, index=self.h.homeid), seed=1)

    def test_bad_fractions(self):
        with self.assertRaises(ValueError):
            make_splits(self.h, self.el, seed=1, fractions=(0.5, 0.2, 0.2))


if __name__ == "__main__":
    unittest.main()