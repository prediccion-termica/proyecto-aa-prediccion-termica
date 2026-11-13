"""Pruebas del dataset reorganizado (esquema e integridad), de los conjuntos de entradas y del ridge acumulado."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import entrega2 as e2  # noqa: E402
from ideal.datasets import thermal_rows  # noqa: E402

B = 900
K0 = 1_700_000_000 // B
N = 200
ROOMS = pd.DataFrame({"roomid": [1], "homeid": [9], "room_type": ["livingroom"], "floor_area_m2": [20.0],
                      "height_m": [2.5], "has_radiators": [True]})
HOME = pd.Series({"homeid": 9, "build_era": "1850-1899", "hometype": "flat"})


def thermal():
    ks = np.arange(K0, K0 + N)
    clim = pd.DataFrame({"roomid": 1, "bin_start": ks * B, "temp_last": 15 + 0.01 * (ks - K0),
                         "temp_mean": 15 + 0.01 * (ks - K0), "hum_last": 50.0})
    ext, heat = pd.Series(5.0, index=ks * B), pd.Series(0.0, index=ks * B)
    d = thermal_rows(HOME, ROOMS, clim, heat, ext, calibration_until_utc=(K0 + 50) * B, ref_every=4)
    d["hum_t0"] = 50.0
    d["tau_cal_h"] = 10.0  # τ fijada para poder comprobar la física F
    return d


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.o = e2.reorganize(thermal(), HOME, ROOMS)

    def test_columns_follow_schema_and_group_order(self):
        self.assertEqual(list(self.o.columns), e2.NEW)
        groups = [s[1] for s in e2.SCHEMA]
        self.assertEqual([g for i, g in enumerate(groups) if i == 0 or groups[i - 1] != g], e2.GROUPS)
        self.assertEqual(len(set(e2.NEW)), len(e2.NEW))
        self.assertEqual(e2.check_schema(self.o), [])

    def test_physics_F_is_the_exact_step_with_frozen_inputs(self):
        o = self.o
        p = e2.physics.calibrated(e2.physics.priors(20.0, 2.5, "1850-1899", True), 10.0)
        expect = o.ext_t0_c + (o.tin_t0_c - o.ext_t0_c) * np.exp(-o.id_horizon_steps.astype(float) * B / (p.tau_h * 3600))
        np.testing.assert_allclose(o.base_physF_cal_c, expect, rtol=0, atol=1e-12)

    def test_derived_features_use_only_the_past(self):
        o = self.o.dropna(subset=["tin_lag4_c"])
        np.testing.assert_allclose(o.tin_rate_1h_k, o.tin_t0_c - o.tin_lag4_c)
        np.testing.assert_allclose(o.y_temp_c - o.tin_t0_c, 0.01 * o.id_horizon_steps, atol=1e-9)

    def test_integrity_checks_catch_corruption(self):
        dup = pd.concat([self.o, self.o.iloc[:1]], ignore_index=True)
        self.assertTrue(any("duplicadas" in x for x in e2.check_schema(dup)))
        bad = self.o.copy()
        bad.loc[0, "heat_t0"] = 2.0
        self.assertTrue(any("heat_t0" in x for x in e2.check_schema(bad)))
        bad = self.o.copy()
        bad.loc[0, "y_temp_c"] = 55.0
        self.assertTrue(any("y_temp_c" in x for x in e2.check_schema(bad)))
        self.assertTrue(e2.check_schema(self.o[e2.NEW[::-1]]))


class FeatureSetTests(unittest.TestCase):
    def test_forecast_sets_do_not_see_the_future(self):
        for s in ("F_completo", "F_comun_espana"):
            for c in e2.FEATURES[s]:
                self.assertFalse(c.startswith("ctrl_") or c in ("base_phys_prior_c", "base_phys_cal_c", "y_temp_c"), (s, c))

    def test_spain_common_set_has_no_heating(self):
        self.assertFalse([c for c in e2.FEATURES["F_comun_espana"] if c.startswith("heat_") or "phys" in c])

    def test_no_set_contains_identifiers_or_target(self):
        for cols in e2.FEATURES.values():
            self.assertFalse([c for c in cols if c.startswith(("id_", "y_", "meta_"))])


class RidgeTests(unittest.TestCase):
    def test_streamed_normal_equations_recover_linear_model(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, 3)) * [1, 10, 0.1] + [0, 5, -2]
        y = 1.5 + X @ np.array([2.0, -0.3, 4.0])
        r = e2.Ridge(["a", "b", "c"], lam=0.0)
        for chunk in np.array_split(np.arange(3000), 7):
            r.moments(X[chunk])
        r.finish_moments()
        for chunk in np.array_split(np.arange(3000), 5):
            r.accumulate(X[chunk], y[chunk])
        r.solve()
        np.testing.assert_allclose(r.predict(X), y, atol=1e-8)


if __name__ == "__main__":
    unittest.main()