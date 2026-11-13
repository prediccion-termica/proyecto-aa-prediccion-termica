"""Pruebas del código del primer experimento (modelo_mlp) con datos SINTÉTICOS: no entrenan el experimento real."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modelo_mlp"))
import configuracion as C  # noqa: E402
import datos  # noqa: E402
import entrenar  # noqa: E402
import evaluar  # noqa: E402


def tabla(n=400, home=7, h=4, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(size=n) for c in C.VARIABLES})
    d["tin_t0_c"] = 20 + rng.normal(size=n)
    d["y_temp_c"] = d.tin_t0_c + 0.3 * np.sin(3 * d.ext_t0_c) + 0.05 * rng.normal(size=n)
    d["base_persist_c"] = d.tin_t0_c
    d["id_home"], d["id_room"] = home, home * 10 + np.arange(n) % 3
    d["id_ref_utc"] = 1_500_000_000 // 900 * 900 + 3600 * np.arange(n)
    d["id_horizon_steps"] = np.int8(h)
    d["meta_in_calibration_window"] = np.arange(n) < 20
    d["t_month"], d["t_hour_local"], d["base_physF_cal_c"] = 1, 12.0, np.nan
    return d


class ContratoTests(unittest.TestCase):
    def test_variables_only_past_and_no_target_or_physics(self):
        prohibidas = ("y_", "ctrl_", "base_", "heat_", "meta_", "id_")
        self.assertFalse([v for v in C.VARIABLES if v.startswith(prohibidas)])
        self.assertEqual(len(C.VARIABLES), 12)

    def test_homes_disjoint_and_no_test(self):
        g = datos.viviendas()
        import json
        test = set(json.loads(C.PARTICIONES.read_text(encoding="utf-8"))["homes"]["test"])
        sets = [set(v) for v in g.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertFalse(set().union(*sets) & test)
        self.assertEqual(g, datos.viviendas())  # reproducible

    def test_admitted_rows_exclude_calibration_missing_and_other_horizons(self):
        d = pd.concat([tabla(h=4), tabla(h=1)], ignore_index=True)
        d.loc[30, "hum_t0_pct"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            d.to_parquet(Path(tmp) / "home7.parquet", index=False)
            old, C.DATASET = C.DATASET, Path(tmp)
            try:
                a = datos.filas_admitidas(7, 4)
            finally:
                C.DATASET = old
        self.assertEqual(len(a), 400 - 20 - 1)
        self.assertTrue((a.id_horizon_steps == 4).all() and not a.meta_in_calibration_window.any())


class MuestraTests(unittest.TestCase):
    def test_sample_is_deterministic_quota_and_order_free(self):
        d = tabla()
        a, b = datos.muestra_vivienda(d, 7, 50), datos.muestra_vivienda(d, 7, 50)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 50)
        self.assertEqual(len(datos.muestra_vivienda(d, 7, 10_000)), len(d))  # vivienda pequeña: todas sus filas
        self.assertFalse(a.index.equals(datos.muestra_vivienda(d, 8, 50).index))  # otra vivienda, otro sorteo


class ModelosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, _ = datos.matrices(tabla(800, seed=1))
        cls.Xp, cls.yp, _ = datos.matrices(tabla(300, seed=2))

    def test_ridge_picks_alpha_from_grid(self):
        _, alfa, mae = entrenar.ajustar_ridge(self.X, self.y, self.Xp, self.yp)
        self.assertIn(alfa, C.RIDGE_ALFAS)
        self.assertEqual(mae[alfa], min(mae.values()))

    def test_mlp_reproducible_scaler_on_fit_only_and_keeps_best_epoch(self):
        m1, h1 = entrenar.ajustar_mlp(self.X, self.y, self.Xp, self.yp)
        m2, h2 = entrenar.ajustar_mlp(self.X, self.y, self.Xp, self.yp)
        np.testing.assert_allclose(m1.predict(self.Xp), m2.predict(self.Xp))
        np.testing.assert_allclose(m1["escala"].mean_, self.X.mean(axis=0))  # μ solo del ajuste
        mejor = min(h["mae_parada"] for h in h1)
        from sklearn.metrics import mean_absolute_error
        self.assertAlmostEqual(mean_absolute_error(self.yp, m1.predict(self.Xp)), mejor, places=10)
        self.assertLessEqual(len(h1), C.EPOCAS_MAX)


class EvaluacionTests(unittest.TestCase):
    def test_metrics_and_sign_of_bias(self):
        r = evaluar.metricas(np.array([20.0, 21.0]), np.array([20.5, 21.5]))
        self.assertAlmostEqual(r["mae"], 0.5); self.assertAlmostEqual(r["rmse"], 0.5); self.assertAlmostEqual(r["sesgo"], 0.5)

    def test_bootstrap_by_homes_contains_mean(self):
        v = np.random.default_rng(0).normal(0.2, 0.05, 50)
        lo, hi = evaluar.bootstrap_viviendas(v)
        self.assertLess(lo, v.mean()); self.assertGreater(hi, v.mean())


if __name__ == "__main__":
    unittest.main()