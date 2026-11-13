"""Pruebas de regresión de las correcciones de la fase 2 (revisión independiente del 13/11/2026).

A. Ventana de calibración: no se ancla en lecturas sueltas de instalación.
B. Partición temporal A: ninguna etiqueta de ajuste cae en el periodo reservado para evaluar.
D. Temperatura del intervalo: la media no conserva lecturas imposibles.
Las pruebas sobre datos reales se saltan si el dataset no está generado; nunca leen viviendas de prueba.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import entrega2 as e2  # noqa: E402
import preparar_datos as prep  # noqa: E402
from ideal.splits import calibration_start  # noqa: E402

B = 900
DAY = 86400
T0 = 1_500_000_000 // B * B
PROC = ROOT / "data" / "processed" / "termico_v1"
WINDOWS = ROOT / "splits" / "ventanas_calibracion.json"
SPLITS = ROOT / "splits" / "particiones.json"
AFFECTED_TRAIN = [82, 89, 90, 115, 170, 226, 236]


class CalibrationStartTests(unittest.TestCase):
    def test_normal_home_keeps_original_anchor(self):
        bins = T0 + B * np.arange(2000)  # datos continuos desde la primera lectura
        self.assertEqual(calibration_start(T0 + 37, bins), T0 + 37)

    def test_installation_burst_is_skipped(self):
        # 2 intervalos el día 0, silencio de 97 días y después datos continuos (caso de la vivienda 82)
        real = T0 + 97 * DAY
        bins = np.r_[T0, T0 + B, real + B * np.arange(3000)]
        self.assertEqual(calibration_start(T0 + 5, bins), real)

    def test_threshold_is_half_a_day_of_data(self):
        # 47 intervalos en las primeras 24 h no bastan; 48 sí (cobertura del 50 %)
        later = T0 + 10 * DAY
        for n, expected in ((47, later), (48, T0)):
            bins = np.r_[T0 + B * np.arange(n), later + B * np.arange(500)]
            self.assertEqual(calibration_start(T0, bins), expected)

    def test_no_data_returns_first_reading(self):
        self.assertEqual(calibration_start(T0, np.array([], dtype=np.int64)), T0)


class FitCutoffTests(unittest.TestCase):
    def test_no_training_label_after_cutoff(self):
        cutoff = T0 + 500 * B
        ref = T0 + B * np.arange(1, 1000)
        for hz in (1, 2, 4):
            fit = e2.fit_mask(ref, hz, cutoff)
            self.assertTrue(np.all(ref[fit] + hz * B <= cutoff))  # objetivo de ajuste antes del corte
            self.assertTrue(np.all(ref[~fit & (ref <= cutoff)] + hz * B > cutoff))  # solo se quitan las que fugan

    def test_old_rule_leaked(self):
        cutoff, ref = T0 + 500 * B, np.array([T0 + 500 * B])
        self.assertFalse(e2.fit_mask(ref, 4, cutoff)[0])  # la regla antigua (ref ≤ corte) la admitía


class RoomTempCleaningTests(unittest.TestCase):
    def test_mean_with_impossible_readings_is_dropped(self):
        clim = pd.DataFrame({"temp_last": [20.0, 20.0, 45.0, 19.0], "temp_mean": [20.0, 25.0, 44.0, 19.0],
                             "temp_min": [19.5, 19.8, 40.5, -0.5], "temp_max": [20.5, 48.0, 46.0, 20.0]})
        out, n_bad, n_mean = prep.clean_room_temp(clim, 0.0, 40.0)
        self.assertEqual((n_bad, n_mean), (1, 2))
        self.assertEqual(out.temp_mean.isna().tolist(), [False, True, True, True])
        self.assertEqual(out.temp_last.isna().tolist(), [False, False, True, False])  # el último válido se queda
        self.assertTrue(np.isnan(clim.temp_mean).sum() == 0)  # la tabla de entrada no se modifica


@unittest.skipUnless(PROC.exists() and WINDOWS.exists(), "dataset regenerado no disponible")
class RegeneratedDataTests(unittest.TestCase):
    """Comprobaciones sobre el dataset real, solo con viviendas de entrenamiento y validación."""

    @classmethod
    def setUpClass(cls):
        cls.m = json.loads(SPLITS.read_text(encoding="utf-8"))
        cls.w = json.loads(WINDOWS.read_text(encoding="utf-8"))

    def test_partitions_unchanged(self):
        self.assertEqual(self.w["particiones_sha256"], self.m["sha256"])
        self.assertEqual(self.m["counts"], {"train": 147, "validation": 50, "test": 48})

    def test_affected_homes_now_have_calibration_and_physics(self):
        for h in AFFECTED_TRAIN:
            d = pd.read_parquet(PROC / f"home{h}.parquet", columns=["id_ref_utc", "meta_in_calibration_window", "meta_tau_cal_h"])
            fin = self.w["ventanas"][str(h)]["fin_utc"]
            self.assertTrue(d.meta_in_calibration_window.any(), h)
            self.assertTrue((d.meta_in_calibration_window == (d.id_ref_utc <= fin)).all(), h)
        with_tau = sum(pd.read_parquet(PROC / f"home{h}.parquet", columns=["meta_tau_cal_h"]).meta_tau_cal_h.notna().any()
                       for h in AFFECTED_TRAIN)
        self.assertEqual(with_tau, len(AFFECTED_TRAIN))  # antes: ninguna de 82, 89, 115, 170, 236 tenía τ

    def test_interval_mean_within_physical_range(self):
        for h in self.m["homes"]["train"] + self.m["homes"]["validation"]:
            v = pd.read_parquet(PROC / f"home{h}.parquet", columns=["tin_mean_t0_c"]).tin_mean_t0_c.dropna()
            self.assertTrue(v.between(0, 40).all(), h)


if __name__ == "__main__":
    unittest.main()