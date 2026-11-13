"""Pruebas del contraste del umbral de calefacción con datos sintéticos (sin IDEAL)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import umbral_calefaccion as u  # noqa: E402


class TestUmbral(unittest.TestCase):
    def test_valle_bimodal(self):
        rng = np.random.default_rng(0)
        flow = pd.Series(np.r_[rng.normal(20, 2, 3000), rng.normal(60, 3, 2000)])
        v = u.valley(flow)
        self.assertTrue(v["bimodal"])
        self.assertTrue(30 <= v["valle_c"] <= 50)
        self.assertAlmostEqual(v["modo_bajo_c"], 20, delta=2)
        self.assertAlmostEqual(v["modo_alto_c"], 55, delta=6)

    def test_valle_unimodal_no_es_bimodal(self):
        flow = pd.Series(np.random.default_rng(1).normal(22, 2, 5000))
        self.assertFalse(u.valley(flow)["bimodal"])

    def test_contingencia_excluye_agua_caliente_y_sin_dato(self):
        d = pd.DataFrame({
            "ch_flow_mean": [60, 60, 20, 20, 60, 20],
            "hw_hot_mean": [20, 20, 20, 20, 50, np.nan],   # 5.º con ACS y 6.º sin dato: fuera
            "gas_wh": [100, 0, 50, 0, 300, 10],
        })
        c = u.counts_by_threshold(d, hw_cold=35).set_index("umbral_c").loc[40.0]
        self.assertEqual((c.on_gas, c.on_sin_gas, c.off_gas, c.off_sin_gas), (1, 1, 1, 1))

    def test_contingencia_vacia_sin_gas(self):
        self.assertTrue(u.counts_by_threshold(pd.DataFrame({"ch_flow_mean": [50.0]}), 35).empty)


if __name__ == "__main__":
    unittest.main()