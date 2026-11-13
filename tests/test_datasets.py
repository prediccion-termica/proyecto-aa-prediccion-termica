"""Pruebas de las tablas de entrenamiento: sin fugas temporales, sumas exactas y huecos respetados."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.datasets import HORIZONS, HeatingRule, energy_rows, feature_columns, thermal_rows, weather_series  # noqa: E402

B = 900
K0 = 1_700_000_000 // B  # un intervalo cualquiera
N = 200


def trap_climate():
    """Temperatura = número del intervalo relativo: cualquier fuga se ve en la aritmética."""
    ks = np.arange(K0, K0 + N)
    return pd.DataFrame({"roomid": 1, "bin_start": ks * B, "temp_last": (ks - K0).astype(float), "temp_mean": (ks - K0).astype(float), "hum_last": 50.0})


ROOMS = pd.DataFrame({"roomid": [1], "floor_area_m2": [20.0], "height_m": [2.5], "has_radiators": [True]})
HOME = pd.Series({"homeid": 9, "build_era": "1850-1899"})


class ThermalTests(unittest.TestCase):
    def setUp(self):
        ks = np.arange(K0, K0 + N)
        self.ext = pd.Series(5.0, index=ks * B)
        self.heat = pd.Series(0.0, index=ks * B)
        self.df = thermal_rows(HOME, ROOMS, trap_climate(), self.heat, self.ext, calibration_until_utc=(K0 + 50) * B, ref_every=4)

    def test_no_feature_from_the_future_and_targets_at_the_right_distance(self):
        d = self.df
        rel = d.ref_utc // B - 1 - K0  # intervalo k de referencia (relativo)
        np.testing.assert_array_equal(d.temp_t0, rel)
        np.testing.assert_array_equal(d.persistence, rel)
        lag = d.dropna(subset=["temp_lag4"])
        np.testing.assert_array_equal(lag.temp_lag4, lag.ref_utc // B - 1 - K0 - 4)
        np.testing.assert_array_equal(d.target_temp, rel + d.horizon_steps)
        for c in feature_columns(d, allow_control=True):
            if c.startswith("temp"):
                self.assertTrue((d[c].dropna() <= rel[d[c].notna()]).all(), c)

    def test_rows_per_horizon_and_reference_every_hour(self):
        self.assertEqual(set(self.df.horizon_steps), set(HORIZONS))
        self.assertTrue(((self.df.ref_utc // B - 1 - K0) % 4 == 0).all())
        last = self.df.groupby("horizon_steps").ref_utc.max() // B - 1 - K0
        for h in HORIZONS:
            self.assertLessEqual(last[h] + h, N - 1)  # el objetivo existe

    def test_physics_columns_and_control_exclusion(self):
        self.assertTrue(self.df.phys_prior.notna().all())
        self.assertNotIn("ctrl_heat_mean", feature_columns(self.df, allow_control=False))
        self.assertNotIn("phys_prior", feature_columns(self.df, allow_control=False))
        self.assertIn("ctrl_heat_mean", feature_columns(self.df, allow_control=True))
        for c in ("target_temp", "persistence", "homeid", "ref_utc"):
            self.assertNotIn(c, feature_columns(self.df, allow_control=True))
        self.assertEqual(int(self.df.in_calibration_window.sum() > 0), 1)

    def test_missing_outdoor_makes_physics_nan_not_invented(self):
        ext = self.ext.copy()
        ext.iloc[100:110] = np.nan
        d = thermal_rows(HOME, ROOMS, trap_climate(), self.heat, ext, calibration_until_utc=K0 * B)
        bad = d[(d.ref_utc // B - 1 - K0).between(96, 109)]
        self.assertTrue(bad.phys_prior.isna().any())

    def test_unknown_heating_makes_physics_nan_not_off(self):
        heat = self.heat.copy()
        heat.iloc[100:110] = np.nan  # sin datos de la caldera: no se sabe si calentaba
        d = thermal_rows(HOME, ROOMS, trap_climate(), heat, self.ext, calibration_until_utc=K0 * B)
        rel = d.ref_utc // B - 1 - K0
        self.assertTrue(d[rel.between(99, 109) & (d.horizon_steps == 1)].phys_prior.isna().all())
        self.assertTrue(d[rel < 90].phys_prior.notna().all())
        empty = thermal_rows(HOME, ROOMS, trap_climate(), pd.Series(dtype=float), self.ext, calibration_until_utc=K0 * B)
        self.assertTrue(empty.phys_prior.isna().all())  # sin caldera extraída no hay física, pero sí objetivos
        self.assertTrue(empty.target_temp.notna().all())

    def test_room_without_geometry_has_no_physics(self):
        rooms = ROOMS.assign(floor_area_m2=np.nan)
        d = thermal_rows(HOME, rooms, trap_climate(), self.heat, self.ext, calibration_until_utc=K0 * B)
        self.assertTrue(d.phys_prior.isna().all())
        self.assertTrue(d.target_temp.notna().all())


class EnergyTests(unittest.TestCase):
    def test_sums_shifts_and_coverage(self):
        ks = np.arange(K0, K0 + 400)
        e = pd.Series(np.ones(len(ks)) * 10.0, index=ks * B)
        cov = pd.Series(900.0, index=ks * B)
        cov.iloc[250] = 300.0  # intervalo poco cubierto: sin dato, no cero
        d = energy_rows(9, e, cov, pd.Series(5.0, index=ks * B), None, prefix="elec")
        self.assertTrue((d.ref_utc % 3600 == 0).all())
        full = d.dropna(subset=["elec_last_24h_wh"])
        self.assertTrue((full.target_elec_next_1h_wh == 40.0).all())
        self.assertTrue((full.elec_last_24h_wh == 960.0).all())
        self.assertTrue((full.elec_same_1h_yesterday_wh == 40.0).all())
        k_ref = d.ref_utc // B - 1 - K0
        self.assertFalse(((k_ref >= 246) & (k_ref <= 249)).any())  # su objetivo incluye el hueco: no hay fila

    def test_same_interval_yesterday_is_the_right_one(self):
        ks = np.arange(K0, K0 + 400)
        e = pd.Series((ks - K0).astype(float), index=ks * B)
        d = energy_rows(9, e, None, pd.Series(5.0, index=ks * B), None, prefix="gas")
        d = d.dropna(subset=["gas_same_15m_yesterday_wh"])
        k = d.ref_utc // B - 1 - K0
        np.testing.assert_array_equal(d.gas_same_15m_yesterday_wh, k + 1 - 96)
        np.testing.assert_array_equal(d.target_gas_next_15m_wh, k + 1)


class HelperTests(unittest.TestCase):
    def test_heating_rule_keeps_missing(self):
        r = HeatingRule(flow_on_c=40.0).fraction(pd.Series([30.0, 45.0, np.nan]))
        self.assertEqual(list(r[:2]), [0.0, 1.0])
        self.assertTrue(np.isnan(r.iloc[2]))

    def test_weather_falls_back_to_edinburgh_only_before_own_station(self):
        w = pd.DataFrame(
            {
                "location": ["Edinburgh"] * 3 + ["Fife"] * 2,
                "bin_start": [0, 900, 1800, 900, 1800],
                "temperature_c_last": [1.0, 2.0, 3.0, 20.0, 30.0],
            }
        )
        s = weather_series(w, "Fife", 900)
        self.assertEqual(list(s.sort_index()), [1.0, 20.0, 30.0])
        self.assertEqual(list(weather_series(w, "Edinburgh", None)), [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()