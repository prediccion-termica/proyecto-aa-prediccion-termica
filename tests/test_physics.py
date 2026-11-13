"""Pruebas de la línea base física con soluciones conocidas (no necesitan IDEAL)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.physics import ERA_TO_INSULATION, RoomPhysics, calibrated, predict, priors, step, tau_from_cooldowns  # noqa: E402


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.p = priors(20.0, 2.5, "1850-1899", True)

    def test_priors_follow_the_app_presets(self):
        self.assertAlmostEqual(self.p.capacity_j_per_k, 20 * 165_000)
        self.assertAlmostEqual(self.p.loss_w_per_k, 50 * 3.5)
        self.assertAlmostEqual(self.p.heating_w, 2000)
        self.assertAlmostEqual(self.p.tau_h, 3_300_000 / 175 / 3600)
        self.assertEqual(priors(20.0, 2.5, "2002 or later", False).heating_w, 0.0)
        self.assertAlmostEqual(priors(20.0, 2.5, "2002 or later", False).loss_w_per_k, 50 * 1.43)
        self.assertIsNone(priors(float("nan"), 2.5, "1850-1899", True))
        self.assertIsNone(priors(0.0, 2.5, "1850-1899", True))
        self.assertEqual(set(ERA_TO_INSULATION.values()), {"bajo", "medio", "alto"})

    def test_step_is_the_exact_solution(self):
        t = step(np.array([15.0]), np.array([5.0]), np.array([1.0]), self.p)
        t_eq = 5.0 + 2000 / 175
        expected = t_eq + (15.0 - t_eq) * np.exp(-900 / (self.p.tau_h * 3600))
        self.assertAlmostEqual(float(t[0]), expected, places=12)

    def test_chaining_steps_equals_one_long_step(self):
        n = 8
        a = predict(np.array([18.0, 12.0]), np.full((2, n), 4.0), np.full((2, n), 0.5), self.p)
        b = step(np.array([18.0, 12.0]), np.array([4.0, 4.0]), np.array([0.5, 0.5]), self.p, dt_s=900 * n)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

    def test_equilibrium_and_cooling_direction(self):
        t_eq = 5.0 + 0.5 * 2000 / 175
        np.testing.assert_allclose(step(np.array([t_eq]), np.array([5.0]), np.array([0.5]), self.p), [t_eq])
        self.assertLess(float(step(np.array([20.0]), np.array([5.0]), np.array([0.0]), self.p)[0]), 20.0)

    def test_calibration_recovers_the_true_tau(self):
        true = RoomPhysics(capacity_j_per_k=3.6e6, loss_w_per_k=100.0, heating_w=0.0, source="verdad")  # τ = 10 h
        temp = [21.0]
        for _ in range(60):
            temp.append(float(step(np.array([temp[-1]]), np.array([3.0]), np.array([0.0]), true)[0]))
        temp = np.array(temp)
        ext = np.full(len(temp), 3.0)
        tau, n = tau_from_cooldowns(temp, ext, np.zeros(len(temp)))
        self.assertAlmostEqual(tau, 10.0, places=6)
        self.assertGreaterEqual(n, 4)
        # Con calefacción encendida, o con huecos, no hay tramos válidos.
        self.assertEqual(tau_from_cooldowns(temp, ext, np.ones(len(temp))), (None, 0))
        gappy = temp.copy()
        gappy[::5] = np.nan
        self.assertEqual(tau_from_cooldowns(gappy, ext, np.zeros(len(temp))), (None, 0))
        cal = calibrated(self.p, 10.0)
        self.assertAlmostEqual(cal.tau_h, 10.0)
        self.assertEqual(cal.loss_w_per_k, self.p.loss_w_per_k)
        self.assertEqual(cal.source, "calibrado")

    def test_implausible_tau_is_rejected(self):
        temp = np.linspace(21.0, 20.999, 40)  # casi no se enfría: τ enorme, fuera de rango
        self.assertEqual(tau_from_cooldowns(temp, np.full(40, 3.0), np.zeros(40)), (None, 0))


if __name__ == "__main__":
    unittest.main()