"""predecir.py debe usar el mismo preprocesado y el mismo modelo que la evaluación (requiere los resultados reales)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modelo_mlp"))
import configuracion as C  # noqa: E402
import evaluar  # noqa: E402
import predecir  # noqa: E402


@unittest.skipUnless(predecir.MODELOS.exists() and predecir.MUESTRA.exists(), "faltan los resultados del experimento")
class PredecirTests(unittest.TestCase):
    def test_same_preprocessing_and_model_as_evaluation(self):
        import joblib
        modelos = joblib.load(predecir.MODELOS)
        m = pd.read_parquet(predecir.MUESTRA)
        d = m[m.grupo == "parada"].sample(200, random_state=0)
        esperado = evaluar.predicciones(modelos, d)["mlp"]
        for i, (_, fila) in enumerate(d.iterrows()):
            x = predecir.entradas(fila.to_dict())  # recalcula seno/coseno desde la hora y el mes
            np.testing.assert_allclose(x.to_numpy(float)[0], fila[C.VARIABLES].to_numpy(float), atol=1e-9)
            _, y = predecir.predecir(modelos, x)
            self.assertAlmostEqual(y[0], esperado[i], places=9)

    def test_example_runs_and_warns_out_of_domain(self):
        self.assertEqual(predecir.main(["--ejemplo"]), 0)
        raro = dict(predecir.EJEMPLO, ext_t0_c=40.0)
        self.assertTrue(any("exterior ahora" in a for a in predecir.avisos(raro, predecir.dominio())))
        self.assertEqual(predecir.avisos(predecir.EJEMPLO, predecir.dominio()), [])

    def test_month_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            predecir.entradas(dict(predecir.EJEMPLO, t_month=13))


if __name__ == "__main__":
    unittest.main()