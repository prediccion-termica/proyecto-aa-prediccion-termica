"""Comparación suplementaria con Gradient Boosting, con datos SINTÉTICOS (no lee IDEAL)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from experimentos import configuracion as C  # noqa: E402
from experimentos import datos, evaluacion  # noqa: E402
from experimentos import gradient_boosting as G  # noqa: E402
from test_experimentos import vivienda_sintetica  # noqa: E402


def referencias_sinteticas(homes, n_extra: int = 0) -> pd.DataFrame:
    """CSV «archivado» con persistencia real de los datos sintéticos y ridge/MLP ficticios."""
    filas = []
    for h in homes:
        a = datos.admitidas(vivienda_sintetica(h, 120), "comun")
        y, b = a[C.OBJETIVO].to_numpy(float), a[C.PERSISTENCIA].to_numpy(float)
        m = evaluacion.metricas(y, b)
        m["n"] += n_extra
        for modelo, factor in (("persistencia", 1.0), ("ridge", 0.9), ("mlp", 0.85)):
            filas.append({"conjunto": "validacion", "subconjunto": "todo", "grupo": "comun", "id_home": h,
                          "modelo": modelo, "semilla": C.SEMILLA, **{**m, "mae": m["mae"] * factor}})
    return pd.DataFrame(filas)


class GradientBoostingTests(unittest.TestCase):
    def setUp(self):
        self.leer = datos.leer_vivienda
        self.guardado = (C.TAMANO_MUESTRA, C.TAMANO_PARADA)
        C.TAMANO_MUESTRA, C.TAMANO_PARADA = 6000, 1500
        self.leidas = []

        def leer(h):
            self.leidas.append(h)
            return vivienda_sintetica(h, 120)
        datos.leer_vivienda = leer

    def tearDown(self):
        datos.leer_vivienda = self.leer
        C.TAMANO_MUESTRA, C.TAMANO_PARADA = self.guardado

    def test_flujo_completo_sin_leer_la_prueba(self):
        viv = datos.viviendas()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            referencias_sinteticas(viv["validacion"]).to_csv(tmp / "ref.csv", index=False)
            codigo = G.ejecutar(tmp / "gb", tmp / "ref.csv", tmp / "tabla.tex")
            self.assertEqual(codigo, 0)
            self.assertFalse(set(self.leidas) & set(viv["prueba"]))
            self.assertEqual(set(self.leidas), set(viv["ajuste"]) | set(viv["parada"]) | set(viv["validacion"]))
            r = pd.read_csv(tmp / "gb" / "validacion_resumen.csv")
            self.assertEqual(set(r.modelo), {"persistencia", "ridge", "mlp", G.NOMBRE})
            d = pd.read_csv(tmp / "gb" / "validacion_comparaciones.csv")
            self.assertEqual(set(zip(d.a, d.b)), set(G.PARES))
            self.assertTrue((d.viviendas == len(viv["validacion"])).all())
            reg = json.loads((tmp / "gb" / "registro.json").read_text(encoding="utf-8"))
            self.assertTrue(reg["cotejo_persistencia"]["compatible"])
            self.assertEqual(reg["hiperparametros"]["n_estimators"], 100)
            self.assertIn("Gradient Boosting", (tmp / "tabla.tex").read_text(encoding="utf-8"))
            # la predicción reconstruye la temperatura: persistencia + incremento (el MAE del GB no es el del incremento)
            gb = pd.read_csv(tmp / "gb" / "validacion_por_vivienda.csv")
            self.assertTrue((gb.mae < 1.0).all())

    def test_no_publica_si_las_filas_no_coinciden(self):
        viv = datos.viviendas()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            referencias_sinteticas(viv["validacion"], n_extra=1).to_csv(tmp / "ref.csv", index=False)
            codigo = G.ejecutar(tmp / "gb", tmp / "ref.csv", tmp / "tabla.tex")
            self.assertEqual(codigo, 1)
            self.assertFalse((tmp / "gb" / "validacion_comparaciones.csv").exists())
            self.assertFalse((tmp / "tabla.tex").exists())
            self.assertFalse((tmp / "gb" / "registro.json").exists())  # no pisa el registro de una ejecución válida
            reg = json.loads((tmp / "gb" / "registro_rechazado.json").read_text(encoding="utf-8"))
            self.assertFalse(reg["cotejo_persistencia"]["compatible"])

    def test_leer_una_vivienda_de_prueba_falla(self):
        viv = datos.viviendas()
        G.proteger_prueba(viv["prueba"])
        with self.assertRaises(G.ViviendaDePrueba):
            datos.leer_vivienda(viv["prueba"][0])
        datos.leer_vivienda(viv["validacion"][0])  # las demás se leen con normalidad


if __name__ == "__main__":
    unittest.main()
