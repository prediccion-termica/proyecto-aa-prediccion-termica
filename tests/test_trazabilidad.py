"""Las cifras que cita la memoria coinciden con un recálculo independiente desde los resultados guardados."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SCRIPT = RAIZ / "scripts" / "auditar_cifras.py"
RESULTADOS = RAIZ / "experimentos" / "resultados" / "validacion_por_vivienda.csv"


@unittest.skipUnless(RESULTADOS.exists(), "faltan los resultados guardados del protocolo principal")
class TestTrazabilidad(unittest.TestCase):
    def test_cifras_de_la_memoria(self):
        with tempfile.TemporaryDirectory() as d:
            salida = Path(d) / "trazabilidad.csv"
            r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(SCRIPT), str(salida)], capture_output=True, text=True,
                               encoding="utf-8", cwd=RAIZ)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("discrepancias: 0", r.stdout)
            self.assertTrue(salida.exists())


if __name__ == "__main__":
    unittest.main()
