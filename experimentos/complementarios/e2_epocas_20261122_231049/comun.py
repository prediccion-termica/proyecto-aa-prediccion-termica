"""Configuración común: rutas en memoria, sin modificar el código fuente de modelo_mlp/.

Fija C.DATASET = <raíz>/processed/termico_v1 y C.RESULTADOS = <esta carpeta>/resultados.
La muestra se lee de la reproducción de referencia (no se copia ni se regenera).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
MLP = RAIZ / "modelo_mlp"
TRABAJO = Path(__import__("os").environ.get("COMP_TRABAJO", AQUI.parent))  # experimentos no incluidos (ver README)
REF = TRABAJO / "e2_repro_20261122_203207"
HIST = Path(__import__("os").environ.get("PAQ_ML", RAIZ)) / "modelo_mlp" / "resultados"
sys.path.insert(0, str(MLP))
import configuracion as C  # noqa: E402

C.DATASET = Path(__import__("os").environ.get("PAQ_TERMICO", RAIZ / "data" / "processed" / "termico_v1"))
C.RESULTADOS = AQUI / "resultados"
MUESTRA = REF / "resultados" / "muestra_h4.parquet"
MODELOS = AQUI / "resultados" / "modelos"
SEMILLAS = list(range(20261021, 20261027))
PRESUPUESTOS = (60, 120)
ATOL = 1e-12

# Lo que debe quedar fijo (se comprueba, no se cambia)
FIJO = {"variables": 12, "capas": (32, 16), "activacion": "relu", "alfa_l2": 1e-4, "lote": 256, "tasa": 1e-3,
        "paciencia": 6, "mejora_minima": 1e-4, "horizonte": 4, "semilla": 20261021, "epocas_max_original": 60}
assert len(C.VARIABLES) == FIJO["variables"] and C.CAPAS_OCULTAS == FIJO["capas"] and C.ACTIVACION == "relu"
assert C.ALFA_L2 == 1e-4 and C.TAMANO_LOTE == 256 and C.TASA_APRENDIZAJE == 1e-3 and C.PACIENCIA == 6
assert C.MEJORA_MINIMA == 1e-4 and C.HORIZONTE == 4 and C.SEMILLA == 20261021 and C.EPOCAS_MAX == 60
