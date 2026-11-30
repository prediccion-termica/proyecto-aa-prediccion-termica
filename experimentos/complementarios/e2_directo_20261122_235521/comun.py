"""Configuración común del contraste MLP directo frente a incremental (h = 4, 60 min).

Fija en memoria C.DATASET = <raíz>/processed/termico_v1 y C.RESULTADOS = <esta carpeta>/resultados, sin modificar
modelo_mlp/. Comprueba que los hiperparámetros son los originales. El techo de épocas (120) se aplica solo
durante el entrenamiento (C.EPOCAS_MAX en memoria), igual que en e2_epocas_20261122_231049.
"""
import hashlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
MLP = RAIZ / "modelo_mlp"
TRABAJO = Path(__import__("os").environ.get("COMP_TRABAJO", AQUI.parent))  # experimentos no incluidos (ver README)
REF = TRABAJO / "e2_repro_20261122_203207"
EPO = AQUI.parent / "e2_epocas_20261122_231049"
HIST = Path(__import__("os").environ.get("PAQ_ML", RAIZ)) / "modelo_mlp" / "resultados"
sys.path.insert(0, str(MLP))
import configuracion as C  # noqa: E402

C.DATASET = Path(__import__("os").environ.get("PAQ_TERMICO", RAIZ / "data" / "processed" / "termico_v1"))
C.RESULTADOS = AQUI / "resultados"
MUESTRA = REF / "resultados" / "muestra_h4.parquet"
MODELOS = AQUI / "resultados" / "modelos"
SEMILLAS = list(range(20261021, 20261027))
TECHO = 120
ATOL = 1e-12

assert len(C.VARIABLES) == 12 and C.CAPAS_OCULTAS == (32, 16) and C.ACTIVACION == "relu" and C.ALFA_L2 == 1e-4
assert C.TAMANO_LOTE == 256 and C.TASA_APRENDIZAJE == 1e-3 and C.PACIENCIA == 6 and C.MEJORA_MINIMA == 1e-4
assert C.HORIZONTE == 4 and C.SEMILLA == 20261021 and C.EPOCAS_MAX == 60

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configuracion() -> dict:
    return {"variables": C.VARIABLES, "objetivo_directo": C.OBJETIVO, "objetivo_incremental": f"{C.OBJETIVO} − {C.BASE}",
            "capas_ocultas": C.CAPAS_OCULTAS, "activacion": C.ACTIVACION, "solver": "adam", "alfa_l2": C.ALFA_L2,
            "lote": C.TAMANO_LOTE, "tasa_aprendizaje": C.TASA_APRENDIZAJE, "paciencia": C.PACIENCIA,
            "mejora_minima": C.MEJORA_MINIMA, "techo_epocas": TECHO, "seleccion": "MAE en viviendas de parada (unidades del objetivo, °C/K)",
            "escalado_entradas": "StandardScaler ajustado solo con ajuste (dentro de entrenar.ajustar_mlp)",
            "escalado_objetivo": "ninguno (cada objetivo en sus unidades físicas)", "semillas": SEMILLAS,
            "horizonte": C.HORIZONTE, "muestra": str(MUESTRA), "muestra_sha256": sha(MUESTRA),
            "codigo_sha256": {f: sha(MLP / f) for f in ("configuracion.py", "datos.py", "entrenar.py", "evaluar.py")}}


def motivo(hist: list, limite: int) -> dict:
    """Motivo de parada y si el modelo seguía mejorando en parada al llegar al techo."""
    espera = 0
    for h in reversed(hist):
        if h["guardada"]:
            break
        espera += 1
    mejor = [h for h in hist if h["guardada"]][-1]
    if len(hist) < limite:
        txt = f"paciencia (detenida en la época {len(hist)})"
    elif espera >= C.PACIENCIA:
        txt = f"paciencia en la última época permitida ({limite})"
    else:
        txt = f"techo de {limite} épocas"
    ultimas = [h["mae_parada"] for h in hist[-20:]]
    return {"motivo_parada": txt, "epocas_sin_mejora_al_final": espera,
            "sigue_mejorando_en_techo": len(hist) == limite and espera < C.PACIENCIA,
            "mejora_parada_ultimas_20": (min(h["mae_parada"] for h in hist[:-20]) - mejor["mae_parada"]) if len(hist) > 20 else None,
            "mae_parada_ultimas_20": ultimas}
