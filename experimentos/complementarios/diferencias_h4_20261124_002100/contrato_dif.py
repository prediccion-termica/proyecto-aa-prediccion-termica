"""Variante de tres diferencias térmicas (h = 4, 60 min). Única variante; mismas filas que medias_h4_20261123_163331.

Entradas (orden fijo): dif_lag1_c = tmean_t0_c − tmean_lag1_c; dif_lag2_c = tmean_t0_c − tmean_lag2_c; dif_lag4_c = tmean_t0_c − tmean_lag4_c.
Objetivo sin cambios: dtmean_h4_k = tmean_t4_c − tmean_t0_c. tmean_t0_c se conserva solo para reconstruir (pronóstico = tmean_t0_c + Δ̂)
y para la persistencia; no es entrada del modelo.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
TRABAJO = Path(__import__("os").environ.get("COMP_TRABAJO", AQUI.parent))  # experimentos no incluidos (ver README)
MED = TRABAJO / "medias_h4_20261123_163331"
MAD = TRABAJO / "madrid_contrato_20261123_175456"
TRA = AQUI.parent / "transferencia_madrid_20261123_184534"
sys.path.insert(0, str(MED))
import contrato as T  # noqa: E402  (reglas, claves y huella del contrato de cuatro medias)
from contrato import C, K  # noqa: E402

C.RESULTADOS = AQUI / "resultados"  # nada de modelo_mlp escribe aquí, pero no apunta a la carpeta de cuatro medias
NIVELES = T.ENTRADAS  # entradas de la variante original (cuatro niveles)
DEFINICION = {"dif_lag1_c": ("tmean_t0_c", "tmean_lag1_c"), "dif_lag2_c": ("tmean_t0_c", "tmean_lag2_c"), "dif_lag4_c": ("tmean_t0_c", "tmean_lag4_c")}
ENTRADAS = list(DEFINICION)
BASE, NIVEL_FUTURO, OBJETIVO = T.BASE, T.NIVEL_FUTURO, T.OBJETIVO
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def diferencias(d: pd.DataFrame) -> pd.DataFrame:
    """Las tres entradas derivadas, en el orden ENTRADAS."""
    return pd.DataFrame({c: d[a].to_numpy(np.float64) - d[b].to_numpy(np.float64) for c, (a, b) in DEFINICION.items()}, index=d.index)


def matrices(d: pd.DataFrame):
    """(X de tres diferencias, Δ objetivo, base tmean_t0_c). Lee las columnas ya guardadas en las tablas de esta carpeta."""
    return d[ENTRADAS].to_numpy(np.float64), d[OBJETIVO].to_numpy(np.float64), d[BASE].to_numpy(np.float64)


def huella_madrid(d: pd.DataFrame) -> str:
    """Misma huella que madrid_contrato.json (id_home D01→1; sin id_room)."""
    return hashlib.sha256(d[T.CLAVES].assign(id_home=d.id_home.str[1:].astype(np.int64)).drop(columns="id_room").to_numpy(np.int64).tobytes()).hexdigest()
