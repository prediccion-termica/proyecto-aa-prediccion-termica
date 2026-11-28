"""
Datos de los experimentos finales: qué viviendas, qué filas y qué muestras.

- Reparto de viviendas idéntico al de la Entrega 2: las de entrenamiento se dividen en «ajuste» (80 %) y
  «parada» (20 %, para la parada temprana y el α del ridge); validación y prueba son las de `splits/`.
- Filas admitidas de cada grupo (`configuracion.POBLACIONES`): horizonte de 1 h, fuera de la ventana de
  calibración de la física y casos completos. No se imputa nada.
- Muestras de ajuste y de parada con el mismo cupo por vivienda (la métrica principal es el error medio por
  vivienda; así ninguna vivienda con muchos datos domina el ajuste).

La prueba solo se lee desde `ejecutar.py prueba`, que se puede ejecutar una única vez.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experimentos import configuracion as C

ID = ["id_home", "id_room", "id_ref_utc", "id_horizon_steps", "meta_in_calibration_window", "meta_has_radiators",
      "t_month", "t_hour_local"]


def columnas() -> list[str]:
    """Todas las columnas que necesita cualquier grupo (sin repetir)."""
    cols = list(ID)
    for p in C.POBLACIONES.values():
        cols += [c for c in p["requeridas"] if c not in cols]
    return cols


def viviendas() -> dict[str, list[int]]:
    """{'ajuste', 'parada', 'validacion', 'prueba'}: listas de homeid. Mismo sorteo que la Entrega 2."""
    m = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
    train = sorted(m["homes"]["train"])
    rng = np.random.default_rng(C.SEMILLA)
    parada = sorted(rng.choice(train, size=math.ceil(C.FRACCION_PARADA * len(train)), replace=False).tolist())
    return {"ajuste": [h for h in train if h not in parada], "parada": parada,
            "validacion": sorted(m["homes"]["validation"]), "prueba": sorted(m["homes"]["test"])}


def leer_vivienda(home: int) -> pd.DataFrame:
    """Filas de una vivienda en el horizonte del experimento (las columnas que hacen falta, nada más)."""
    f = C.DATASET / f"home{home}.parquet"
    if not f.exists():
        return pd.DataFrame(columns=columnas())
    return pd.read_parquet(f, columns=columnas(), filters=[("id_horizon_steps", "==", C.HORIZONTE)])


def admitidas(d: pd.DataFrame, grupo: str) -> pd.DataFrame:
    """Filas de `d` que entran en el grupo: fuera de la ventana de calibración y casos completos."""
    p = C.POBLACIONES[grupo]
    ok = (d.id_horizon_steps == C.HORIZONTE).to_numpy() & ~d.meta_in_calibration_window.astype(bool).to_numpy()
    ok &= np.isfinite(d[p["requeridas"]].to_numpy(float)).all(axis=1)
    if p["solo_con_radiador"]:
        ok &= d.meta_has_radiators.astype(bool).to_numpy()
    return d[ok].sort_values(["id_room", "id_ref_utc"]).reset_index(drop=True)


def episodio(d: pd.DataFrame) -> np.ndarray:
    """Estado de la calefacción alrededor de cada fila: la última hora (medida) y la próxima (plan)."""
    antes, despues = d.heat_last_1h.to_numpy(float), d.ctrl_heat_mean.to_numpy(float)
    return np.select([(antes == 0) & (despues == 0), (antes == 1) & (despues == 1)], ["apagada", "encendida"], "cambio")


def muestra_vivienda(d: pd.DataFrame, home: int, cupo: int, grupo: str) -> pd.DataFrame:
    """`cupo` filas al azar (todas si hay menos). El sorteo depende solo de (semilla, grupo, vivienda).

    En el grupo «comun» el sorteo es el mismo que en la Entrega 2 (semilla, vivienda): la muestra es idéntica,
    así que cualquier cambio en sus resultados se debe solo a la nueva optimización.
    """
    clave = [C.SEMILLA, home] if grupo == "comun" else [C.SEMILLA, list(C.POBLACIONES).index(grupo), home]
    u = np.random.default_rng(clave).random(len(d))
    idx = np.argsort(u, kind="stable")[:cupo]
    return d.iloc[idx]


def preparar_muestras(grupos_viv: dict | None = None) -> dict[str, pd.DataFrame]:
    """Muestras de ajuste y de parada de cada grupo, leyendo cada vivienda de entrenamiento una sola vez."""
    grupos_viv = grupos_viv or viviendas()
    partes = {g: [] for g in C.POBLACIONES}
    for conjunto, total in (("ajuste", C.TAMANO_MUESTRA), ("parada", C.TAMANO_PARADA)):
        cupo = math.ceil(total / len(grupos_viv[conjunto]))
        for h in grupos_viv[conjunto]:
            d = leer_vivienda(h)
            for g in C.POBLACIONES:
                a = admitidas(d, g)
                if len(a):
                    partes[g].append(muestra_vivienda(a, h, cupo, g).assign(conjunto=conjunto))
    return {g: pd.concat(p, ignore_index=True) for g, p in partes.items() if p}


def matrices(d: pd.DataFrame, base: str, variables: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, r, base): entradas, objetivo de la corrección r = y − base, y la base (°C)."""
    b = d[base].to_numpy(float)
    return d[variables].to_numpy(float), d[C.OBJETIVO].to_numpy(float) - b, b


def ruta_muestra(grupo: str) -> Path:
    return C.RESULTADOS / f"muestra_{grupo}.parquet"
