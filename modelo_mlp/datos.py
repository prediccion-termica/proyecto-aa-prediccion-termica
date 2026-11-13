"""
Datos del primer experimento: qué viviendas, qué filas y qué muestra.

Qué hace:
  1. Reparte las viviendas: las de ENTRENAMIENTO se dividen en «ajuste» (80 %) y «parada» (20 %, solo para la
     parada temprana y para elegir el α del ridge); las de VALIDACIÓN se reservan para comparar modelos.
     La prueba no se lee nunca en este módulo.
  2. Filtra las filas admitidas por el contrato (horizonte, fuera de la ventana de calibración y casos completos).
  3. Construye una muestra reproducible de ~200 000 filas de ajuste con el MISMO cupo por vivienda, más
     ~50 000 de parada, y comprueba que conserva la diversidad de la población.
Qué recibe: `data/processed/termico_v1/home*.parquet` y `splits/particiones.json` (no se modifican).
Qué produce (al ejecutarlo): `resultados/muestra_h{H}.parquet` y `resultados/diversidad_muestra_h{H}.csv`.
Papel: todo lo que entra en el entrenamiento sale de aquí.

Uso: .venv/Scripts/python.exe -I machine_learning/modelo_mlp/datos.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configuracion as C  # noqa: E402

COLUMNAS = ["id_home", "id_room", "id_ref_utc", "id_horizon_steps", "meta_in_calibration_window",
            "t_month", "t_hour_local", "base_physF_cal_c"] + C.REQUERIDAS


def viviendas() -> dict[str, list[int]]:
    """Reparto de viviendas. Devuelve {'ajuste', 'parada', 'validacion'} con listas de homeid.

    Las viviendas de parada se sortean con la semilla entre las de entrenamiento: así la parada temprana mide
    el error en viviendas que el modelo NO ha visto, igual que la validación, sin gastar la validación.
    """
    m = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
    train = sorted(m["homes"]["train"])
    rng = np.random.default_rng(C.SEMILLA)
    parada = sorted(rng.choice(train, size=math.ceil(C.FRACCION_PARADA * len(train)), replace=False).tolist())
    ajuste = [h for h in train if h not in parada]
    return {"ajuste": ajuste, "parada": parada, "validacion": sorted(m["homes"]["validation"])}


def filas_admitidas(home: int, horizonte: int = C.HORIZONTE) -> pd.DataFrame:
    """Filas de una vivienda que cumplen el contrato del escenario F común.

    Regla: horizonte = `horizonte`, fuera de la ventana de calibración (esos días se reservan para calibrar la
    física y nunca se evalúan) y todas las columnas REQUERIDAS finitas (casos completos, sin imputar).
    Devuelve un DataFrame ordenado por (estancia, instante); vacío si la vivienda no tiene filas.
    """
    f = C.DATASET / f"home{home}.parquet"
    if not f.exists():
        return pd.DataFrame(columns=COLUMNAS)
    d = pd.read_parquet(f, columns=COLUMNAS, filters=[("id_horizon_steps", "==", horizonte)])
    ok = ~d.meta_in_calibration_window & np.isfinite(d[C.REQUERIDAS].to_numpy(float)).all(axis=1)
    return d[ok].sort_values(["id_room", "id_ref_utc"]).reset_index(drop=True)


def muestra_vivienda(d: pd.DataFrame, home: int, cupo: int) -> pd.DataFrame:
    """Muestra uniforme sin reemplazo de `cupo` filas de una vivienda (todas si tiene menos).

    Cada fila recibe un número aleatorio u de un generador con semilla (SEMILLA, vivienda), así que la muestra
    no depende del orden en que se procesen las viviendas. Se guardan las filas de menor u. La columna `orden`
    (rango de u) permite tomar submuestras anidadas para la curva de aprendizaje.
    """
    u = np.random.default_rng([C.SEMILLA, home]).random(len(d))
    idx = np.argsort(u, kind="stable")[:cupo]
    return d.iloc[idx].assign(orden=np.arange(len(idx)))


def matrices(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, Δ, base): entradas, corrección objetivo Δ = y − T(k) en K, y la base T(k) en °C."""
    base = d[C.BASE].to_numpy(float)
    return d[C.VARIABLES].to_numpy(float), d[C.OBJETIVO].to_numpy(float) - base, base


def ruta_muestra(horizonte: int = C.HORIZONTE) -> Path:
    return C.RESULTADOS / f"muestra_h{horizonte}.parquet"


def preparar_muestra(horizonte: int = C.HORIZONTE) -> pd.DataFrame:
    """Muestra de ajuste (cupo igual por vivienda) y de parada, y comprobación de diversidad.

    Por qué el mismo cupo por vivienda: queremos un modelo que generalice a viviendas NUEVAS y la métrica
    principal es el MAE medio por vivienda. Con un muestreo proporcional a las filas, las viviendas con más datos
    dominarían el ajuste (en h = 4, la mayor tiene 3,1 veces las filas de la mediana y 22 veces las de la menor). Dentro de cada vivienda la muestra
    es uniforme, así que conserva sus estaciones, horas y estados en la proporción en que se midieron.
    """
    grupos = viviendas()
    partes, resumen = [], []
    for grupo, total in (("ajuste", C.TAMANO_MUESTRA), ("parada", C.TAMANO_PARADA)):
        cupo = math.ceil(total / len(grupos[grupo]))
        for h in grupos[grupo]:
            d = filas_admitidas(h, horizonte)
            if d.empty:
                continue
            resumen.append(_estadisticos(d, grupo, "poblacion"))
            partes.append(muestra_vivienda(d, h, cupo).assign(grupo=grupo))
    m = pd.concat(partes, ignore_index=True)
    for grupo in ("ajuste", "parada"):
        resumen.append(_estadisticos(m[m.grupo == grupo], grupo, "muestra"))
    C.RESULTADOS.mkdir(parents=True, exist_ok=True)
    m.to_parquet(ruta_muestra(horizonte), index=False)
    div = _diversidad(resumen)
    div.to_csv(C.RESULTADOS / f"diversidad_muestra_h{horizonte}.csv", index=False)
    return m


# Histogramas de paso fijo: permiten sumar la población vivienda a vivienda sin tenerla entera en memoria.
_BORDES = {"tin_t0_c": np.arange(0, 40.05, 0.1), "ext_t0_c": np.arange(-25, 40.05, 0.1),
           "delta": np.arange(-10, 10.005, 0.01), "hum_t0_pct": np.arange(0, 100.5, 0.5)}


def _estadisticos(d: pd.DataFrame, grupo: str, conjunto: str) -> dict:
    delta = d[C.OBJETIVO].to_numpy(float) - d[C.BASE].to_numpy(float)
    vals = {"tin_t0_c": d.tin_t0_c.to_numpy(float), "ext_t0_c": d.ext_t0_c.to_numpy(float), "delta": delta,
            "hum_t0_pct": d.hum_t0_pct.to_numpy(float)}
    mes, hora = d.t_month.to_numpy(), d.t_hour_local.to_numpy(float)
    return {"grupo": grupo, "conjunto": conjunto, "n": len(d), "viviendas": set(d.id_home.unique()),
            "estancias": d.id_room.nunique(),
            "hist": {k: np.histogram(v, bins=_BORDES[k])[0] for k, v in vals.items()},
            "estacion": np.bincount(np.select([np.isin(mes, [12, 1, 2]), np.isin(mes, [3, 4, 5]), np.isin(mes, [6, 7, 8])], [0, 1, 2], 3), minlength=4),
            "franja": np.bincount((hora // 6).astype(int), minlength=4)}


def _diversidad(resumen: list[dict]) -> pd.DataFrame:
    """Tabla población frente a muestra: proporciones por estación y franja, y cuantiles de T, T_ext, HR y Δ."""
    filas = []
    for (grupo, conjunto), rs in pd.DataFrame(resumen).groupby(["grupo", "conjunto"]):
        n = int(rs.n.sum())
        row = {"grupo": grupo, "conjunto": conjunto, "filas": n, "viviendas": len(set().union(*rs.viviendas)),
               "estancias": int(rs.estancias.sum()) if conjunto == "poblacion" else int(rs.estancias.iloc[0])}
        est, fr = sum(rs.estacion), sum(rs.franja)
        for i, nombre in enumerate(["invierno", "primavera", "verano", "otono"]):
            row[f"prop_{nombre}"] = round(est[i] / n, 4)
        for i, nombre in enumerate(["00-06h", "06-12h", "12-18h", "18-24h"]):
            row[f"prop_{nombre}"] = round(fr[i] / n, 4)
        for var, bordes in _BORDES.items():
            cum = np.cumsum(sum(r[var] for r in rs["hist"])) / n
            for q in (0.05, 0.5, 0.95):
                row[f"{var}_p{int(q * 100)}"] = round(float(bordes[np.searchsorted(cum, q) + 1]), 3)
        filas.append(row)
    return pd.DataFrame(filas)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = preparar_muestra()
    print(m.groupby("grupo").agg(filas=("id_home", "size"), viviendas=("id_home", "nunique"), estancias=("id_room", "nunique")))
    print(pd.read_csv(C.RESULTADOS / f"diversidad_muestra_h{C.HORIZONTE}.csv").T.to_string())