"""
Métricas por vivienda, resúmenes con intervalos de confianza por bootstrap de viviendas y comparaciones por pares.

Unidad estadística: la VIVIENDA. Las filas de una misma estancia están muy autocorrelacionadas (0,965 a una hora),
así que no son observaciones independientes. Por eso:
- la métrica principal es el MAE medio por vivienda (cada vivienda pesa lo mismo);
- los intervalos de confianza del 95 % se calculan remuestreando viviendas completas con reemplazo
  (bootstrap de percentiles);
- dos modelos se comparan por pares: la diferencia de MAE dentro de cada vivienda y el intervalo de su media.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experimentos import configuracion as C


def metricas(y: np.ndarray, pred: np.ndarray) -> dict:
    """n, MAE, RMSE, sesgo (media de ŷ − y; positivo = sobreestima) y percentil 90 del error absoluto, en °C."""
    e = pred - y
    a = np.abs(e)
    return {"n": len(y), "mae": float(a.mean()), "rmse": float(np.sqrt(np.mean(e ** 2))), "sesgo": float(e.mean()),
            "p90": float(np.percentile(a, 90))}


def intervalo(valores: np.ndarray, replicas: int = C.REPLICAS_BOOTSTRAP, semilla: int = C.SEMILLA) -> tuple[float, float]:
    """IC del 95 % de la media remuestreando las unidades (viviendas) con reemplazo, por percentiles."""
    v = np.asarray(valores, dtype=float)
    if len(v) < 2:
        return float("nan"), float("nan")
    idx = np.random.default_rng(semilla).integers(0, len(v), size=(replicas, len(v)))
    medias = v[idx].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def resumir(pv: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (conjunto, subconjunto, grupo, modelo) con la red oficial (semilla del proyecto)."""
    filas = []
    of = pv[pv.semilla == C.SEMILLA]
    for clave, x in of.groupby(["conjunto", "subconjunto", "grupo", "modelo"], sort=False):
        lo, hi = intervalo(x.mae.to_numpy())
        filas.append({**dict(zip(["conjunto", "subconjunto", "grupo", "modelo"], clave)),
                      "viviendas": len(x), "filas": int(x.n.sum()), "mae": x.mae.mean(), "mae_ic_bajo": lo, "mae_ic_alto": hi,
                      "mae_por_fila": np.average(x.mae, weights=x.n),
                      "rmse_por_fila": float(np.sqrt(np.average(x.rmse ** 2, weights=x.n))),
                      "sesgo_por_fila": np.average(x.sesgo, weights=x.n), "p90": x.p90.mean()})
    return pd.DataFrame(filas)


def comparar(pv: pd.DataFrame, pares: dict[str, list[tuple[str, str]]] = C.COMPARACIONES) -> pd.DataFrame:
    """Diferencias por pares de MAE (a − b) vivienda a vivienda, con IC del 95 % y viviendas en que «a» gana."""
    filas = []
    of = pv[pv.semilla == C.SEMILLA]
    for (conj, sub, grupo), x in of.groupby(["conjunto", "subconjunto", "grupo"], sort=False):
        t = x.pivot(index="id_home", columns="modelo", values="mae")
        for a, b in pares.get(grupo, []):
            if a not in t or b not in t:
                continue
            ab = t[[a, b]].dropna()
            d = (ab[a] - ab[b]).to_numpy()
            lo, hi = intervalo(d)
            filas.append({"conjunto": conj, "subconjunto": sub, "grupo": grupo, "a": a, "b": b, "viviendas": len(d),
                          "dif_mae": d.mean(), "dif_relativa": d.mean() / ab[b].mean(), "ic_bajo": lo, "ic_alto": hi,
                          "gana_a": int((d < 0).sum()),
                          "veredicto": "a mejor" if hi < 0 else ("b mejor" if lo > 0 else "sin diferencia clara")})
    return pd.DataFrame(filas)


def semillas(pv: pd.DataFrame) -> pd.DataFrame:
    """Variabilidad entre redes entrenadas con distintas semillas: MAE medio por vivienda de cada semilla."""
    m = pv[pv.modelo.str.startswith("mlp")]
    por = m.groupby(["conjunto", "subconjunto", "grupo", "modelo", "semilla"]).mae.mean().reset_index()
    return (por.groupby(["conjunto", "subconjunto", "grupo", "modelo"]).mae
            .agg(semillas="size", media="mean", desviacion="std", minimo="min", maximo="max").reset_index())


def resumir_episodios(pe: pd.DataFrame) -> pd.DataFrame:
    """MAE por estado de la calefacción: media por vivienda (viviendas con ese episodio) y proporción de filas."""
    of = pe[pe.semilla == C.SEMILLA]
    total = of.groupby(["conjunto", "modelo"]).n.sum()
    filas = []
    for (conj, ep, mod), x in of.groupby(["conjunto", "episodio", "modelo"], sort=False):
        lo, hi = intervalo(x.mae.to_numpy())
        filas.append({"conjunto": conj, "episodio": ep, "modelo": mod, "viviendas": len(x), "filas": int(x.n.sum()),
                      "proporcion_filas": x.n.sum() / total[(conj, mod)], "mae": x.mae.mean(), "mae_ic_bajo": lo,
                      "mae_ic_alto": hi})
    return pd.DataFrame(filas)
