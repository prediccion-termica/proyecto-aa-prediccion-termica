"""
Particiones reproducibles por VIVIENDA completa (entrenamiento, validación y prueba).

Por qué por vivienda: la pregunta es si se generaliza a casas que el modelo no ha visto. Si filas de
una misma casa estuvieran en entrenamiento y en prueba, el modelo podría «reconocer» la casa (fuga).

Reglas (docs/particiones.md):
1. Solo viviendas elegibles (criterios en el manifiesto, calculados con la calidad de los datos).
2. Reparto estratificado por tipo de instalación y de vivienda, con una semilla fija; el reparto de cada
   estrato usa el método del mayor resto para respetar las proporciones.
3. Ventana de calibración por vivienda: los primeros `calibration_days` días de datos de cada vivienda
   son los únicos que puede usar la física «calibrada» de esa vivienda (también en prueba: así se imita
   a la app, que calibra con una medición inicial). Las métricas se calculan DESPUÉS de esa ventana.
4. El conjunto de prueba no se usa para elegir nada (ni variables, ni filtros, ni hiperparámetros, ni
   normalizaciones). Las normalizaciones se ajustan solo con entrenamiento (`fit_scaler`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")


def _largest_remainder(n: int, fractions: tuple[float, float, float]) -> list[int]:
    raw = [n * f for f in fractions]
    counts = [int(np.floor(x)) for x in raw]
    order = sorted(range(3), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    return counts


def make_splits(homes: pd.DataFrame, eligible: pd.Series, *, seed: int, fractions=(0.6, 0.2, 0.2), strata=("install_type", "hometype")) -> pd.DataFrame:
    """Asigna cada vivienda elegible a un conjunto. `eligible`: Series bool indexada por homeid."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Las proporciones deben sumar 1")
    rng = np.random.default_rng(seed)
    h = homes[homes.homeid.isin(eligible[eligible].index)].copy()
    if h.empty:
        raise ValueError("No hay ninguna vivienda elegible: revisa la extracción o los criterios")
    # Concatenación columna a columna: robusta con cualquier número de estratos.
    key = h[strata[0]].astype(str)
    for col in strata[1:]:
        key = key + "|" + h[col].astype(str)
    h["_stratum"] = key
    rows = []
    for stratum in sorted(h._stratum.unique()):
        ids = np.sort(h.loc[h._stratum == stratum, "homeid"].to_numpy())
        ids = rng.permutation(ids)
        counts = _largest_remainder(len(ids), fractions)
        start = 0
        for split, c in zip(SPLITS, counts):
            rows += [{"homeid": int(x), "split": split, "stratum": stratum} for x in ids[start : start + c]]
            start += c
    return pd.DataFrame(rows).sort_values("homeid").reset_index(drop=True)


def calibration_start(first_ts: int, bins: np.ndarray, *, min_bins: int = 48) -> int:
    """Inicio de la ventana de calibración de una vivienda (solo con la DISPONIBILIDAD de datos).

    Entradas: `first_ts`, primera lectura de temperatura de la vivienda (s UTC); `bins`, inicios (s UTC) de
    los intervalos de 15 min en los que alguna estancia tiene lectura de temperatura.
    Salida: instante (s UTC) desde el que se cuentan los días de calibración.

    Regla: se mantiene la primera lectura si en las 24 h siguientes hay al menos `min_bins` intervalos con
    dato (48 de 96 = cobertura ≥ 50 %, el mismo mínimo que la elegibilidad). Si no, la primera lectura es una
    prueba suelta de instalación seguida de silencio (viviendas 82, 89, 115, 170, 236 y 226: 1–2 intervalos
    el día 0 y nada durante 7–118 días), y la ventana empieza en el primer intervalo cuyas 24 h siguientes sí
    alcanzan ese mínimo. Nunca se mira el valor de una temperatura.
    """
    b = np.unique(np.asarray(bins, dtype=np.int64))
    if not len(b):
        return int(first_ts)
    # Intervalos con dato en [b_i, b_i + 24 h) para cada intervalo b_i.
    n_next = np.searchsorted(b, b + 86400, side="left") - np.arange(len(b))
    if n_next[0] >= min_bins:
        return int(first_ts)  # caso normal: no cambia nada respecto al criterio original
    ok = np.flatnonzero(n_next >= min_bins)
    return int(b[ok[0]]) if len(ok) else int(first_ts)


def calibration_windows(first_data_utc: pd.Series, calibration_days: int) -> pd.Series:
    """Instante (s UTC) hasta el que cada vivienda puede usarse para calibrar la física."""
    return (first_data_utc + calibration_days * 86400).astype("int64")


def manifest(assign: pd.DataFrame, *, seed: int, fractions, strata, criteria: dict, calibration_until: pd.Series, calibration_days: int) -> dict:
    lists = {s: sorted(int(x) for x in assign.loc[assign.split == s, "homeid"]) for s in SPLITS}
    digest = hashlib.sha256(json.dumps(lists, sort_keys=True).encode()).hexdigest()
    return {
        "version": 1,
        "seed": seed,
        "fractions": dict(zip(SPLITS, fractions)),
        "strata": list(strata),
        "criteria": criteria,
        "calibration_days": calibration_days,
        "homes": lists,
        "counts": {s: len(v) for s, v in lists.items()},
        "by_stratum": assign.groupby(["stratum", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "calibration_until_utc": {str(k): int(v) for k, v in calibration_until.items()},
        "sha256": digest,
    }


def save_manifest(m: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(m["homes"], sort_keys=True).encode()).hexdigest()
    if digest != m["sha256"]:
        raise ValueError("El manifiesto de particiones se ha modificado (la huella no coincide)")
    return m


def split_of(m: dict) -> dict[int, str]:
    return {h: s for s, hs in m["homes"].items() for h in hs}


def fit_scaler(train: pd.DataFrame, columns: list[str]) -> dict[str, tuple[float, float]]:
    """Media y desviación SOLO con entrenamiento (para quien vaya a normalizar); nada se aplica aquí."""
    return {c: (float(train[c].mean()), float(train[c].std(ddof=0)) or 1.0) for c in columns}