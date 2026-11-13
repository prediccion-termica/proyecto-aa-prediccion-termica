"""
Tablas listas para Python a partir del dataset maestro (temperatura, electricidad y gas, por separado).

Convenio temporal (para evitar fugas):
- Intervalo k = [k·900, (k+1)·900) s UTC. El INSTANTE DE REFERENCIA de una fila es el final del
  intervalo k: todo lo que la fila usa como entrada procede de intervalos ≤ k (ya ocurridos).
- Los OBJETIVOS están en intervalos estrictamente posteriores: k+h con h = 1, 2, 4 (15, 30 y 60 min).
- Excepción declarada en el nombre: las columnas `ctrl_*` y `phys_*` usan la calefacción y la
  temperatura exterior MEDIDAS durante el horizonte. Representan el escenario del planificador (la
  calefacción es una decisión conocida y el tiempo, una previsión) y sirven para el modelo físico.
  Un predictor que no deba conocer el futuro no puede usarlas: `feature_columns(..., allow_control=False)`
  las excluye.
- Nada se rellena: si falta una entrada o el objetivo, la fila no se genera (objetivo) o queda NaN (entrada).

Referencias triviales (no son aprendizaje automático): persistencia (el último valor) y, en consumo,
el mismo intervalo del día anterior.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ideal import physics

BIN_S = 900
HORIZONS = (1, 2, 4)


@dataclass(frozen=True)
class HeatingRule:
    """Calefacción en marcha en un intervalo: ida de calefacción caliente (se fija con el EDA)."""

    flow_on_c: float = 40.0

    def fraction(self, ch_flow_mean: pd.Series) -> pd.Series:
        # 1 si la ida de calefacción supera el umbral; 0 si no; NaN si no hay dato.
        return (ch_flow_mean >= self.flow_on_c).astype("float64").where(ch_flow_mean.notna())


def _grid(series: pd.Series, k0: int, k1: int) -> np.ndarray:
    """Valores en una rejilla regular de intervalos [k0, k1]; NaN donde no hay dato."""
    out = np.full(k1 - k0 + 1, np.nan)
    idx = (series.index.to_numpy() // BIN_S) - k0
    ok = (idx >= 0) & (idx < len(out))
    out[idx[ok]] = series.to_numpy(dtype=float)[ok]
    return out


def _shift(a: np.ndarray, s: int) -> np.ndarray:
    """a[k − s] (s > 0, pasado) o a[k + |s|] (s < 0, futuro), con NaN fuera."""
    out = np.full_like(a, np.nan)
    if s > 0:
        out[s:] = a[:-s]
    elif s < 0:
        out[:s] = a[-s:]
    else:
        out[:] = a
    return out


def _window_mean(a: np.ndarray, start: int, end: int) -> np.ndarray:
    """Media de a[k+start .. k+end] (ambos incluidos), NaN si falta alguno."""
    cols = [_shift(a, -j) for j in range(start, end + 1)]
    return np.mean(np.vstack(cols), axis=0)


def _time_features(bin_end_utc: np.ndarray) -> dict[str, np.ndarray]:
    t = pd.to_datetime(bin_end_utc, unit="s", utc=True).tz_convert("Europe/London")
    return {"hour_local": t.hour.to_numpy() + t.minute.to_numpy() / 60, "dow": t.dayofweek.to_numpy(), "month": t.month.to_numpy()}


def weather_series(weather: pd.DataFrame, location: str, own_from: float | None) -> pd.Series:
    """Temperatura exterior (último valor del intervalo) de la estación de la zona; antes de que exista, Edimburgo."""
    w = weather.set_index(["location", "bin_start"]).temperature_c_last
    edin = w.xs("Edinburgh")
    if location == "Edinburgh" or own_from is None or pd.isna(own_from):
        return edin
    own = w.xs(location) if location in w.index.get_level_values(0) else edin.iloc[:0]
    return own.combine_first(edin[edin.index < own_from])


def thermal_rows(
    home: pd.Series,
    rooms: pd.DataFrame,
    climate: pd.DataFrame,
    heat: pd.Series,
    t_ext: pd.Series,
    *,
    calibration_until_utc: int,
    ref_every: int = 4,
) -> pd.DataFrame:
    """Filas del problema térmico de una vivienda: una por estancia, instante de referencia y horizonte."""
    out = []
    for roomid, c in climate.groupby("roomid"):
        room = rooms.loc[rooms.roomid == roomid]
        if room.empty:
            continue
        room = room.iloc[0]
        c = c.set_index("bin_start").sort_index()
        k0, k1 = int(c.index.min() // BIN_S), int(c.index.max() // BIN_S)
        temp = _grid(c.temp_last, k0, k1)
        temp_mean = _grid(c.temp_mean, k0, k1)
        hum = _grid(c.hum_last, k0, k1) if "hum_last" in c else np.full(k1 - k0 + 1, np.nan)
        ext = _grid(t_ext, k0, k1)
        h = _grid(heat, k0, k1) if bool(room.has_radiators) else np.zeros(k1 - k0 + 1)
        k = np.arange(k0, k1 + 1)
        bin_end = (k + 1) * BIN_S
        prior = physics.priors(room.floor_area_m2, room.height_m, home.build_era, bool(room.has_radiators))
        cal_mask = bin_end <= calibration_until_utc
        tau, n_cool = physics.tau_from_cooldowns(np.where(cal_mask, temp, np.nan), ext, np.where(np.isnan(h), 1.0, h)) if prior else (None, 0)
        cal = physics.calibrated(prior, tau) if (prior and tau) else None
        feats = {
            "temp_t0": temp,
            "temp_mean_t0": temp_mean,
            **{f"temp_lag{j}": _shift(temp, j) for j in (1, 2, 4)},
            "hum_t0": hum,
            "text_t0": ext,
            "text_lag4": _shift(ext, 4),
            "heat_t0": h,
            "heat_last_1h": _window_mean(h, -3, 0),
            "heat_last_6h": _window_mean(h, -23, 0),
            **_time_features(bin_end),
        }
        sel = (np.arange(len(k)) % ref_every == 0) & np.isfinite(temp)
        for hz in HORIZONS:
            target = _shift(temp, -hz)
            text_path = np.vstack([_shift(ext, -j) for j in range(1, hz + 1)]).T
            heat_path = np.vstack([_shift(h, -j) for j in range(1, hz + 1)]).T
            rows = sel & np.isfinite(target)
            d = {key: v[rows] for key, v in feats.items()}
            d["homeid"] = np.full(rows.sum(), int(home.homeid), dtype="int32")
            d["roomid"] = np.full(rows.sum(), int(roomid), dtype="int32")
            d["ref_utc"] = bin_end[rows]
            d["horizon_steps"] = np.full(rows.sum(), hz, dtype="int8")
            d["target_temp"] = target[rows]
            d["ctrl_text_mean"] = np.mean(text_path[rows], axis=1) if rows.any() else np.array([])
            d["ctrl_heat_mean"] = np.mean(heat_path[rows], axis=1) if rows.any() else np.array([])
            d["persistence"] = temp[rows]
            for name, p in (("phys_prior", prior), ("phys_cal", cal)):
                if p is None:
                    d[name] = np.full(rows.sum(), np.nan)
                else:
                    d[name] = physics.predict(temp[rows], text_path[rows], np.nan_to_num(heat_path[rows], nan=0.0), p)
                    # Si falta la temperatura exterior o el estado de la calefacción en algún paso del horizonte,
                    # la física no puede calcularse (no se supone «apagada» por falta de dato).
                    missing = ~np.all(np.isfinite(text_path[rows]), axis=1) | ~np.all(np.isfinite(heat_path[rows]), axis=1)
                    d[name][missing] = np.nan
            d["in_calibration_window"] = d["ref_utc"] <= calibration_until_utc
            d["tau_cal_h"] = np.full(rows.sum(), np.nan if tau is None else tau)
            d["n_cooldowns"] = np.full(rows.sum(), n_cool, dtype="int16")
            out.append(pd.DataFrame(d))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def energy_rows(homeid: int, energy: pd.Series, covered: pd.Series | None, t_ext: pd.Series, heat: pd.Series | None, *, prefix: str, min_cover: float = 0.9) -> pd.DataFrame:
    """Filas de consumo (electricidad o gas) a horizonte de 15 min y 1 h, con referencia cada hora."""
    if energy.empty:
        return pd.DataFrame()
    k0, k1 = int(energy.index.min() // BIN_S), int(energy.index.max() // BIN_S)
    e = _grid(energy, k0, k1)
    if covered is not None:
        cov = _grid(covered, k0, k1)
        e = np.where(cov >= min_cover * BIN_S, e, np.nan)  # intervalo poco cubierto = sin dato, no cero
    k = np.arange(k0, k1 + 1)
    bin_end = (k + 1) * BIN_S
    ext = _grid(t_ext, k0, k1)
    h = _grid(heat, k0, k1) if heat is not None else np.full(len(k), np.nan)
    sum_next = lambda a, n: np.sum(np.vstack([_shift(a, -j) for j in range(1, n + 1)]), axis=0)  # noqa: E731
    sum_last = lambda a, n: np.sum(np.vstack([_shift(a, j) for j in range(0, n)]), axis=0)  # noqa: E731
    d = {
        f"{prefix}_t0_wh": e,
        f"{prefix}_last_1h_wh": sum_last(e, 4),
        f"{prefix}_last_24h_wh": sum_last(e, 96),
        f"{prefix}_same_15m_yesterday_wh": _shift(e, 96 - 1),  # el intervalo k+1 de ayer: k+1−96
        f"{prefix}_same_1h_yesterday_wh": sum_next(_shift(e, 96), 4),
        "text_t0": ext,
        "heat_last_1h": _window_mean(h, -3, 0),
        **_time_features(bin_end),
        f"target_{prefix}_next_15m_wh": _shift(e, -1),
        f"target_{prefix}_next_1h_wh": sum_next(e, 4),
    }
    sel = (k % 4 == 3) & np.isfinite(d[f"target_{prefix}_next_1h_wh"])  # referencia en punto
    out = pd.DataFrame({key: v[sel] for key, v in d.items()})
    out.insert(0, "ref_utc", bin_end[sel])
    out.insert(0, "homeid", np.full(sel.sum(), homeid, dtype="int32"))
    return out


# Columnas que NUNCA son entradas (identificadores, objetivos, predicciones o información del futuro).
NOT_FEATURES = ("homeid", "roomid", "ref_utc", "horizon_steps", "in_calibration_window", "n_cooldowns")


def feature_columns(df: pd.DataFrame, *, allow_control: bool) -> list[str]:
    """Entradas legítimas. Con allow_control=False se excluye lo que mira al horizonte (ctrl_*, phys_*)."""
    cols = []
    for c in df.columns:
        if c in NOT_FEATURES or c.startswith("target_") or c == "persistence" or c == "tau_cal_h":
            continue
        if not allow_control and (c.startswith("ctrl_") or c.startswith("phys_")):
            continue
        cols.append(c)
    return cols


def write_partition(df: pd.DataFrame, out_dir: Path, homeid: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"home{homeid}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    return path