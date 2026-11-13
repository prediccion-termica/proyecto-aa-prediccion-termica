"""
Dataset maestro de IDEAL: tablas ordenadas, independientes de cualquier algoritmo.

Entrada: los agregados por sensor de `extract.py` (`data/interim/{pasada}/{kind}/home{h}_sensor{id}.parquet`
y sus manifiestos) y la meteorología de `weather.py`. Salida en `data/master/` (Parquet, zstd):

- Tablas estáticas (catalog.py): `homes`, `rooms`, `sensors`, `appliances`.
- `weather` (por zona) y `home_weather` (estación de cada vivienda y desde cuándo tiene la suya).
- Series a 15 min, UNA CARPETA POR FAMILIA Y UN ARCHIVO POR VIVIENDA (para no cargar nunca todo en
  memoria): `room_climate/`, `boiler/`, `radiators/`, `electricity/`, `circuits/`, `appliances_power/`,
  `gas/`. `bin_start` en segundos UTC; una fila solo si hubo lecturas: nada se rellena ni se interpola.
- Calidad: `sensor_quality` (una fila por sensor extraído) y `extraction_log` (manifiestos unidos).
"""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import pandas as pd

from ideal.catalog import build_catalog

BIN_S = 900
NAME = re.compile(r"home(?P<homeid_n>\d+)_(?P<roomtype>[a-z]+)(?P<roomid_n>\d+)_sensor(?P<sensorid_n>[0-9c]+)_(?P<box>[a-z-]+)_(?P<stype>[a-z0-9_-]+)\.csv")
BOILER = {"central-heating-flow": "ch_flow", "central-heating-return": "ch_return", "hot-water-hot-pipe": "hw_hot", "hot-water-cold-pipe": "hw_cold"}
STATS = ["n", "mean", "min", "max", "last", "last_offset_s"]


def read_manifests(interim: Path) -> pd.DataFrame:
    """Une los manifiestos de todas las pasadas (la última línea de cada entrada manda)."""
    rows = []
    for m in sorted(Path(interim).glob("*/manifest.jsonl")):
        for line in m.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["pass"] = m.parent.name
                rows.append(r)
    if not rows:
        return pd.DataFrame()
    log = pd.DataFrame(rows).drop_duplicates("name", keep="last")
    parts = log.name.str.extract(NAME)
    log = log.join(parts[["roomtype", "roomid_n", "box", "stype"]])
    log["roomid"] = pd.to_numeric(log.roomid_n, errors="coerce").astype("Int32")
    log["sensorid"] = log.sensorid.astype(str)
    return log.drop(columns=["roomid_n"])


def _load(interim: Path, r) -> pd.DataFrame:
    df = pd.read_parquet(Path(interim) / r["pass"] / r["kind"] / f"home{r['homeid']}_sensor{r['sensorid']}.parquet")
    return df.assign(homeid=int(r["homeid"]), roomid=r["roomid"], sensorid=r["sensorid"])


def _frames(interim, rows: pd.DataFrame, extra: dict[str, str] | None = None) -> pd.DataFrame:
    parts = []
    for _, r in rows.iterrows():
        d = _load(interim, r)
        for col, src in (extra or {}).items():
            d[col] = r[src]
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def home_series(interim: Path, log_home: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Todas las familias de series de UNA vivienda (filas de su manifiesto con estado ok)."""
    ok = log_home[log_home.status == "ok"]
    out: dict[str, pd.DataFrame] = {}
    room = ok.box.eq("room")
    temp = _frames(interim, ok[room & ok.stype.eq("temperature")])
    if not temp.empty:
        temp = temp.rename(columns={c: f"temp_{c}" for c in STATS}).rename(columns={"sensorid": "temp_sensorid"})
        hum = _frames(interim, ok[room & ok.stype.eq("humidity")])
        keys = ["homeid", "roomid", "bin_start"]
        if not hum.empty:
            hum = hum.rename(columns={c: f"hum_{c}" for c in STATS}).drop(columns=["sensorid"]).groupby(keys, as_index=False).first()
            temp = temp.merge(hum, on=keys, how="left")
        out["room_climate"] = temp
    probe = ok.box.eq("tempprobe")
    b = _frames(interim, ok[probe & ok.stype.isin(list(BOILER))], {"probe": "stype"})
    if not b.empty:
        wide = b.pivot_table(index=["homeid", "bin_start"], columns="probe", values=["mean", "last", "n"], aggfunc="first")
        wide.columns = [f"{BOILER[p]}_{stat}" for stat, p in wide.columns]
        out["boiler"] = wide.reset_index()
    rad = _frames(interim, ok[probe & ok.stype.isin(["radiator-input", "radiator-output"])], {"probe": "stype"})
    if not rad.empty:
        out["radiators"] = rad
    mains = _frames(interim, ok[ok.box.eq("electric-mains")])
    if not mains.empty:
        out["electricity"] = mains.drop(columns=["roomid"]).rename(columns={"n": "mains_n", "energy_wh": "mains_wh", "covered_s": "mains_covered_s", "max_w": "mains_max_w"})
    circ = _frames(interim, ok[ok.box.eq("electric-subcircuit")], {"circuit": "stype"})
    if not circ.empty:
        out["circuits"] = circ
    app = _frames(interim, ok[ok.box.eq("electric-appliance")], {"appliance": "stype"})
    if not app.empty:
        out["appliances_power"] = app
    gas = _frames(interim, ok[ok.box.eq("gas-pulse")])
    if not gas.empty:
        out["gas"] = gas.drop(columns=["roomid"]).rename(columns={"n": "gas_n", "energy_wh": "gas_wh"})
    return out


def home_weather(homes: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Estación de cada vivienda: la de su zona desde que tiene datos; antes, Edimburgo (marcado)."""
    first = weather.dropna(subset=["temperature_c_mean"]).groupby("location", observed=True).bin_start.min()
    return pd.DataFrame(
        {
            "homeid": homes.homeid,
            "location": homes.location.astype(str),
            "own_station_from_utc": homes.location.astype(str).map(first).astype("Int64"),
            "fallback_location": "Edinburgh",
        }
    )


def sensor_quality(log: pd.DataFrame) -> pd.DataFrame:
    """Cobertura por sensor: intervalos con datos frente a los que caben entre la primera y la última lectura."""
    ok = log[log.status == "ok"].copy()
    ok["span_bins"] = ((ok.last_ts // BIN_S - ok.first_ts // BIN_S) + 1).astype("Int64")
    ok["bins_with_data"] = ok.rows_out.astype("Int64")
    ok["coverage"] = (ok.bins_with_data / ok.span_bins).astype("float64")
    ok["days"] = (ok.last_ts - ok.first_ts) / 86400
    cols = ["homeid", "roomid", "sensorid", "box", "stype", "kind", "first_ts", "last_ts", "days", "span_bins", "bins_with_data", "coverage", "rows_read", "anomalies"]
    return ok[[c for c in cols if c in ok.columns]].reset_index(drop=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def build_master(metadata_dir: Path, interim: Path, out: Path, *, homes_filter: set[int] | None = None) -> dict:
    """Escribe el dataset maestro vivienda a vivienda. Devuelve filas por tabla."""
    out = Path(out)
    tables = build_catalog(metadata_dir)
    summary: dict[str, int] = {}
    for name, df in tables.items():
        _write(df, out / f"{name}.parquet")
        summary[name] = len(df)
    weather_path = Path(interim) / "weather" / "weather_15min.parquet"
    if weather_path.exists():
        w = pd.read_parquet(weather_path)
        _write(w, out / "weather.parquet")
        _write(home_weather(tables["homes"], w), out / "home_weather.parquet")
        summary["weather"] = len(w)
    log = read_manifests(interim)
    if log.empty:
        return summary
    _write(sensor_quality(log), out / "sensor_quality.parquet")
    _write(log.assign(discarded=log.discarded.map(json.dumps)), out / "extraction_log.parquet")
    for homeid, lh in log.groupby("homeid"):
        if homes_filter and int(homeid) not in homes_filter:
            continue
        for family, df in home_series(interim, lh).items():
            _write(df, out / family / f"home{int(homeid)}.parquet")
            summary[family] = summary.get(family, 0) + len(df)
        gc.collect()
    (out / "tables.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary