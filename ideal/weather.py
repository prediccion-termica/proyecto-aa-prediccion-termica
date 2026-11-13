"""
Meteorología de IDEAL a intervalos de 15 min (UTC).

`household_sensors.zip` contiene un solo archivo, `sensordata/weatherreading.csv.gz`, con columnas
`feedid,time,value` de todas las estaciones juntas. `metadata/weatherfeed.csv` dice qué es cada feed
(estación y variable). Comprobado el 21/10/2026: el archivo trae también los feeds 6–15, que NO están en
los metadatos. Sin saber de qué estación ni de qué variable son, se excluyen (se cuentan en el resumen).

Escalas (documentación de IDEAL): temperatura en 0,1 °C, humedad en 0,1 %, viento en 0,1 km/h (0 =
menos de 1 km/h), dirección en 16 rumbos y «conditions» en texto. Las lecturas son cada ~15 min: en cada
intervalo se guarda la media, el número de lecturas y la última (la última es la conocida al final del
intervalo; la media mira dentro del intervalo, cuidado con las fugas al usarla).

Uso: python -I machine_learning/ideal/weather.py --zip DS_10283_3647.zip --metadata IDEAL_Dataset/metadata --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.zipstream import iter_entries  # noqa: E402

BIN_S = 900
NUMERIC = {"temperature": ("temperature_c", 0.1), "humidity": ("humidity_pct", 0.1), "windspeed": ("wind_kph", 0.1)}
TEXT = {"winddirection": "wind_direction", "conditions": "conditions"}


def feeds(metadata_dir: str | Path) -> pd.DataFrame:
    """Feeds descritos en los metadatos, SIN la URL (lleva una clave de API de terceros)."""
    f = pd.read_csv(Path(metadata_dir) / "weatherfeed.csv", usecols=["feedid", "weather_type", "locationid", "unit"])
    return f.rename(columns={"locationid": "location"})


def aggregate_weather(text_stream, feed_table: pd.DataFrame, chunksize: int = 500_000) -> tuple[pd.DataFrame, dict]:
    """Agrega el CSV de meteorología a 15 min por estación. Devuelve (tabla ancha, resumen)."""
    known = feed_table.set_index("feedid")
    parts = []
    summary = {"rows": 0, "unknown_feed_rows": 0, "bad_rows": 0, "unknown_feeds": set()}
    for chunk in pd.read_csv(text_stream, chunksize=chunksize, dtype={"feedid": "Int64", "time": "string", "value": "string"}):
        summary["rows"] += len(chunk)
        ok = chunk.feedid.isin(known.index)
        summary["unknown_feed_rows"] += int((~ok & chunk.feedid.notna()).sum())
        summary["unknown_feeds"].update(int(x) for x in chunk.feedid[~ok].dropna().unique())
        chunk = chunk[ok]
        ts = pd.to_datetime(chunk.time, format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
        good = ts.notna()
        summary["bad_rows"] += int((~good).sum())
        # Segundos UTC explícitos: con pandas 3 la resolución de las fechas puede ser s, ms, µs o ns, así que
        # no se puede dividir el entero entre 1e9 a ciegas.
        chunk = chunk[good].assign(t=((ts[good] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64"))
        chunk = chunk.assign(location=chunk.feedid.map(known.location), wtype=chunk.feedid.map(known.weather_type))
        parts.append(chunk[["location", "wtype", "t", "value"]])
    raw = pd.concat(parts, ignore_index=True).sort_values(["location", "wtype", "t"], kind="stable")
    raw["bin_start"] = (raw.t // BIN_S) * BIN_S
    out = None
    for wtype, (col, scale) in NUMERIC.items():
        d = raw[raw.wtype == wtype].copy()
        d["v"] = pd.to_numeric(d.value, errors="coerce") * scale
        summary["bad_rows"] += int(d.v.isna().sum())
        g = d.dropna(subset=["v"]).groupby(["location", "bin_start"]).v
        t = pd.DataFrame({f"{col}_mean": g.mean(), f"{col}_last": g.last(), f"{col}_n": g.size().astype("int16")})
        out = t if out is None else out.join(t, how="outer")
    for wtype, col in TEXT.items():
        d = raw[raw.wtype == wtype]
        t = pd.DataFrame({f"{col}_last": d.groupby(["location", "bin_start"]).value.last()})
        out = out.join(t, how="outer")
    out = out.reset_index().sort_values(["location", "bin_start"]).reset_index(drop=True)
    out["location"] = out.location.astype("category")
    summary["unknown_feeds"] = sorted(summary["unknown_feeds"])
    summary["first_utc"] = int(out.bin_start.min())
    summary["last_utc"] = int(out.bin_start.max())
    return out, summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--zip", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = feeds(a.metadata)
    for entry in iter_entries(a.zip, "household_sensors.zip"):
        if not entry.name.endswith("weatherreading.csv.gz"):
            entry.skip()
            continue
        with entry.open() as raw, gzip.GzipFile(fileobj=raw) as gz:
            import io

            frame, summary = aggregate_weather(io.TextIOWrapper(gz, encoding="utf-8"), table)
        tmp = out_dir / "weather_15min.parquet.tmp"
        frame.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out_dir / "weather_15min.parquet")
        (out_dir / "weather_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary))
        return 0
    print("No se ha encontrado weatherreading.csv.gz", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())