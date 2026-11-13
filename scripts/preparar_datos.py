"""
De los agregados extraídos al material listo para el trabajo de Aprendizaje Automático (sin entrenar nada).

Pasos (cada uno se puede lanzar solo con --pasos):
  master   dataset maestro (ideal/master.py), vivienda a vivienda
  splits   elegibilidad (solo con la COBERTURA de los datos, ningún valor objetivo) y particiones
  calibracion  ventanas de calibración corregidas (splits/ventanas_calibracion.json; particiones.json no se toca)
  tasks    tablas térmica, de electricidad y de gas por vivienda (ideal/datasets.py)
  fisica   error del modelo físico de la app en entrenamiento y validación (la prueba no se abre)

Uso: python -I machine_learning/scripts/preparar_datos.py --metadata RUTA/metadata [--pasos master,splits,tasks,fisica]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal import datasets as ds  # noqa: E402
from ideal.evaluation import ExperimentRecord, metrics_by, save_record  # noqa: E402
from ideal.master import build_master  # noqa: E402
from ideal.splits import calibration_start, calibration_windows, load_manifest, make_splits, manifest, save_manifest, split_of  # noqa: E402

DATA = ROOT / "data"
MASTER = DATA / "master"
TASKS = DATA / "tasks"
SPLITS = ROOT / "splits" / "particiones.json"
WINDOWS = ROOT / "splits" / "ventanas_calibracion.json"
CONFIG = json.loads((ROOT / "config" / "preparacion.json").read_text(encoding="utf-8"))


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def step_master(metadata: Path) -> None:
    s = build_master(metadata, DATA / "interim", MASTER)
    log(f"maestro: {s}")


def eligibility(quality: pd.DataFrame) -> pd.DataFrame:
    """Viviendas con datos suficientes para el problema térmico (solo cantidad de datos, no valores)."""
    e = CONFIG["eligibility"]
    q = quality.copy()
    room = q[(q.box == "room") & (q.stype == "temperature")]
    good_room = room[(room.days >= e["min_room_days"]) & (room.coverage >= e["min_room_coverage"])]
    flow = q[(q.box == "tempprobe") & (q.stype == "central-heating-flow") & (q.days >= e["min_boiler_days"])]
    homes = sorted(set(q.homeid.astype(int)))
    out = pd.DataFrame({"homeid": homes})
    out["good_rooms"] = out.homeid.map(good_room.groupby("homeid").size()).fillna(0).astype(int)
    out["has_boiler_flow"] = out.homeid.isin(flow.homeid.astype(int))
    out["eligible"] = (out.good_rooms > 0) & out.has_boiler_flow
    return out


def step_splits() -> None:
    homes = pd.read_parquet(MASTER / "homes.parquet")
    quality = pd.read_parquet(MASTER / "sensor_quality.parquet")
    el = eligibility(quality)
    assign = make_splits(homes, el.set_index("homeid").eligible, seed=CONFIG["seed"], fractions=tuple(CONFIG["fractions"]), strata=tuple(CONFIG["strata"]))
    room = quality[(quality.box == "room") & (quality.stype == "temperature")]
    first = room.groupby("homeid").first_ts.min()
    cal = calibration_windows(first[first.index.isin(assign.homeid)], CONFIG["calibration_days"])
    criteria = {**CONFIG["eligibility"], "texto": "Vivienda elegible si tiene al menos una estancia con ≥ min_room_days días de temperatura y cobertura ≥ min_room_coverage, y sonda de ida de calefacción con ≥ min_boiler_days días. Solo cantidad de datos: ningún valor objetivo interviene."}
    m = manifest(assign, seed=CONFIG["seed"], fractions=tuple(CONFIG["fractions"]), strata=tuple(CONFIG["strata"]), criteria=criteria, calibration_until=cal, calibration_days=CONFIG["calibration_days"])
    m["not_eligible"] = sorted(int(h) for h in el.loc[~el.eligible, "homeid"])
    save_manifest(m, SPLITS)
    el.to_csv(SPLITS.parent / "elegibilidad.csv", index=False)
    log(f"particiones: {m['counts']}; no elegibles: {len(m['not_eligible'])}")


def step_calibracion() -> dict:
    """Ventanas de calibración v2: inicio con `calibration_start` (solo disponibilidad de datos).

    No modifica `particiones.json` (asignación congelada y su ventana original quedan como registro): escribe
    `splits/ventanas_calibracion.json` con el inicio, el fin y el fin original de cada vivienda.
    """
    m = load_manifest(SPLITS)
    days = CONFIG["calibration_days"]
    out = {}
    for h_str, old_until in m["calibration_until_utc"].items():
        first_ts = old_until - days * 86400
        path = MASTER / "room_climate" / f"home{h_str}.parquet"  # solo la columna de tiempo: ningún valor
        bins = pd.read_parquet(path, columns=["bin_start"]).bin_start.to_numpy() if path.exists() else np.array([], dtype=np.int64)
        start = calibration_start(first_ts, bins)
        out[h_str] = {"inicio_utc": start, "fin_utc": start + days * 86400, "fin_original_utc": old_until}
    changed = sorted(int(h) for h, w in out.items() if w["fin_utc"] != w["fin_original_utc"])
    doc = {"version": 2, "particiones_sha256": m["sha256"], "dias": days,
           "regla": "Inicio = primera lectura de temperatura si sus 24 h siguientes tienen ≥ 48 intervalos con dato; "
                    "si no, primer intervalo que cumpla esa condición. Solo disponibilidad, nunca valores.",
           "viviendas_cambiadas": changed, "ventanas": out}
    WINDOWS.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"ventanas de calibración: {len(out)} viviendas; cambian {len(changed)}: {changed}")
    return doc


def calibration_until() -> dict[str, int]:
    """Fin de la calibración de cada vivienda: ventanas v2 si existen; si no, las originales."""
    if WINDOWS.exists():
        w = json.loads(WINDOWS.read_text(encoding="utf-8"))
        return {h: v["fin_utc"] for h, v in w["ventanas"].items()}
    return load_manifest(SPLITS)["calibration_until_utc"]


def clean_room_temp(clim: pd.DataFrame, lo: float, hi: float) -> tuple[pd.DataFrame, int, int]:
    """Rango físico de la temperatura interior por intervalo de 15 min (nada se recorta ni se imputa).

    - Último valor fuera de [lo, hi] → último valor y media sin dato (la fila no tendrá T(k)).
    - La media solo es válida si TODAS las lecturas del intervalo lo son: si el mínimo < lo o el máximo > hi,
      la media incluye lecturas imposibles y queda sin dato aunque el último valor sea válido.
    Devuelve (tabla corregida, intervalos con último valor fuera, intervalos con solo la media contaminada).
    """
    clim = clim.copy()
    bad = ~clim.temp_last.between(lo, hi)
    bad_mean = (clim.temp_min < lo) | (clim.temp_max > hi)
    clim.loc[bad, ["temp_last", "temp_mean"]] = np.nan
    clim.loc[bad_mean, "temp_mean"] = np.nan
    return clim, int(bad.sum()), int((bad_mean & ~bad).sum())


def _read(family: str, homeid: int) -> pd.DataFrame:
    p = MASTER / family / f"home{homeid}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def heating_threshold(umbral: str | None) -> dict[int, float] | None:
    """Umbral de calefacción por vivienda para el análisis de sensibilidad (None = el de la configuración).

    - Un número («30»): el mismo umbral en todas las viviendas.
    - «valle»: el valle del histograma de la ida de CADA vivienda (results/umbral/valle_por_vivienda.csv,
      calculado solo con viviendas de entrenamiento y validación y solo con la ida, que es una entrada, nunca
      con la temperatura objetivo). Si la vivienda no es bimodal, 40 °C.
    """
    if umbral is None:
        return None
    if umbral == "valle":
        v = pd.read_csv(ROOT / "results" / "umbral" / "valle_por_vivienda.csv")
        return {int(r.homeid): (float(r.valle_c) if r.bimodal else 40.0) for r in v.itertuples()}
    return defaultdict(lambda: float(umbral))


def step_tasks(umbral: str | None = None) -> dict:
    """Tablas por vivienda. Con `umbral` (sensibilidad) solo se generan las tablas TÉRMICAS de entrenamiento y
    validación, en data/tasks_umbral_{umbral}/ (la prueba no se procesa y el dataset principal no se toca)."""
    global TASKS
    alt = heating_threshold(umbral)
    if alt is not None:
        TASKS = DATA / f"tasks_umbral_{umbral}"
    m = load_manifest(SPLITS)
    cal_until = calibration_until()
    homes = pd.read_parquet(MASTER / "homes.parquet").set_index("homeid")
    rooms = pd.read_parquet(MASTER / "rooms.parquet")
    weather = pd.read_parquet(MASTER / "weather.parquet")
    hw = pd.read_parquet(MASTER / "home_weather.parquet").set_index("homeid")
    vr = CONFIG["valid_ranges"]
    rule = ds.HeatingRule(flow_on_c=CONFIG["heating"]["flow_on_c"])
    counts = {"thermal": 0, "electricity": 0, "gas": 0, "room_temp_out_of_range": 0, "room_temp_mean_contaminated": 0}
    for split, ids in m["homes"].items():
        if alt is not None and split == "test":
            continue
        for h in ids:
            if alt is not None:
                rule = ds.HeatingRule(flow_on_c=alt.get(h, 40.0))
            home = homes.loc[h]
            t_ext = ds.weather_series(weather, hw.loc[h, "location"], hw.loc[h, "own_station_from_utc"])
            t_ext = t_ext.where(t_ext.between(*vr["outdoor_temp_c"]))
            clim = _read("room_climate", h)
            boiler = _read("boiler", h)
            heat = rule.fraction(boiler.set_index("bin_start").ch_flow_mean) if "ch_flow_mean" in boiler else pd.Series(dtype=float)
            if not clim.empty:
                clim, n_bad, n_mean = clean_room_temp(clim, *vr["room_temp_c"])
                counts["room_temp_out_of_range"] += n_bad
                counts["room_temp_mean_contaminated"] += n_mean
                info = pd.Series({"homeid": h, "build_era": home.build_era})
                th = ds.thermal_rows(info, rooms[rooms.homeid == h], clim, heat, t_ext, calibration_until_utc=cal_until[str(h)], ref_every=CONFIG["ref_every_bins"])
                if not th.empty:
                    ds.write_partition(th, TASKS / "thermal", h)
                    counts["thermal"] += len(th)
            if alt is not None:
                continue  # sensibilidad: solo la tabla térmica
            elec = _read("electricity", h)
            if not elec.empty:
                e = elec.set_index("bin_start")
                er = ds.energy_rows(h, e.mains_wh, e.mains_covered_s, t_ext, heat, prefix="elec")
                if not er.empty:
                    ds.write_partition(er, TASKS / "electricity", h)
                    counts["electricity"] += len(er)
            gas = _read("gas", h)
            if not gas.empty and not clim.empty:
                # Sin lectura de gas puede ser consumo 0 o un corte: es 0 solo si ese intervalo llegaron
                # lecturas de las estancias (el sistema funcionaba). Aproxima la regla de propagación de IDEAL.
                alive = pd.Index(clim.bin_start.unique()).sort_values()
                g = gas.set_index("bin_start").gas_wh.reindex(alive).fillna(0.0)
                gr = ds.energy_rows(h, g, None, t_ext, heat, prefix="gas")
                if not gr.empty:
                    ds.write_partition(gr, TASKS / "gas", h)
                    counts["gas"] += len(gr)
    (TASKS / "tables.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    log(f"tablas: {counts}")
    return counts


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "desconocido"


def step_fisica() -> pd.DataFrame:
    """Error de persistencia y de la física (previa y calibrada) en entrenamiento y validación."""
    m = load_manifest(SPLITS)
    split = split_of(m)
    parts = []
    for f in sorted((TASKS / "thermal").glob("home*.parquet")):
        h = int(f.stem[4:])
        if split.get(h) == "test":
            continue  # la prueba no se abre
        d = pd.read_parquet(f, columns=["homeid", "roomid", "horizon_steps", "target_temp", "persistence", "phys_prior", "phys_cal", "in_calibration_window", "ctrl_heat_mean"])
        d = d[~d.in_calibration_window]  # fuera de la ventana de calibración de cada vivienda
        d["split"] = split[h]
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    t["heating"] = np.select([t.ctrl_heat_mean.isna(), t.ctrl_heat_mean > 0], ["desconocida", "con calefacción"], "sin calefacción")
    res = metrics_by(t, "target_temp", ["persistence", "phys_prior", "phys_cal"], by=["split", "horizon_steps"])
    by_heat = metrics_by(t, "target_temp", ["persistence", "phys_prior", "phys_cal"], by=["split", "horizon_steps", "heating"])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "fisica_errores.csv", index=False)
    by_heat.to_csv(out / "fisica_errores_por_calefaccion.csv", index=False)
    # Los registros solo admiten validación (o prueba con permiso); las cifras de entrenamiento quedan en el CSV.
    for sp in ("validation",):
        rec = ExperimentRecord(
            experiment_id=f"fisica_referencias_termico_{sp}",
            question="¿Cuánto se equivoca el modelo físico de la app al predecir la temperatura de cada estancia?",
            hypothesis="Línea base previa al aprendizaje automático (no se contrasta ninguna hipótesis de ML).",
            dataset=f"tasks/thermal; particiones {m['sha256'][:12]}",
            split=sp,
            predictors=["persistence", "phys_prior", "phys_cal"],
            parameters={k: CONFIG[k] for k in ("heating", "calibration_days", "valid_ranges", "ref_every_bins")},
            git_commit=_git_commit(),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            metrics=res[res.split == sp].to_dict(orient="records"),
            notes="Escenario de control conocido: la física usa la calefacción y la temperatura exterior medidas en el horizonte.",
        )
        save_record(rec, out / "registros")
    log(f"física: {len(t)} filas evaluadas")
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", default=None)
    p.add_argument("--pasos", default="master,splits,tasks,fisica")
    p.add_argument("--umbral", default=None, help="sensibilidad del umbral de calefacción: número (°C) o «valle»")
    a = p.parse_args(argv)
    for paso in a.pasos.split(","):
        log(f"paso {paso}")
        {"master": lambda: step_master(Path(a.metadata)), "splits": step_splits, "calibracion": step_calibracion, "tasks": lambda: step_tasks(a.umbral), "fisica": step_fisica}[paso]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())