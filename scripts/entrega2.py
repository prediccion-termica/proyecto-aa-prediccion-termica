"""
Entrega 2: inventario, decisiones de limpieza con recuentos, dataset térmico reorganizado y primeros
experimentos (referencias, corrección de sesgo, ridge y un MLP pequeño), vivienda a vivienda.

Requisitos previos: extracción (`ideal/extract.py`) y `scripts/preparar_datos.py` (maestro, particiones y
tablas). Nada de lo que hace este script abre las viviendas de PRUEBA: solo se leen sus metadatos de
cobertura (cuántos datos hay), nunca sus valores.

Pasos (--pasos, en este orden por defecto):
  inventario   results/entrega2/inventario.csv          qué hay en cada capa de datos
  limpieza     results/entrega2/limpieza_recuentos.json  recuentos de cada decisión (antes y después)
  dataset      data/processed/termico_v1/                tabla reorganizada en 10 grupos + esquema + manifiesto
  experimentos results/entrega2/resultados.csv          métricas en validación (A y B), mismas filas

Uso: python -I machine_learning/scripts/entrega2.py [--pasos ...] [--mlp-filas 200000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal import physics  # noqa: E402
from ideal.splits import load_manifest, split_of  # noqa: E402

DATA = ROOT / "data"
MASTER, TASKS, INTERIM = DATA / "master", DATA / "tasks", DATA / "interim"
PROC = DATA / "processed" / "termico_v1"
OUT = ROOT / "results" / "entrega2"
SPLITS = ROOT / "splits" / "particiones.json"
CONFIG = json.loads((ROOT / "config" / "preparacion.json").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
HORIZONS = (1, 2, 4)
A_FRACTION = 0.8  # partición A: primer 80 % del tiempo de cada vivienda de entrenamiento para ajustar

# --------------------------------------------------------------------------------------------------
# Esquema del dataset reorganizado: (nombre nuevo, grupo, columna original o fórmula, unidad, descripción)
# Convenio: <grupo>_<magnitud>[_<ventana>][_<unidad>]. Los grupos van en este orden en el archivo.
# --------------------------------------------------------------------------------------------------
GROUPS = ["id", "t", "y", "tin", "hum", "ext", "heat", "ctrl", "base", "meta"]
SCHEMA = [
    ("id_home", "id", "homeid", "", "int32", "Vivienda (IDEAL homeid)"),
    ("id_room", "id", "roomid", "", "int32", "Estancia (IDEAL roomid)"),
    ("id_ref_utc", "id", "ref_utc", "s", "int64", "Instante de referencia: final del intervalo k, s UTC"),
    ("id_horizon_steps", "id", "horizon_steps", "pasos de 15 min", "int8", "Horizonte h (1, 2 o 4)"),
    ("t_hour_local", "t", "hour_local", "h", "float64", "Hora local (Europe/London) del instante de referencia"),
    ("t_hour_sin", "t", "sin(2π·hour_local/24)", "", "float64", "Codificación cíclica de la hora"),
    ("t_hour_cos", "t", "cos(2π·hour_local/24)", "", "float64", "Codificación cíclica de la hora"),
    ("t_dow", "t", "dow", "0=lunes", "int32", "Día de la semana local"),
    ("t_month", "t", "month", "1-12", "int32", "Mes local"),
    ("t_month_sin", "t", "sin(2π·(month−1)/12)", "", "float64", "Codificación cíclica del mes"),
    ("t_month_cos", "t", "cos(2π·(month−1)/12)", "", "float64", "Codificación cíclica del mes"),
    ("y_temp_c", "y", "target_temp", "°C", "float64", "OBJETIVO: temperatura (último valor) del intervalo k+h"),
    ("tin_t0_c", "tin", "temp_t0", "°C", "float64", "Temperatura interior, último valor del intervalo k"),
    ("tin_mean_t0_c", "tin", "temp_mean_t0", "°C", "float64", "Temperatura interior, media del intervalo k"),
    ("tin_lag1_c", "tin", "temp_lag1", "°C", "float64", "Temperatura interior en k−1"),
    ("tin_lag2_c", "tin", "temp_lag2", "°C", "float64", "Temperatura interior en k−2"),
    ("tin_lag4_c", "tin", "temp_lag4", "°C", "float64", "Temperatura interior en k−4"),
    ("tin_rate_15m_k", "tin", "temp_t0 − temp_lag1", "K/15 min", "float64", "Variación en el último intervalo"),
    ("tin_rate_1h_k", "tin", "temp_t0 − temp_lag4", "K/h", "float64", "Variación en la última hora"),
    ("hum_t0_pct", "hum", "hum_t0", "% HR", "float64", "Humedad relativa, último valor del intervalo k"),
    ("ext_t0_c", "ext", "text_t0", "°C", "float64", "Temperatura exterior (estación de la zona) en k"),
    ("ext_lag4_c", "ext", "text_lag4", "°C", "float64", "Temperatura exterior en k−4"),
    ("ext_gap_t0_k", "ext", "temp_t0 − text_t0", "K", "float64", "Salto interior−exterior (motor de las pérdidas)"),
    ("heat_t0", "heat", "heat_t0", "0/1", "float64", "Calefacción en k (ida ≥ umbral); 0 si la estancia no tiene radiador; NaN si se desconoce"),
    ("heat_last_1h", "heat", "heat_last_1h", "fracción", "float64", "Fracción de intervalos con calefacción en la última hora"),
    ("heat_last_6h", "heat", "heat_last_6h", "fracción", "float64", "Fracción de intervalos con calefacción en las últimas 6 h"),
    ("ctrl_ext_mean_c", "ctrl", "ctrl_text_mean", "°C", "float64", "FUTURO (escenario P): exterior medio en k+1..k+h"),
    ("ctrl_heat_mean", "ctrl", "ctrl_heat_mean", "fracción", "float64", "FUTURO (escenario P): calefacción media en k+1..k+h"),
    ("base_persist_c", "base", "persistence", "°C", "float64", "Referencia: persistencia T(k+h)=T(k)"),
    ("base_phys_prior_c", "base", "phys_prior", "°C", "float64", "Física con parámetros previos (P: usa ctrl_*)"),
    ("base_phys_cal_c", "base", "phys_cal", "°C", "float64", "Física con τ calibrada (P: usa ctrl_*)"),
    ("base_physF_cal_c", "base", "physics.predict(T0, T_ext(k), calefacción(k) mantenidas, τ cal.)", "°C", "float64", "Física calibrada en escenario F: exterior y calefacción congelados en k"),
    ("meta_build_era", "meta", "homes.build_era", "", "string", "Época de construcción (declarada)"),
    ("meta_hometype", "meta", "homes.hometype", "", "string", "Piso o casa"),
    ("meta_room_type", "meta", "rooms.room_type", "", "string", "Tipo de estancia"),
    ("meta_floor_area_m2", "meta", "rooms.floor_area_m2", "m²", "float64", "Superficie de la estancia"),
    ("meta_has_radiators", "meta", "rooms.has_radiators", "", "bool", "La estancia tiene radiador"),
    ("meta_tau_cal_h", "meta", "tau_cal_h", "h", "float64", "τ calibrada en los primeros 14 días (NaN si no hubo tramos)"),
    ("meta_n_cooldowns", "meta", "n_cooldowns", "", "int16", "Tramos de enfriamiento usados para τ"),
    ("meta_in_calibration_window", "meta", "in_calibration_window", "", "bool", "Fila dentro de la ventana de calibración (no se evalúa)"),
]
NEW = [s[0] for s in SCHEMA]

# Conjuntos de entradas (sin identificadores, objetivo ni referencias salvo las declaradas).
TIN = ["tin_t0_c", "tin_mean_t0_c", "tin_lag1_c", "tin_lag2_c", "tin_lag4_c", "tin_rate_15m_k", "tin_rate_1h_k"]
TIME = ["t_hour_sin", "t_hour_cos", "t_month_sin", "t_month_cos"]
EXT = ["ext_t0_c", "ext_lag4_c", "ext_gap_t0_k"]
HEAT = ["heat_t0", "heat_last_1h", "heat_last_6h"]
FEATURES = {
    # P: planificación. El corrector aprende el residuo de la física calibrada y puede ver el plan.
    "P_completo": TIN + ["hum_t0_pct"] + EXT + HEAT + TIME + ["ctrl_ext_mean_c", "ctrl_heat_mean", "base_phys_cal_c"],
    # F: previsión sin futuro. Se aprende el cambio respecto a la persistencia.
    "F_completo": TIN + ["hum_t0_pct"] + EXT + HEAT + TIME + ["base_physF_cal_c"],
    # Común con Madrid (lo que los dos datasets miden): interior, humedad, exterior y hora. Sin calefacción.
    "F_comun_espana": TIN + ["hum_t0_pct"] + EXT + TIME,
}
SCENARIO_ROWS = {  # columnas que deben ser finitas para que la fila entre en la comparación del escenario
    "P": ["y_temp_c", "base_persist_c", "base_phys_prior_c", "base_phys_cal_c", *FEATURES["P_completo"]],
    "F": ["y_temp_c", "base_persist_c", "base_physF_cal_c", *FEATURES["F_completo"]],
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_stats(path: Path, pattern="*.parquet") -> tuple[int, int]:
    files = list(path.rglob(pattern)) if path.exists() else []
    return len(files), sum(f.stat().st_size for f in files)


# ==================================================================================================
# 1. Inventario
# ==================================================================================================
def step_inventario(metadata: Path | None, zip_path: Path | None) -> None:
    rows = []
    if zip_path and zip_path.exists():
        st = zip_path.stat()
        rows.append(dict(capa="0_original", elemento=zip_path.name, archivos=1, viviendas=255, filas=None,
                         bytes=st.st_size, desde=None, hasta=None, nota=f"ZIP original, solo lectura; mtime {int(st.st_mtime)}"))
    if metadata and metadata.exists():
        for f in sorted(metadata.glob("*.csv")):
            n = sum(1 for _ in open(f, encoding="utf-8", errors="replace")) - 1
            rows.append(dict(capa="0_original", elemento=f"metadata/{f.name}", archivos=1, viviendas=None, filas=n,
                             bytes=f.stat().st_size, desde=None, hasta=None, nota="metadatos (CSV) del ZIP"))
    log_ = pd.read_parquet(MASTER / "extraction_log.parquet")
    for (ps, kind), g in log_.groupby(["pass", "kind"]):
        ok = g[g.status == "ok"]
        nfiles, nbytes = _dir_stats(INTERIM / ps / kind)
        rows.append(dict(capa="1_interim", elemento=f"{ps}/{kind}", archivos=nfiles, viviendas=ok.homeid.nunique(),
                         filas=int(ok.rows_out.sum()), bytes=nbytes,
                         desde=pd.to_datetime(ok.first_ts.min(), unit="s").date(), hasta=pd.to_datetime(ok.last_ts.max(), unit="s").date(),
                         nota=f"entradas ok {len(ok)}, con error {int((g.status != 'ok').sum())}; lecturas originales {int(ok.rows_read.sum())}"))
    tables = json.loads((MASTER / "tables.json").read_text(encoding="utf-8"))
    for name, n in tables.items():
        p = MASTER / name
        nfiles, nbytes = _dir_stats(p) if p.is_dir() else (1, (MASTER / f"{name}.parquet").stat().st_size)
        homes = len(list(p.glob("home*.parquet"))) if p.is_dir() else None
        rows.append(dict(capa="2_maestro", elemento=name, archivos=nfiles, viviendas=homes, filas=n, bytes=nbytes,
                         desde=None, hasta=None, nota="data/master"))
    for name, n in json.loads((TASKS / "tables.json").read_text(encoding="utf-8")).items():
        p = TASKS / name
        if p.is_dir():
            nfiles, nbytes = _dir_stats(p)
            rows.append(dict(capa="3_tareas", elemento=name, archivos=nfiles, viviendas=nfiles, filas=n, bytes=nbytes,
                             desde=None, hasta=None, nota="data/tasks (filas = estancia × instante × horizonte)"))
    if (PROC / "manifest.json").exists():
        m = json.loads((PROC / "manifest.json").read_text(encoding="utf-8"))
        nfiles, nbytes = _dir_stats(PROC)
        rows.append(dict(capa="4_procesado", elemento="termico_v1", archivos=nfiles, viviendas=len(m["files"]),
                         filas=m["rows"], bytes=nbytes, desde=None, hasta=None, nota="data/processed/termico_v1"))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "inventario.csv", index=False)
    log(f"inventario: {len(rows)} filas")


# ==================================================================================================
# 2. Recuentos de limpieza (cada decisión: antes y después)
# ==================================================================================================
def _runs(mask: np.ndarray) -> np.ndarray:
    """Longitudes de las rachas de True."""
    if not mask.any():
        return np.array([], dtype=int)
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def step_limpieza() -> None:
    m = load_manifest(SPLITS)
    split = split_of(m)
    log_ = pd.read_parquet(MASTER / "extraction_log.parquet")
    ok = log_[log_.status == "ok"]
    disc = pd.DataFrame([json.loads(x) for x in ok.discarded]).fillna(0).sum().astype(int).to_dict()
    res: dict = {"lectura": {"entradas_ok": int(len(ok)), "entradas_error": int((log_.status != "ok").sum()),
                             "lecturas_originales": int(ok.rows_read.sum()), "lecturas_conservadas": int(ok.rows_kept.sum()),
                             "descartadas": disc, "anomalias_registradas": int(ok.anomalies.sum()),
                             "intervalos_15min": int(ok.rows_out.sum())}}
    by_kind = ok.groupby("kind")[["rows_read", "rows_kept", "rows_out"]].sum().astype(int)
    res["lectura_por_tipo"] = by_kind.to_dict(orient="index")
    # Meteorología fuera de rango
    w = pd.read_parquet(MASTER / "weather.parquet")
    lo, hi = CONFIG["valid_ranges"]["outdoor_temp_c"]
    wt = w.temperature_c_last
    res["exterior"] = {"intervalos": int(len(w)), "con_valor": int(wt.notna().sum()),
                       "fuera_de_rango": int((wt.notna() & ~wt.between(lo, hi)).sum()), "rango": [lo, hi],
                       "por_zona": w.groupby("location", observed=True).temperature_c_last.count().astype(int).to_dict()}
    # Clima interior: rango, extremos reales, picos y valores atascados (todas las viviendas para RECUENTOS de
    # calidad del sensor; los valores no se usan para decidir nada del modelo)
    lo, hi = CONFIG["valid_ranges"]["room_temp_c"]
    acc = dict(intervalos=0, fuera_de_rango=0, bajo_0=0, sobre_40=0, extremo_real_lt10=0, extremo_real_gt30=0,
               pico_gt3K_15min=0, atascado_ge24h_intervalos=0, atascado_rachas=0, hum_con_valor=0,
               hum_fuera_0_100=0, huecos=0, huecos_ge_1h=0, huecos_ge_1d=0, intervalos_esperados=0)
    gap_hist = np.zeros(6, dtype=np.int64)  # 1, 2-3, 4-11, 12-95, 96-671, ≥672 intervalos ausentes
    edges = [1, 2, 4, 12, 96, 672, 10**9]
    for f in sorted((MASTER / "room_climate").glob("home*.parquet")):
        c = pd.read_parquet(f, columns=["roomid", "bin_start", "temp_last", "hum_last"])
        for _, g in c.groupby("roomid"):
            t = g.sort_values("bin_start")
            k = (t.bin_start.to_numpy() // 900).astype(np.int64)
            v = t.temp_last.to_numpy(float)
            acc["intervalos"] += len(v)
            acc["intervalos_esperados"] += int(k[-1] - k[0] + 1)
            bad = (v < lo) | (v > hi)
            acc["fuera_de_rango"] += int(bad.sum()); acc["bajo_0"] += int((v < lo).sum()); acc["sobre_40"] += int((v > hi).sum())
            good = ~bad
            acc["extremo_real_lt10"] += int((good & (v < 10)).sum()); acc["extremo_real_gt30"] += int((good & (v > 30)).sum())
            dk = np.diff(k)
            dv = np.abs(np.diff(v))
            acc["pico_gt3K_15min"] += int(((dk == 1) & (dv > 3) & good[1:] & good[:-1]).sum())
            same = (dk == 1) & (dv == 0)
            r = _runs(same) + 1
            stuck = r[r >= 96]
            acc["atascado_rachas"] += int(len(stuck)); acc["atascado_ge24h_intervalos"] += int(stuck.sum())
            gaps = dk[dk > 1] - 1
            acc["huecos"] += int(len(gaps)); acc["huecos_ge_1h"] += int((gaps >= 4).sum()); acc["huecos_ge_1d"] += int((gaps >= 96).sum())
            gap_hist += np.histogram(gaps, bins=edges)[0]
            hv = t.hum_last.to_numpy(float) if "hum_last" in t else np.array([])
            acc["hum_con_valor"] += int(np.isfinite(hv).sum()); acc["hum_fuera_0_100"] += int(((hv < 0) | (hv > 100)).sum())
    acc["huecos_por_longitud"] = dict(zip(["1", "2-3", "4-11", "12-95", "96-671", ">=672"], gap_hist.tolist()))
    res["interior"] = acc
    # Electricidad: intervalos con cobertura < 90 % (se tratan como sin dato)
    e_tot = e_low = 0
    for f in sorted((MASTER / "electricity").glob("home*.parquet")):
        e = pd.read_parquet(f, columns=["mains_covered_s"])
        e_tot += len(e); e_low += int((e.mains_covered_s < 0.9 * 900).sum())
    res["electricidad"] = {"intervalos": e_tot, "cobertura_lt_90pct": e_low}
    # Gas: intervalos vivos sin pulsos (cero explícito) frente a intervalos sin sistema (sin dato)
    g_tot = g_zero = 0
    for f in sorted((TASKS / "gas").glob("home*.parquet")) if (TASKS / "gas").exists() else []:
        gg = pd.read_parquet(f, columns=["gas_t0_wh"])
        g_tot += len(gg); g_zero += int((gg.gas_t0_wh == 0).sum())
    res["gas_tarea"] = {"filas": g_tot, "consumo_cero": g_zero}
    # Calefacción y tabla térmica (por partición; la prueba solo se CUENTA, no se mira su valor)
    th = {}
    for f in sorted((TASKS / "thermal").glob("home*.parquet")):
        h = int(f.stem[4:])
        cols = ["horizon_steps", "in_calibration_window", "heat_t0", "hum_t0", "text_t0", "phys_prior", "phys_cal", "ctrl_heat_mean"]
        d = pd.read_parquet(f, columns=cols)
        s = th.setdefault(split.get(h, "?"), dict(viviendas=0, filas=0, en_calibracion=0, heat_desconocida=0, hum_nan=0,
                                                   text_nan=0, phys_prior_nan=0, phys_cal_nan=0, ctrl_heat_nan=0))
        s["viviendas"] += 1; s["filas"] += len(d); s["en_calibracion"] += int(d.in_calibration_window.sum())
        s["heat_desconocida"] += int(d.heat_t0.isna().sum()); s["hum_nan"] += int(d.hum_t0.isna().sum())
        s["text_nan"] += int(d.text_t0.isna().sum()); s["phys_prior_nan"] += int(d.phys_prior.isna().sum())
        s["phys_cal_nan"] += int(d.phys_cal.isna().sum()); s["ctrl_heat_nan"] += int(d.ctrl_heat_mean.isna().sum())
    res["termica_por_particion"] = th
    res["tablas_tareas"] = json.loads((TASKS / "tables.json").read_text(encoding="utf-8"))
    el = pd.read_csv(SPLITS.parent / "elegibilidad.csv")
    res["elegibilidad"] = {"viviendas": int(len(el)), "elegibles": int(el.eligible.sum()),
                           "sin_estancia_valida": int((el.good_rooms == 0).sum()),
                           "sin_sonda_ida": int((~el.has_boiler_flow).sum()), "particiones": m["counts"]}
    # Cambio de hora: días locales de 23 y 25 h dentro del periodo de datos
    q = pd.read_parquet(MASTER / "sensor_quality.parquet")
    t0, t1 = pd.to_datetime(q.first_ts.min(), unit="s", utc=True), pd.to_datetime(q.last_ts.max(), unit="s", utc=True)
    # Medianoches locales consecutivas: su separación real (en UTC) es de 23, 24 o 25 h.
    days = pd.date_range(str(t0.tz_convert("Europe/London").date()), str(t1.tz_convert("Europe/London").date()), freq="D").tz_localize("Europe/London")
    lens = np.asarray((days[1:] - days[:-1]) / pd.Timedelta(hours=1))
    res["cambio_hora"] = {"desde": str(t0), "hasta": str(t1), "dias_locales": int(len(days) - 1),
                          "dias_23h": [str(d.date()) for d, l in zip(days[:-1], lens) if l == 23],
                          "dias_25h": [str(d.date()) for d, l in zip(days[:-1], lens) if l == 25],
                          "tratamiento": "Intervalos en UTC (k·900 s): sin huecos ni solapes en el cambio de hora. Solo t_hour_local, t_dow y t_month usan la hora local."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "limpieza_recuentos.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    log("limpieza: recuentos escritos")


# ==================================================================================================
# 3. Dataset reorganizado
# ==================================================================================================
def reorganize(d: pd.DataFrame, home: pd.Series, rooms: pd.DataFrame) -> pd.DataFrame:
    """Tabla térmica de una vivienda → esquema `SCHEMA` (renombrado, variables derivadas y física F)."""
    r = rooms.set_index("roomid")
    o = pd.DataFrame(index=d.index)
    o["id_home"] = d.homeid.astype("int32"); o["id_room"] = d.roomid.astype("int32")
    o["id_ref_utc"] = d.ref_utc.astype("int64"); o["id_horizon_steps"] = d.horizon_steps.astype("int8")
    hr = d.hour_local.astype(float)
    o["t_hour_local"] = hr
    o["t_hour_sin"], o["t_hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    o["t_dow"] = d.dow.astype("int32"); o["t_month"] = d.month.astype("int32")
    mo = d.month.astype(float) - 1
    o["t_month_sin"], o["t_month_cos"] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
    o["y_temp_c"] = d.target_temp
    o["tin_t0_c"], o["tin_mean_t0_c"] = d.temp_t0, d.temp_mean_t0
    o["tin_lag1_c"], o["tin_lag2_c"], o["tin_lag4_c"] = d.temp_lag1, d.temp_lag2, d.temp_lag4
    o["tin_rate_15m_k"], o["tin_rate_1h_k"] = d.temp_t0 - d.temp_lag1, d.temp_t0 - d.temp_lag4
    o["hum_t0_pct"] = d.hum_t0.where(d.hum_t0.between(0, 100))  # HR imposible → sin dato (se cuenta en limpieza)
    o["ext_t0_c"], o["ext_lag4_c"], o["ext_gap_t0_k"] = d.text_t0, d.text_lag4, d.temp_t0 - d.text_t0
    o["heat_t0"], o["heat_last_1h"], o["heat_last_6h"] = d.heat_t0, d.heat_last_1h, d.heat_last_6h
    o["ctrl_ext_mean_c"], o["ctrl_heat_mean"] = d.ctrl_text_mean, d.ctrl_heat_mean
    o["base_persist_c"], o["base_phys_prior_c"], o["base_phys_cal_c"] = d.persistence, d.phys_prior, d.phys_cal
    # Física en escenario F: exterior y calefacción del instante k mantenidos durante el horizonte.
    physf = np.full(len(d), np.nan)
    for (roomid, hz), idx in d.groupby(["roomid", "horizon_steps"]).groups.items():
        if roomid not in r.index:
            continue
        room = r.loc[roomid]
        prior = physics.priors(room.floor_area_m2, room.height_m, home.build_era, bool(room.has_radiators))
        tau = d.loc[idx, "tau_cal_h"].iloc[0]
        if prior is None or not np.isfinite(tau):
            continue
        p = physics.calibrated(prior, float(tau))
        sub = d.loc[idx]
        text = np.repeat(sub.text_t0.to_numpy(float)[:, None], hz, axis=1)
        heat = np.repeat(sub.heat_t0.to_numpy(float)[:, None], hz, axis=1)
        pred = physics.predict(sub.temp_t0.to_numpy(float), text, np.nan_to_num(heat, nan=0.0), p)
        pred[~(np.isfinite(text[:, 0]) & np.isfinite(heat[:, 0]))] = np.nan  # no se supone «apagada» si falta
        physf[d.index.get_indexer(idx)] = pred
    o["base_physF_cal_c"] = physf
    o["meta_build_era"] = str(home.build_era) if pd.notna(home.build_era) else None
    o["meta_hometype"] = str(home.hometype)
    o["meta_room_type"] = d.roomid.map(r.room_type).astype("string")
    o["meta_floor_area_m2"] = d.roomid.map(r.floor_area_m2).astype(float)
    o["meta_has_radiators"] = d.roomid.map(r.has_radiators).astype(bool)
    o["meta_tau_cal_h"] = d.tau_cal_h
    o["meta_n_cooldowns"] = d.n_cooldowns.astype("int16")
    o["meta_in_calibration_window"] = d.in_calibration_window.astype(bool)
    o = o[NEW]
    for name, _, _, _, dtype, _ in SCHEMA:
        if dtype == "string":
            o[name] = o[name].astype("string")
    return o


def check_schema(df: pd.DataFrame) -> list[str]:
    """Pruebas de integridad de una partición del dataset reorganizado. Devuelve la lista de fallos."""
    errs = []
    if list(df.columns) != NEW:
        errs.append("columnas o su orden no coinciden con el esquema")
    if df.duplicated(["id_room", "id_ref_utc", "id_horizon_steps"]).any():
        errs.append("claves duplicadas (estancia, instante, horizonte)")
    if not df.id_horizon_steps.isin(HORIZONS).all():
        errs.append("horizonte fuera de {1,2,4}")
    if (df.id_ref_utc % 900 != 0).any():
        errs.append("instante de referencia fuera de la rejilla de 15 min")
    lo, hi = CONFIG["valid_ranges"]["room_temp_c"]
    for c in ("y_temp_c", "tin_t0_c"):
        v = df[c].dropna()
        if not v.between(lo, hi).all():
            errs.append(f"{c} fuera de [{lo}, {hi}]")
    if not df.hum_t0_pct.dropna().between(0, 100).all():
        errs.append("hum_t0_pct fuera de [0, 100]")
    if df.y_temp_c.isna().any():
        errs.append("objetivo con NaN")
    for c in ("heat_t0", "heat_last_1h", "heat_last_6h", "ctrl_heat_mean"):
        v = df[c].dropna()
        if not v.between(0, 1).all():
            errs.append(f"{c} fuera de [0, 1]")
    if not np.allclose(df.base_persist_c, df.tin_t0_c, equal_nan=True):
        errs.append("persistencia distinta de tin_t0_c")
    gap = df.ext_gap_t0_k - (df.tin_t0_c - df.ext_t0_c)
    if (gap.abs() > 1e-9).any():
        errs.append("ext_gap_t0_k incoherente")
    cal = df.meta_in_calibration_window
    if cal.any() and (~cal).any() and df.id_ref_utc[cal].max() >= df.id_ref_utc[~cal].min():
        errs.append("ventana de calibración incoherente (no es un prefijo temporal)")
    return errs


def step_dataset() -> None:
    m = load_manifest(SPLITS)
    split = split_of(m)
    homes = pd.read_parquet(MASTER / "homes.parquet").set_index("homeid")
    rooms = pd.read_parquet(MASTER / "rooms.parquet")
    PROC.mkdir(parents=True, exist_ok=True)
    files, total, before, failures = {}, 0, 0, {}
    for f in sorted((TASKS / "thermal").glob("home*.parquet")):
        h = int(f.stem[4:])
        d = pd.read_parquet(f)
        before += len(d)
        o = reorganize(d, homes.loc[h], rooms[rooms.homeid == h])
        errs = check_schema(o)
        if errs:
            failures[h] = errs
        tmp = PROC / f"home{h}.parquet.tmp"
        o.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(PROC / f"home{h}.parquet")
        files[f"home{h}.parquet"] = {"split": split.get(h, "?"), "rows": len(o), "sha256": _sha_file(PROC / f"home{h}.parquet")}
        total += len(o)
    schema = [dict(zip(["nombre", "grupo", "origen", "unidad", "tipo", "descripcion"], s)) for s in SCHEMA]
    (PROC / "schema.json").write_text(json.dumps({"version": 1, "grupos": GROUPS, "columnas": schema}, indent=2, ensure_ascii=False), encoding="utf-8")
    man = {"version": 1, "creado_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "particiones_sha256": m["sha256"],
           "rows": total, "rows_origen": before, "files": files, "fallos_integridad": failures}
    (PROC / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"dataset: {len(files)} viviendas, {total} filas, fallos de integridad: {len(failures)}")


# ==================================================================================================
# 4. Experimentos (validación; la prueba no se abre)
# ==================================================================================================
def _home_files(which: str) -> list[tuple[int, Path]]:
    m = load_manifest(SPLITS)
    return [(h, PROC / f"home{h}.parquet") for h in m["homes"][which] if (PROC / f"home{h}.parquet").exists()]


def _cutoffs(train_files) -> dict[int, int]:
    """Partición A: instante que deja el primer 80 % (en tiempo) de cada vivienda de entrenamiento para ajustar."""
    out = {}
    for h, f in train_files:
        t = pd.read_parquet(f, columns=["id_ref_utc", "meta_in_calibration_window"])
        t = t[~t.meta_in_calibration_window].id_ref_utc
        if len(t):
            out[h] = int(t.min() + A_FRACTION * (t.max() - t.min()))
    return out


def fit_mask(ref_utc: np.ndarray, hz: int, cutoff: int) -> np.ndarray:
    """Filas de AJUSTE antes del corte temporal. Hay que exigirlo al OBJETIVO, no solo a la entrada.

    El objetivo de una fila con referencia t está en t + h·900 s. Con la regla antigua (t ≤ corte), en h = 4
    las filas de la última hora tenían su objetivo dentro del periodo de evaluación A (fuga de hasta 1 h).
    Ahora se exige t + h·900 ≤ corte: ninguna etiqueta de ajuste pertenece al periodo reservado (t > corte).
    """
    return np.asarray(ref_utc) + hz * 900 <= cutoff


def _rows(f: Path, hz: int, scen: str, part: str, cutoff: int | None) -> pd.DataFrame:
    d = pd.read_parquet(f, columns=sorted(set(SCENARIO_ROWS[scen]) | {"id_home", "id_ref_utc", "id_horizon_steps", "meta_in_calibration_window"}))
    d = d[(d.id_horizon_steps == hz) & ~d.meta_in_calibration_window]
    if part == "fit":
        d = d[fit_mask(d.id_ref_utc.to_numpy(), hz, cutoff)]
    elif part == "A":
        d = d[d.id_ref_utc > cutoff]
    d = d[np.isfinite(d[SCENARIO_ROWS[scen]].to_numpy(float)).all(axis=1)]
    return d


def _base(scen: str) -> str:
    return "base_phys_cal_c" if scen == "P" else "base_persist_c"


class Ridge:
    """Ridge por ecuaciones normales acumuladas (sin cargar todo); escalado con medias de entrenamiento."""

    def __init__(self, cols, lam=1.0):
        self.cols, self.lam = cols, lam
        p = len(cols) + 1
        self.n, self.s, self.ss = 0, np.zeros(p - 1), np.zeros(p - 1)
        self.xtx, self.xty = np.zeros((p, p)), np.zeros(p)

    def moments(self, X):
        self.n += len(X); self.s += X.sum(0); self.ss += (X ** 2).sum(0)

    def finish_moments(self):
        self.mu = self.s / self.n
        self.sd = np.sqrt(np.maximum(self.ss / self.n - self.mu ** 2, 0)); self.sd[self.sd == 0] = 1.0

    def _z(self, X):
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])

    def accumulate(self, X, y):
        Z = self._z(X); self.xtx += Z.T @ Z; self.xty += Z.T @ y

    def solve(self):
        pen = self.lam * np.eye(len(self.xty)); pen[0, 0] = 0.0
        self.beta = np.linalg.solve(self.xtx + pen, self.xty)

    def predict(self, X):
        return self._z(X) @ self.beta


def step_experimentos(mlp_rows: int) -> None:
    from sklearn.neural_network import MLPRegressor
    import sklearn

    t_start = time.time()
    train, val = _home_files("train"), _home_files("validation")
    cut = _cutoffs(train)
    train = [(h, f) for h, f in train if h in cut]
    rng = np.random.default_rng(SEED)
    inner = set(rng.choice([h for h, _ in train], size=max(1, len(train) // 5), replace=False).tolist())  # parada temprana del MLP
    per_home, params, timings = [], {}, {}
    for scen in ("P", "F"):
        sets = ["P_completo"] if scen == "P" else ["F_completo", "F_comun_espana"]
        for hz in HORIZONS:
            t0 = time.time()
            base = _base(scen)
            # --- ajuste: momentos, ridge, sesgo constante y muestra para el MLP (todo con la parte "fit") ---
            ridges = {s: Ridge(FEATURES[s]) for s in sets}
            bias_sum = bias_n = 0
            sample, n_fit_rows, n_fit_homes = {s: [] for s in sets}, 0, 0
            fit_frames = []
            for h, f in train:
                d = _rows(f, hz, scen, "fit", cut[h])
                if d.empty:
                    continue
                n_fit_rows += len(d); n_fit_homes += 1
                r = (d.y_temp_c - d[base]).to_numpy()
                bias_sum += r.sum(); bias_n += len(r)
                for s in sets:
                    ridges[s].moments(d[FEATURES[s]].to_numpy(float))
                fit_frames.append((h, f))
            for s in sets:
                ridges[s].finish_moments()
            # muestreo uniforme de filas para el MLP (probabilidad igual para todas las filas de ajuste)
            frac = min(1.0, mlp_rows / max(n_fit_rows, 1))
            for h, f in fit_frames:
                d = _rows(f, hz, scen, "fit", cut[h])
                r = (d.y_temp_c - d[base]).to_numpy()
                for s in sets:
                    X = d[FEATURES[s]].to_numpy(float)
                    ridges[s].accumulate(X, r)
                    pick = rng.random(len(d)) < frac
                    if pick.any():
                        sample[s].append((np.full(pick.sum(), h in inner), X[pick], r[pick]))
            bias = bias_sum / bias_n
            mlps = {}
            for s in sets:
                ridges[s].solve()
                isin = np.concatenate([a for a, _, _ in sample[s]])
                X = np.vstack([x for _, x, _ in sample[s]]); y = np.concatenate([b for _, _, b in sample[s]])
                Xz = (X - ridges[s].mu) / ridges[s].sd
                net = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=1e-4,
                                   batch_size=512, learning_rate_init=1e-3, random_state=SEED, max_iter=1, warm_start=True)
                best, best_state, wait, hist = np.inf, None, 0, []
                import warnings
                from sklearn.exceptions import ConvergenceWarning
                for epoch in range(40):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        net.fit(Xz[~isin], y[~isin])
                    mae = float(np.mean(np.abs(net.predict(Xz[isin]) - y[isin])))
                    hist.append(mae)
                    if mae < best - 1e-5:
                        best, wait = mae, 0
                        best_state = ([w.copy() for w in net.coefs_], [b.copy() for b in net.intercepts_], epoch + 1)
                    else:
                        wait += 1
                        if wait >= 4:
                            break
                net.coefs_, net.intercepts_ = best_state[0], best_state[1]
                mlps[s] = net
                params[f"{scen}|h{hz}|{s}"] = {"ridge_lambda": ridges[s].lam, "ridge_beta_z": ridges[s].beta.round(5).tolist(),
                                               "features": FEATURES[s], "mlp_filas_ajuste": int((~isin).sum()),
                                               "mlp_filas_parada": int(isin.sum()), "mlp_epocas_mejor": best_state[2],
                                               "mlp_mae_parada_por_epoca": [round(x, 5) for x in hist]}
            params[f"{scen}|h{hz}|bias"] = {"bias_c": bias, "filas_ajuste": n_fit_rows, "viviendas_ajuste": n_fit_homes}
            # --- evaluación vivienda a vivienda: A (entrenamiento, último 20 % del tiempo) y B (validación) ---
            for part, files in (("A", train), ("B", val)):
                for h, f in files:
                    d = _rows(f, hz, scen, part, cut.get(h))
                    if d.empty:
                        continue
                    y = d.y_temp_c.to_numpy()
                    preds = {"persistencia": d.base_persist_c.to_numpy()}
                    if scen == "P":
                        preds["fisica_previa"] = d.base_phys_prior_c.to_numpy()
                        preds["fisica_calibrada"] = d.base_phys_cal_c.to_numpy()
                        preds["fisica_cal+sesgo"] = preds["fisica_calibrada"] + bias
                    else:
                        preds["fisica_F_calibrada"] = d.base_physF_cal_c.to_numpy()
                        preds["persistencia+sesgo"] = preds["persistencia"] + bias
                    for s in sets:
                        X = d[FEATURES[s]].to_numpy(float)
                        b = d[base].to_numpy()
                        preds[f"ridge_{s}"] = b + ridges[s].predict(X)
                        preds[f"mlp_{s}"] = b + mlps[s].predict((X - ridges[s].mu) / ridges[s].sd)
                    for name, p in preds.items():
                        e = p - y
                        per_home.append(dict(escenario=scen, horizonte=hz, particion=part, homeid=h, modelo=name, n=len(e),
                                             sae=float(np.abs(e).sum()), sse=float((e ** 2).sum()), se=float(e.sum())))
            timings[f"{scen}|h{hz}"] = round(time.time() - t0, 1)
            log(f"experimentos {scen} h={hz}: ajuste {n_fit_rows} filas de {n_fit_homes} viviendas; {timings[f'{scen}|h{hz}']} s")
    ph = pd.DataFrame(per_home)
    OUT.mkdir(parents=True, exist_ok=True)
    ph.to_csv(OUT / "errores_por_vivienda.csv", index=False)
    summary = summarize(ph)
    summary.to_csv(OUT / "resultados.csv", index=False)
    rec = {"creado_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "semilla": SEED,
           "particiones_sha256": load_manifest(SPLITS)["sha256"], "fraccion_A": A_FRACTION,
           "viviendas_parada_temprana": sorted(int(x) for x in inner), "parametros": params, "tiempos_s": timings,
           "tiempo_total_s": round(time.time() - t_start, 1),
           "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
           "mlp": "MLPRegressor(32,16), ReLU, Adam lr=1e-3, alpha=1e-4, lote 512, pérdida cuadrática, parada temprana con viviendas de entrenamiento apartadas (paciencia 4, máx. 40 épocas)",
           "nota": "Validación: A = viviendas de entrenamiento, último 20 % del tiempo; B = viviendas de validación. La prueba no se ha abierto."}
    (OUT / "registro_experimentos.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    log(f"experimentos: {len(summary)} filas de resumen; {rec['tiempo_total_s']} s")


def summarize(ph: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """MAE y RMSE micro (por fila) y MAE macro (media por vivienda) con IC 95 % por bootstrap de viviendas."""
    rng = np.random.default_rng(SEED)
    rows = []
    for (scen, hz, part), g in ph.groupby(["escenario", "horizonte", "particion"]):
        homes = sorted(g.homeid.unique())
        idx = rng.integers(0, len(homes), size=(n_boot, len(homes)))
        ref = g[g.modelo == "persistencia"].set_index("homeid").reindex(homes)
        ref_macro = (ref.sae / ref.n).to_numpy()
        for name, gm in g.groupby("modelo"):
            gm = gm.set_index("homeid").reindex(homes)
            hm = (gm.sae / gm.n).to_numpy()
            boot = hm[idx].mean(1)
            diff = (hm - ref_macro)[idx].mean(1)
            rows.append(dict(escenario=scen, horizonte_min=15 * hz, particion=part, modelo=name,
                             viviendas=len(homes), filas=int(gm.n.sum()),
                             mae_micro=gm.sae.sum() / gm.n.sum(), rmse_micro=np.sqrt(gm.sse.sum() / gm.n.sum()),
                             sesgo_micro=gm.se.sum() / gm.n.sum(),
                             mae_macro=hm.mean(), mae_macro_ic95_inf=np.quantile(boot, 0.025), mae_macro_ic95_sup=np.quantile(boot, 0.975),
                             skill_macro_vs_persistencia=1 - hm.mean() / ref_macro.mean(),
                             dif_macro_vs_persistencia_ic95_inf=np.quantile(diff, 0.025), dif_macro_vs_persistencia_ic95_sup=np.quantile(diff, 0.975)))
    return pd.DataFrame(rows)


def _acf(x: np.ndarray, lags) -> dict[int, tuple[float, int]]:
    """Autocorrelación con pares completos (los huecos se respetan: NaN no se rellena)."""
    x = x - np.nanmean(x)
    var = np.nanmean(x ** 2)
    out = {}
    for L in lags:
        a, b = x[:-L], x[L:]
        ok = np.isfinite(a) & np.isfinite(b)
        out[L] = (float(np.mean(a[ok] * b[ok]) / var) if ok.sum() > 10 and var > 0 else np.nan, int(ok.sum()))
    return out


def step_eda_extra() -> None:
    """Dependencia temporal (entrenamiento + validación) y viviendas activas por mes (cobertura: todas)."""
    m = load_manifest(SPLITS)
    dev = sorted(m["homes"]["train"] + m["homes"]["validation"])
    lags = [1, 2, 4, 8, 16, 48, 96, 192, 672]
    rows = []
    for h in dev:
        f = MASTER / "room_climate" / f"home{h}.parquet"
        if not f.exists():
            continue
        c = pd.read_parquet(f, columns=["roomid", "bin_start", "temp_last"])
        for rid, g in c.groupby("roomid"):
            k = (g.bin_start.to_numpy() // 900).astype(np.int64)
            grid = np.full(k.max() - k.min() + 1, np.nan)
            grid[k - k.min()] = g.temp_last.to_numpy(float)
            grid[(grid < 0) | (grid > 40)] = np.nan
            for L, (r, n) in _acf(grid, lags).items():
                rows.append(dict(serie="temperatura_interior", homeid=h, roomid=int(rid), lag_15min=L, acf=r, pares=n))
    # Residuo de la física calibrada a 1 h en el escenario P, en la rejilla horaria de referencias
    for h in dev:
        f = PROC / f"home{h}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=["id_room", "id_ref_utc", "id_horizon_steps", "y_temp_c", "base_phys_cal_c", "meta_in_calibration_window"])
        d = d[(d.id_horizon_steps == 4) & ~d.meta_in_calibration_window]
        for rid, g in d.groupby("id_room"):
            k = (g.id_ref_utc.to_numpy() // 3600).astype(np.int64)
            if len(k) < 50:
                continue
            grid = np.full(k.max() - k.min() + 1, np.nan)
            grid[k - k.min()] = (g.y_temp_c - g.base_phys_cal_c).to_numpy(float)
            for L, (r, n) in _acf(grid, [1, 2, 4, 6, 12, 24, 48, 168]).items():
                rows.append(dict(serie="residuo_fisica_cal_1h", homeid=h, roomid=int(rid), lag_15min=4 * L, acf=r, pares=n))
    a = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    a.to_csv(OUT / "autocorrelacion_por_estancia.csv", index=False)
    s = a.groupby(["serie", "lag_15min"]).acf.agg(["count", "median", lambda v: v.quantile(0.1), lambda v: v.quantile(0.9)]).reset_index()
    s.columns = ["serie", "lag_15min", "estancias", "acf_mediana", "acf_p10", "acf_p90"]
    s.to_csv(OUT / "autocorrelacion_resumen.csv", index=False)
    q = pd.read_parquet(MASTER / "sensor_quality.parquet")
    t = q[(q.box == "room") & (q.stype == "temperature")].groupby("homeid").agg(a=("first_ts", "min"), b=("last_ts", "max"))
    months = pd.period_range(pd.to_datetime(t.a.min(), unit="s"), pd.to_datetime(t.b.max(), unit="s"), freq="M")
    act = [dict(mes=str(p), viviendas_activas=int(((t.a < p.end_time.timestamp()) & (t.b >= p.start_time.timestamp())).sum())) for p in months]
    pd.DataFrame(act).to_csv(OUT / "viviendas_activas_por_mes.csv", index=False)
    log(f"eda extra: {len(a)} filas de autocorrelación; {len(act)} meses")


# Variables originales de IDEAL que NO pasan al dataset térmico, con su clasificación y motivo.
ORIGINAL_NOT_KEPT = [
    ("sensor room/humidity (hum_mean, hum_min, hum_max)", "Solo metadato", "Solo se conserva el último valor (hum_t0_pct); el resto queda en data/master"),
    ("sensor room/temperature (temp_min, temp_max, temp_n, temp_last_offset_s)", "Solo metadato", "Calidad del intervalo; quedan en data/master/room_climate"),
    ("tempprobe central-heating-flow (ch_flow_mean)", "Transformar", "Se convierte en heat_* (ida ≥ 40 °C); la temperatura de ida no entra como variable"),
    ("tempprobe central-heating-return", "Pendiente", "Señal independiente para validar el umbral (umbral_calefaccion.py); posible entrada en la Entrega 3"),
    ("tempprobe hot-water-hot-pipe / hot-water-cold-pipe", "Pendiente", "Separa agua caliente sanitaria de calefacción en el contraste del umbral; no es entrada"),
    ("tempprobe radiator-input / radiator-output (solo ampliadas)", "Pendiente", "Solo 39 viviendas ampliadas: no generaliza a todas"),
    ("electric-mains electric-combined (mains_wh)", "Excluir", "Tarea distinta (consumo eléctrico); tabla data/tasks/electricity"),
    ("electric-subcircuit / electric-appliance", "Excluir", "Solo parte de las viviendas; no forman parte del problema térmico"),
    ("gas-pulse gas (gas_wh)", "Pendiente", "Proxy de calefacción alternativo (Madrid no tiene sondas); tabla data/tasks/gas"),
    ("weather humidity_pct, wind_kph, wind_direction, conditions", "Pendiente", "Viento: posible efecto en infiltraciones; sin hipótesis fijada todavía"),
    ("weather temperature_c_mean, temperature_c_n", "Solo metadato", "Se usa el último valor del intervalo (ext_t0_c), coherente con tin_t0_c"),
    ("home: residents, occupied_days/nights, income_band, education, etc.", "Excluir", "Socioeconómicas: riesgo de que el modelo aprenda la vivienda y no la física; no existen en Madrid"),
    ("home: install_type, hometype", "Solo metadato", "Estratos de la partición; meta_hometype"),
    ("home: build_era", "Transformar", "Fija el aislamiento previo de la física (ERA_TO_INSULATION); meta_build_era"),
    ("room: floor_area_m2, height_m, has_radiators", "Transformar", "Fijan C, H y P de la física previa; meta_floor_area_m2, meta_has_radiators"),
    ("room: external_walls, external_windows, trvs, windows_openable, clothes_drying", "Pendiente", "Posibles entradas estáticas del corrector; muchas ausencias declaradas"),
    ("meterreading, tariff, person, other_appliance", "Excluir", "Fuera del problema térmico"),
    ("sensorbox temperatureInaccuracy (metadato del sensor)", "Pendiente", "Análisis de sensibilidad previsto (D-04)"),
]


def step_diccionario(dest: Path) -> None:
    """DICCIONARIO_VARIABLES.csv: variables nuevas (con su origen y orden) y variables originales no conservadas."""
    task_cols = list(pd.read_parquet(next((TASKS / "thermal").glob("home*.parquet"))).columns)
    decision = {"id": "Solo metadato", "t": "Transformar", "y": "Conservar", "tin": "Conservar", "hum": "Conservar",
                "ext": "Conservar", "heat": "Transformar", "ctrl": "Conservar", "base": "Solo metadato", "meta": "Solo metadato"}
    rows = []
    for pos, (name, grp, src, unit, dtype, desc) in enumerate(SCHEMA, start=1):
        derived = src not in task_cols
        dec = "Transformar" if derived else decision[grp]
        if grp == "meta" and name in ("meta_build_era", "meta_floor_area_m2", "meta_has_radiators"):
            dec = "Solo metadato"
        rows.append(dict(nombre_nuevo=name, grupo=grp, posicion_nueva=pos, columna_origen=src,
                         posicion_origen=task_cols.index(src) + 1 if not derived else None,
                         transformacion="renombrado" if not derived else src, unidad=unit, tipo=dtype,
                         decision=dec, uso_P="sí" if name in FEATURES["P_completo"] else "no",
                         uso_F="sí" if name in FEATURES["F_completo"] else "no",
                         uso_comun_espana="sí" if name in FEATURES["F_comun_espana"] else "no", descripcion=desc))
    for src in task_cols:
        if src not in [s[2] for s in SCHEMA]:
            rows.append(dict(nombre_nuevo=None, grupo=None, posicion_nueva=None, columna_origen=src,
                             posicion_origen=task_cols.index(src) + 1, transformacion="no pasa", decision="Excluir",
                             descripcion="Columna de la tabla de tareas sin correspondencia (revisar)"))
    for src, dec, why in ORIGINAL_NOT_KEPT:
        rows.append(dict(nombre_nuevo=None, grupo=None, posicion_nueva=None, columna_origen=src, posicion_origen=None,
                         transformacion="no pasa al dataset térmico", decision=dec, descripcion=why))
    pd.DataFrame(rows).to_csv(dest / "DICCIONARIO_VARIABLES.csv", index=False, encoding="utf-8")
    log(f"diccionario: {len(rows)} filas")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pasos", default="limpieza,dataset,eda_extra,inventario,experimentos")
    p.add_argument("--metadata", type=Path)
    p.add_argument("--zip", type=Path)
    p.add_argument("--mlp-filas", type=int, default=200_000)
    a = p.parse_args(argv)
    for paso in a.pasos.split(","):
        log(f"paso {paso}")
        {"inventario": lambda: step_inventario(a.metadata, a.zip), "limpieza": step_limpieza, "dataset": step_dataset,
         "eda_extra": step_eda_extra, "diccionario": lambda: step_diccionario(ROOT / "entregas" / "entrega2_avance"),
         "experimentos": lambda: step_experimentos(a.mlp_filas)}[paso]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())