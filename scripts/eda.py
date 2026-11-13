"""
Análisis exploratorio y de calidad de IDEAL (estadística descriptiva; ningún modelo se entrena).

Reglas:
- La COBERTURA (cuántos datos hay) se describe con todas las viviendas: no mira ningún valor.
- Todo lo que mira VALORES (distribuciones, perfiles, correlaciones, umbrales) usa solo viviendas de
  entrenamiento y validación. La prueba no se abre.
- Las tablas de tareas se muestrean con semilla fija para no cargar decenas de millones de filas.

Salida: `results/eda/*.csv` (cifras) y `docs/figuras/*.png` (figuras del informe).
Uso: python -I machine_learning/scripts/eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal.splits import load_manifest, split_of  # noqa: E402

MASTER = ROOT / "data" / "master"
TASKS = ROOT / "data" / "tasks"
OUT = ROOT / "results" / "eda"
FIG = ROOT / "docs" / "figuras"
CONFIG = json.loads((ROOT / "config" / "preparacion.json").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
TZ = "Europe/London"

# Paleta de referencia validada (skill dataviz, modo claro): azul, naranja, aguamarina; texto en grises.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def csv(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)


def dev_homes() -> tuple[dict[int, str], list[int]]:
    split = split_of(load_manifest(ROOT / "splits" / "particiones.json"))
    return split, sorted(h for h, s in split.items() if s in ("train", "validation"))


def _family(family: str, homes: list[int], columns: list[str] | None = None) -> pd.DataFrame:
    parts = []
    for h in homes:
        p = MASTER / family / f"home{h}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=columns))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns or [])


def _local(bin_start: pd.Series) -> pd.DatetimeIndex:
    return pd.to_datetime(bin_start.to_numpy(), unit="s", utc=True).tz_convert(TZ)


# 1. Cobertura (todas las viviendas: solo cantidad de datos) ---------------------------------------
def coverage(summary: dict) -> None:
    q = pd.read_parquet(MASTER / "sensor_quality.parquet")
    homes = pd.read_parquet(MASTER / "homes.parquet")
    q["family"] = np.select(
        [q.box.eq("room") & q.stype.eq("temperature"), q.box.eq("room") & q.stype.eq("humidity"), q.box.eq("tempprobe"),
         q.box.eq("electric-mains"), q.box.eq("electric-subcircuit"), q.box.eq("electric-appliance"), q.box.eq("gas-pulse")],
        ["temperatura", "humedad", "sondas", "red eléctrica", "subcircuitos", "aparatos", "gas"], "otros")
    tab = q.groupby("family").agg(sensores=("sensorid", "size"), viviendas=("homeid", "nunique"),
                                  dias_mediana=("days", "median"), cobertura_mediana=("coverage", "median"),
                                  cobertura_p10=("coverage", lambda s: s.quantile(0.1))).reset_index()
    csv(tab, "cobertura_por_familia")
    summary["viviendas_metadatos"] = int(len(homes))
    summary["viviendas_con_datos"] = int(q.homeid.nunique())
    summary["cobertura"] = tab.to_dict(orient="records")

    t = q[q.family == "temperatura"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].hist(t.days, bins=40, color=C1, edgecolor="white", linewidth=0.5)
    ax[0].set(xlabel="días entre la primera y la última lectura", ylabel="sensores", title="Duración por sensor de temperatura")
    ax[1].hist(t.coverage.clip(0, 1), bins=40, color=C1, edgecolor="white", linewidth=0.5)
    ax[1].set(xlabel="fracción de intervalos de 15 min con dato", ylabel="sensores", title="Cobertura dentro de ese periodo")
    save(fig, "cobertura_temperatura")

    log = pd.read_parquet(MASTER / "extraction_log.parquet")
    disc = pd.DataFrame([json.loads(d) for d in log.discarded]).sum()
    csv(pd.DataFrame({"motivo": disc.index, "lecturas": disc.values}), "lecturas_descartadas")
    summary["lecturas_leidas"] = int(log.rows_read.sum())
    summary["lecturas_descartadas"] = {k: int(v) for k, v in disc.items()}
    summary["anomalias"] = int(log.anomalies.sum())


# 2. Temperatura interior y caldera (entrenamiento + validación) -----------------------------------
def thermal(homes: list[int], summary: dict) -> None:
    rooms = pd.read_parquet(MASTER / "rooms.parquet")[["homeid", "roomid", "room_type"]]
    lo, hi = CONFIG["valid_ranges"]["room_temp_c"]
    # Vivienda a vivienda (no caben todas en memoria): histogramas de 0,1 °C de los que salen los cuantiles
    # (error de discretización ≤ 0,05 °C) y las medias (centro de cada celda).
    edges = np.round(np.arange(lo, hi + 0.1, 0.1), 2)
    mid = (edges[:-1] + edges[1:]) / 2
    seasons = ["nov–mar", "jun–ago", "resto"]
    h_type: dict[str, np.ndarray] = {}
    h_prof = np.zeros((len(seasons), 24, len(mid)), dtype=np.int64)
    n_out = n_all = 0
    for h in homes:
        path = MASTER / "room_climate" / f"home{h}.parquet"
        if not path.exists():
            continue
        clim = pd.read_parquet(path, columns=["homeid", "roomid", "bin_start", "temp_mean"])
        out = ~clim.temp_mean.between(lo, hi)
        n_out += int(out.sum()); n_all += len(clim)
        clim = clim[~out].merge(rooms, on=["homeid", "roomid"], how="left")
        t = _local(clim.bin_start)
        season = np.where(t.month.isin([11, 12, 1, 2, 3]), 0, np.where(t.month.isin([6, 7, 8]), 1, 2))
        b = np.clip(np.searchsorted(edges, clim.temp_mean.to_numpy(), side="right") - 1, 0, len(mid) - 1)
        np.add.at(h_prof, (season, t.hour.to_numpy(), b), 1)
        for rt, idx in clim.groupby(clim.room_type.astype(str)).indices.items():
            h_type[rt] = h_type.get(rt, np.zeros(len(mid), dtype=np.int64)) + np.bincount(b[idx], minlength=len(mid))
    summary["temp_interior_fuera_de_rango"] = {"intervalos": n_out, "fraccion": n_out / max(n_all, 1)}

    def q(hist, p):
        c = np.cumsum(hist)
        return float(mid[np.searchsorted(c, p * c[-1])]) if c[-1] else np.nan

    desc = pd.DataFrame([{"room_type": rt, "count": int(v.sum()), "mean": float((v * mid).sum() / v.sum()),
                          "5%": q(v, 0.05), "50%": q(v, 0.5), "95%": q(v, 0.95)} for rt, v in sorted(h_type.items())])
    csv(desc, "temp_interior_por_estancia")
    prof = pd.DataFrame([{"season": s, "hour": hr, "mean": float((h_prof[i, hr] * mid).sum() / max(h_prof[i, hr].sum(), 1)),
                          "p25": q(h_prof[i, hr], 0.25), "p75": q(h_prof[i, hr], 0.75), "n": int(h_prof[i, hr].sum())}
                         for i, s in enumerate(seasons) for hr in range(24)])
    csv(prof, "temp_interior_perfil_horario")
    allh = h_prof.sum(axis=(0, 1))

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    sel = (mid >= 5) & (mid <= 32)
    ax[0].bar(mid[sel], allh[sel], width=0.1, color=C1, linewidth=0)
    ax[0].set(xlabel="°C (media de 15 min)", ylabel="intervalos", title="Temperatura interior")
    for season, color in (("nov–mar", C1), ("jun–ago", C2)):
        p = prof[prof.season == season]
        ax[1].plot(p.hour, p["mean"], color=color, label=season)
        ax[1].fill_between(p.hour, p.p25, p.p75, color=color, alpha=0.15, linewidth=0)
        ax[1].annotate(season, (p.hour.iloc[-1], p["mean"].iloc[-1]), xytext=(3, 0), textcoords="offset points", color=INK2, va="center", fontsize=8)
    ax[1].set(xlabel="hora local", ylabel="°C", title="Perfil diario (media y p25–p75)", xticks=range(0, 24, 3), xlim=(0, 26))
    save(fig, "temp_interior")

    boiler = _family("boiler", homes, ["homeid", "bin_start", "ch_flow_mean"])
    if not boiler.empty and boiler.ch_flow_mean.notna().any():
        flow = boiler.ch_flow_mean.dropna()
        hist, edges = np.histogram(flow, bins=np.arange(0, 85, 1))
        csv(pd.DataFrame({"desde_c": edges[:-1], "intervalos": hist}), "caldera_ida_histograma")
        thr = CONFIG["heating"]["flow_on_c"]
        summary["caldera"] = {"viviendas": int(boiler.homeid.nunique()), "intervalos": int(len(flow)),
                              "fraccion_sobre_umbral": float((flow >= thr).mean()), "umbral_c": thr,
                              "minimo_histograma_25_50_c": float(edges[25 + np.argmin(hist[25:50])])}
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        ax.bar(edges[:-1], hist, width=0.9, color=C1, align="edge")
        ax.axvline(thr, color=INK2, linestyle="--", linewidth=1)
        ax.annotate(f"umbral {thr} °C", (thr, hist.max() * 0.9), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
        ax.set(xlabel="temperatura de ida de la calefacción (°C, media de 15 min)", ylabel="intervalos", title="Caldera: dos modos (apagada / encendida)")
        save(fig, "caldera_ida")


# 3. Electricidad y gas (entrenamiento + validación) ------------------------------------------------
def energy(homes: list[int], summary: dict) -> None:
    hw = pd.read_parquet(MASTER / "home_weather.parquet").set_index("homeid")
    weather = pd.read_parquet(MASTER / "weather.parquet", columns=["location", "bin_start", "temperature_c_mean"])
    rows = []
    for fam, col in (("electricity", "mains_wh"), ("gas", "gas_wh")):
        d = _family(fam, homes, ["homeid", "bin_start", col])
        if d.empty:
            continue
        d["day"] = _local(d.bin_start).normalize()
        daily = d.groupby(["homeid", "day"])[col].agg(["sum", "size"]).reset_index()
        daily = daily[daily["size"] >= 90]  # días con al menos 90 de 96 intervalos con dato
        daily["kwh"] = daily["sum"] / 1000
        daily["fam"] = fam
        rows.append(daily[["homeid", "day", "fam", "kwh"]])
        t = _local(d.bin_start)
        prof = d.assign(hour=t.hour).groupby("hour")[col].mean().mul(4 / 1000).reset_index(name="kw_medio")
        csv(prof, f"{fam}_perfil_horario")
    if not rows:
        return
    daily = pd.concat(rows, ignore_index=True)
    desc = daily.groupby("fam").kwh.describe(percentiles=[0.05, 0.5, 0.95]).reset_index()
    csv(desc, "energia_diaria")
    summary["energia_diaria_kwh"] = desc.to_dict(orient="records")

    # Temperatura exterior diaria de la zona de cada vivienda (sin la sustitución por Edimburgo, por sencillez).
    weather["day"] = _local(weather.bin_start).normalize()
    wday = weather.groupby(["location", "day"], observed=True).temperature_c_mean.mean().rename("text").reset_index()
    daily["location"] = daily.homeid.map(hw.location)
    daily = daily.merge(wday, on=["location", "day"], how="left")
    corr = daily.dropna(subset=["text"]).groupby("fam").apply(lambda g: g.kwh.corr(g.text, method="spearman"), include_groups=False)
    summary["spearman_energia_diaria_vs_text"] = {k: float(v) for k, v in corr.items()}
    gas = daily[(daily.fam == "gas")].dropna(subset=["text"])
    if not gas.empty:
        bins = np.arange(-6, 26, 2)
        gas["tbin"] = pd.cut(gas.text, bins, labels=bins[:-1] + 1)
        g = gas.groupby("tbin", observed=True).kwh.agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "size"]).reset_index()
        g.columns = ["text_c", "mediana", "p25", "p75", "dias"]
        csv(g, "gas_vs_temperatura_exterior")
        fig, ax = plt.subplots(figsize=(4.6, 2.7))
        x = g.text_c.astype(float)
        ax.fill_between(x, g.p25, g.p75, color=C2, alpha=0.18, linewidth=0)
        ax.plot(x, g.mediana, color=C2, marker="o", markersize=4)
        ax.set(xlabel="temperatura exterior media del día (°C)", ylabel="kWh de gas al día", title="Gas diario frente a temperatura exterior (mediana, p25–p75)")
        save(fig, "gas_vs_exterior")


# 4. Tabla térmica: relaciones y error físico (entrenamiento + validación, muestreo) ----------------
def thermal_table(homes: list[int], split: dict, summary: dict) -> None:
    rng = np.random.default_rng(SEED)
    cols = ["homeid", "horizon_steps", "target_temp", "temp_t0", "text_t0", "heat_t0", "heat_last_1h", "hum_t0",
            "ctrl_heat_mean", "ctrl_text_mean", "persistence", "phys_prior", "phys_cal", "tau_cal_h", "in_calibration_window"]
    parts = []
    for h in homes:
        p = TASKS / "thermal" / f"home{h}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=cols, filters=[("horizon_steps", "==", 4)])
        d = d[~d.in_calibration_window]
        if len(d) > 20_000:
            d = d.iloc[np.sort(rng.choice(len(d), 20_000, replace=False))]
        parts.append(d)
    if not parts:
        return
    t = pd.concat(parts, ignore_index=True)
    t["delta_1h"] = t.target_temp - t.temp_t0
    t["gap_ext"] = t.temp_t0 - t.text_t0
    t["resid_phys_cal"] = t.target_temp - t.phys_cal
    cols_corr = ["delta_1h", "resid_phys_cal", "gap_ext", "temp_t0", "text_t0", "hum_t0", "heat_t0", "heat_last_1h", "ctrl_heat_mean"]
    c = t[cols_corr].corr(method="spearman")
    csv(c.reset_index().rename(columns={"index": "variable"}), "correlaciones_termicas_spearman")
    summary["filas_termicas_muestra_h4"] = int(len(t))

    taus = t.groupby("homeid").tau_cal_h.first().dropna()
    summary["tau_calibrada_h"] = {"viviendas": int(len(taus)), "mediana": float(taus.median()) if len(taus) else None}

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(c.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols_corr)), cols_corr, rotation=45, ha="right")
    ax.set_yticks(range(len(cols_corr)), cols_corr)
    ax.grid(False)
    for i in range(len(cols_corr)):
        for j in range(len(cols_corr)):
            v = c.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman")
    ax.set_title("Correlaciones a 1 h (muestra de entrenamiento y validación)")
    save(fig, "correlaciones_termicas")

    r = t.dropna(subset=["resid_phys_cal"])
    if len(r):
        r = r.dropna(subset=["ctrl_heat_mean"]).assign(heating=lambda x: np.where(x.ctrl_heat_mean > 0, "con calefacción", "sin calefacción"))
        fig, ax = plt.subplots(figsize=(4.6, 2.7))
        bins = np.arange(-4, 4.05, 0.1)
        for name, color in (("sin calefacción", C1), ("con calefacción", C2)):
            ax.hist(r.loc[r.heating == name, "resid_phys_cal"], bins=bins, histtype="step", color=color, linewidth=1.5, density=True, label=name)
        ax.legend(fontsize=8)
        ax.set(xlabel="real − física calibrada a 1 h (°C)", ylabel="densidad", title="Residuo de la física calibrada a 1 h")
        save(fig, "residuo_fisica")
        csv(r.groupby("heating").resid_phys_cal.describe(percentiles=[0.05, 0.5, 0.95]).reset_index(), "residuo_fisica_h4")


def physics_errors(summary: dict) -> None:
    p = ROOT / "results" / "fisica_errores.csv"
    if not p.exists():
        return
    e = pd.read_csv(p)
    v = e[e.split == "validation"]
    summary["fisica_validacion_mae"] = {f"{r.predictor}_h{r.horizon_steps}": round(float(r.mae), 3) for r in v.itertuples()}
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    names = {"persistence": "persistencia", "phys_prior": "física sin calibrar", "phys_cal": "física calibrada"}
    for (pred, color) in zip(("persistence", "phys_prior", "phys_cal"), (INK2, C2, C1)):
        d = v[v.predictor == pred].sort_values("horizon_steps")
        ax.plot(d.horizon_steps * 15, d.mae, color=color, marker="o", markersize=4, label=names[pred])
    ax.legend(fontsize=8)
    ax.set(xlabel="horizonte (min)", ylabel="MAE (°C)", title="Error de las referencias en validación", xticks=[15, 30, 60])
    save(fig, "fisica_mae_validacion")


def main() -> int:
    split, homes = dev_homes()
    summary: dict = {"viviendas_entrenamiento_validacion": len(homes), "semilla_muestreo": SEED}
    coverage(summary)
    thermal(homes, summary)
    energy(homes, summary)
    thermal_table(homes, split, summary)
    physics_errors(summary)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())