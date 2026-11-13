"""
Evaluación del primer experimento: persistencia, ridge y MLP sobre las MISMAS filas, horizonte y métricas.

Qué hace:
  1. Calcula, vivienda a vivienda, n, MAE, RMSE y sesgo medio (°C) de cada modelo en tres grupos:
     ajuste (muestra de entrenamiento), parada (viviendas de entrenamiento apartadas) y validación (TODAS las
     filas admitidas de las 50 viviendas de validación, sin submuestrear ni quitar filas difíciles).
  2. Resume por grupo: MAE MACRO (media de las viviendas; métrica principal), MAE y RMSE micro, sesgo, e IC del
     95 % por bootstrap de VIVIENDAS. Las filas de una vivienda están muy autocorrelacionadas: la unidad
     independiente es la vivienda, no la fila (no se usa ninguna fórmula AR(1)).
  3. Compara en pares (MLP − persistencia, MLP − ridge) con el mismo remuestreo de viviendas.
  4. Comparación SEPARADA con la física F (`base_physF_cal_c`), solo en las filas de validación donde existe.
     La física usa la calefacción y τ, que no forman parte del escenario F común: por eso no entra en la tabla
     principal.
  5. Distribución de errores (histograma, en CSV) y tres figuras para la memoria.
Qué recibe: `resultados/modelos_h{H}.joblib`, la muestra y `data/processed/termico_v1` (solo validación).
Qué produce: en `resultados/`: metricas_por_vivienda_h{H}.csv, resumen_h{H}.csv, diferencias_h{H}.csv,
histograma_errores_h{H}.csv y fig1–fig4 en PNG.
Papel: única fuente de las cifras que se comuniquen. La prueba NO se evalúa aquí.

Uso: .venv/Scripts/python.exe -I machine_learning/modelo_mlp/evaluar.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, root_mean_squared_error  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configuracion as C  # noqa: E402
import datos  # noqa: E402

BORDES_ERROR = np.arange(-5, 5.0001, 0.02)  # K


def predicciones(modelos: dict, d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predicción de temperatura (°C) de cada modelo para las filas `d` (todas con las mismas filas)."""
    X, _, base = datos.matrices(d)
    return {"persistencia": base, "ridge": base + modelos["ridge"].predict(X), "mlp": base + modelos["mlp"].predict(X)}


def metricas(y: np.ndarray, pred: np.ndarray) -> dict:
    """n, MAE, RMSE y sesgo medio (pred − y; positivo = el modelo sobreestima), en °C."""
    return {"n": len(y), "mae": mean_absolute_error(y, pred), "rmse": root_mean_squared_error(y, pred),
            "sesgo": float(np.mean(pred - y))}


def por_vivienda(modelos: dict, grupo: str, d: pd.DataFrame, hist: dict | None = None) -> list[dict]:
    """Métricas por vivienda y modelo. Añade la comparación con la física donde exista (solo validación)."""
    filas = []
    for h, dh in d.groupby("id_home"):
        y = dh[C.OBJETIVO].to_numpy(float)
        preds = predicciones(modelos, dh)
        for modelo, p in preds.items():
            filas.append({"grupo": grupo, "conjunto": "F_comun", "id_home": h, "modelo": modelo, **metricas(y, p)})
            if hist is not None:
                hist[modelo] = hist.get(modelo, 0) + np.histogram(p - y, bins=BORDES_ERROR)[0]
        con_fisica = np.isfinite(dh.base_physF_cal_c.to_numpy(float))
        if grupo == "validacion" and con_fisica.any():
            preds["fisica_F"] = dh.base_physF_cal_c.to_numpy(float)
            for modelo, p in preds.items():
                filas.append({"grupo": grupo, "conjunto": "con_fisica_F", "id_home": h, "modelo": modelo,
                              **metricas(y[con_fisica], p[con_fisica])})
    return filas


def bootstrap_viviendas(valores: np.ndarray, replicas: int = C.REPLICAS_BOOTSTRAP, semilla: int = C.SEMILLA) -> tuple[float, float]:
    """IC del 95 % de la MEDIA de un valor por vivienda, remuestreando viviendas con reemplazo (percentiles)."""
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(valores), size=(replicas, len(valores)))
    medias = valores[idx].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def resumir(pv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumen por (grupo, conjunto, modelo) y diferencias en pares de MAE por vivienda."""
    res = []
    for (g, c, mod), x in pv.groupby(["grupo", "conjunto", "modelo"], sort=False):
        lo, hi = bootstrap_viviendas(x.mae.to_numpy())
        res.append({"grupo": g, "conjunto": c, "modelo": mod, "viviendas": len(x), "filas": int(x.n.sum()),
                    "mae_macro": x.mae.mean(), "mae_macro_ic95": f"[{lo:.4f}, {hi:.4f}]",
                    "mae_micro": np.average(x.mae, weights=x.n), "rmse_micro": float(np.sqrt(np.average(x.rmse ** 2, weights=x.n))),
                    "sesgo_micro": np.average(x.sesgo, weights=x.n)})
    dif = []
    for (g, c), x in pv.groupby(["grupo", "conjunto"], sort=False):
        t = x.pivot(index="id_home", columns="modelo", values="mae")
        for a, b in (("mlp", "persistencia"), ("mlp", "ridge"), ("ridge", "persistencia"), ("mlp", "fisica_F")):
            if a in t and b in t:
                d = (t[a] - t[b]).to_numpy()
                lo, hi = bootstrap_viviendas(d)
                dif.append({"grupo": g, "conjunto": c, "comparacion": f"{a} − {b}", "viviendas": len(d),
                            "dif_mae_macro": d.mean(), "ic95": f"[{lo:.4f}, {hi:.4f}]",
                            "viviendas_donde_mejora": int((d < 0).sum())})
    return pd.DataFrame(res), pd.DataFrame(dif)


# Colores: persistencia en gris (es la referencia); ridge y MLP con los dos primeros tonos de una paleta categórica
# validada para daltonismo. Además del color, cada modelo tiene su propio marcador y etiqueta.
COLOR = {"persistencia": "#8a8984", "ridge": "#2a78d6", "mlp": "#eb6834"}
MARCA = {"persistencia": "s", "ridge": "o", "mlp": "^"}
NOMBRE = {"persistencia": "Persistencia", "ridge": "Ridge", "mlp": "MLP"}
TINTA, TINTA_2 = "#0b0b0b", "#52514e"


def _estilo(ax) -> None:
    """Ejes discretos: sin marco superior ni derecho, rejilla tenue y texto en gris oscuro."""
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TINTA_2)
    ax.tick_params(colors=TINTA_2, labelsize=8)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)


def figuras(pv: pd.DataFrame, registro: dict) -> None:
    """Tres figuras para la memoria (y la curva de aprendizaje si existe):
    1) evolución del error del MLP por época, con las referencias en las viviendas de parada;
    2) MAE medio por vivienda de cada modelo e IC del 95 % en ajuste, parada y validación;
    3) MAE por vivienda de validación frente al de persistencia (heterogeneidad entre viviendas).
    """
    H = C.HORIZONTE
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": TINTA, "text.color": TINTA})

    # 1. Curva de entrenamiento. El MAE de Δ es igual al MAE de la temperatura (ŷ − y = Δ̂ − Δ).
    h = pd.DataFrame(registro["mlp"]["historial"])
    pp = pv[(pv.grupo == "parada") & (pv.conjunto == "F_comun")]
    par = {mod: np.average(x.mae, weights=x.n) for mod, x in pp.groupby("modelo")}
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(h.epoca, h.mae_ajuste, color=COLOR["mlp"], lw=2, ls="--", label="MLP, ajuste (117 viviendas vistas)")
    ax.plot(h.epoca, h.mae_parada, color=COLOR["mlp"], lw=2, label="MLP, parada (30 viviendas no vistas)")
    for mod in ("persistencia", "ridge"):
        ax.axhline(par[mod], color=COLOR[mod], lw=1.5, ls=":")
        ax.text(h.epoca.max() * 0.45, par[mod] + 0.0005, f"{NOMBRE[mod]}, parada ({par[mod]:.3f})", ha="center", va="bottom",
                fontsize=8, color=TINTA_2)
    ax.axvline(registro["mlp"]["mejor_epoca"], color=TINTA_2, lw=0.8)
    ax.text(registro["mlp"]["mejor_epoca"] - 0.3, 0.27, "época guardada", ha="right", fontsize=8, color=TINTA_2)
    ax.set(xlabel="época", ylabel="MAE (°C)", title=f"Entrenamiento del MLP (horizonte {H * 15} min)")
    _estilo(ax); ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.93))
    fig.tight_layout(); fig.savefig(C.RESULTADOS / f"fig1_curva_entrenamiento_h{H}.png", dpi=200); plt.close(fig)

    # 2. Comparación de modelos: MAE macro por vivienda con IC del 95 % (bootstrap de viviendas).
    pc = pv[pv.conjunto == "F_comun"]
    grupos = [("ajuste", "Ajuste\n(117 viv.)"), ("parada", "Parada\n(30 viv.)"), ("validacion", "Validación\n(50 viv.)")]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for i, (g, _) in enumerate(grupos):
        for j, mod in enumerate(("persistencia", "ridge", "mlp")):
            v = pc[(pc.grupo == g) & (pc.modelo == mod)].mae.to_numpy()
            lo, hi = bootstrap_viviendas(v)
            y = i + (j - 1) * 0.24
            ax.errorbar(v.mean(), y, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt=MARCA[mod], ms=7, color=COLOR[mod],
                        ecolor=COLOR[mod], elinewidth=1.5, capsize=0, label=NOMBRE[mod] if i == 0 else None)
            ax.text(hi + 0.002, y, f"{v.mean():.3f}", va="center", fontsize=7.5, color=TINTA_2)
    ax.set_yticks(range(len(grupos)), [n for _, n in grupos]); ax.invert_yaxis()
    ax.set(xlabel="MAE medio por vivienda (°C) e IC del 95 %", title="Error de cada modelo por conjunto de viviendas")
    _estilo(ax); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); fig.savefig(C.RESULTADOS / f"fig2_comparacion_modelos_h{H}.png", dpi=200); plt.close(fig)

    # 3. Validación vivienda a vivienda: MAE del modelo frente al de persistencia.
    v = pc[pc.grupo == "validacion"].pivot(index="id_home", columns="modelo", values="mae")
    fig, ax = plt.subplots(figsize=(4.6, 4.5))
    lim = [0, float(v.max().max()) * 1.05]
    ax.plot(lim, lim, color=TINTA_2, lw=0.8)
    ax.text(lim[1] * 0.97, lim[1] * 0.92, "igual que\npersistencia", ha="right", va="top", fontsize=7.5, color=TINTA_2)
    for mod in ("ridge", "mlp"):
        ax.scatter(v.persistencia, v[mod], s=26, marker=MARCA[mod], color=COLOR[mod], edgecolor="white", lw=0.6,
                   label=f"{NOMBRE[mod]} (mejora en {int((v[mod] < v.persistencia).sum())} de {len(v)})")
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="MAE de persistencia (°C)", ylabel="MAE del modelo (°C)",
           title="Validación: una marca por vivienda\n(por debajo de la diagonal = mejora)")
    _estilo(ax); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(C.RESULTADOS / f"fig3_mae_por_vivienda_h{H}.png", dpi=200); plt.close(fig)

    if "curva_aprendizaje" in registro:  # figura complementaria
        c = pd.DataFrame(registro["curva_aprendizaje"])
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        for mod in ("ridge", "mlp"):
            ax.plot(c.filas, c[f"{mod}_mae_ajuste"], marker=MARCA[mod], ls="--", color=COLOR[mod], label=f"{NOMBRE[mod]}, ajuste")
            ax.plot(c.filas, c[f"{mod}_mae_parada"], marker=MARCA[mod], color=COLOR[mod], label=f"{NOMBRE[mod]}, parada")
        ax.set(xscale="log", xlabel="filas de ajuste (escala logarítmica)", ylabel="MAE (°C)", title="Curva de aprendizaje")
        _estilo(ax); ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout(); fig.savefig(C.RESULTADOS / f"fig4_curva_aprendizaje_h{H}.png", dpi=200); plt.close(fig)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    H = C.HORIZONTE
    modelos = joblib.load(C.RESULTADOS / f"modelos_h{H}.joblib")
    registro = json.loads((C.RESULTADOS / f"entrenamiento_h{H}.json").read_text(encoding="utf-8"))
    m = pd.read_parquet(datos.ruta_muestra())
    filas = por_vivienda(modelos, "ajuste", m[m.grupo == "ajuste"]) + por_vivienda(modelos, "parada", m[m.grupo == "parada"])
    hist = {}
    for h in datos.viviendas()["validacion"]:  # vivienda a vivienda: nunca toda la validación en memoria
        d = datos.filas_admitidas(h)
        if not d.empty:
            filas += por_vivienda(modelos, "validacion", d, hist)
    pv = pd.DataFrame(filas)
    res, dif = resumir(pv)
    pv.to_csv(C.RESULTADOS / f"metricas_por_vivienda_h{H}.csv", index=False)
    res.to_csv(C.RESULTADOS / f"resumen_h{H}.csv", index=False)
    dif.to_csv(C.RESULTADOS / f"diferencias_h{H}.csv", index=False)
    centros = (BORDES_ERROR[:-1] + BORDES_ERROR[1:]) / 2
    pd.DataFrame({"error_c": centros, **hist}).to_csv(C.RESULTADOS / f"histograma_errores_h{H}.csv", index=False)
    figuras(pv, registro)
    print(res.to_string(index=False))
    print(dif.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())