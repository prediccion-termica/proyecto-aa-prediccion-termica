"""
¿Es válido «ida de calefacción ≥ 40 °C (media de 15 min)» para decir que la calefacción funciona?

Se contrasta la regla con señales que no dependen de ella (estadística descriptiva; nada se entrena):
- gas: en una caldera combi, si la calefacción funciona se quema gas. Para no confundirlo con el agua
  caliente sanitaria se usan solo intervalos en que la tubería de agua caliente está fría;
- retorno: con la calefacción en marcha la ida está claramente más caliente que el retorno;
- radiadores (viviendas ampliadas): la entrada del radiador se calienta;
- forma del histograma de la ida en cada vivienda (valle entre los modos apagada y encendida).

Solo viviendas de entrenamiento y validación: la prueba no se abre.
Salida: `results/umbral/*.csv`, `results/umbral/resumen.json` y `docs/figuras/umbral_calefaccion.png`.
Uso: python -I machine_learning/scripts/umbral_calefaccion.py [--hw-frio 35]
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))
from eda import C1, C2, C3, INK2, MASTER, dev_homes, save  # noqa: E402

OUT = ROOT / "results" / "umbral"
THRESHOLDS = np.arange(25, 61, 1.0)
HIST_EDGES = np.arange(10, 81, 1.0)


def _read(family: str, h: int, columns=None) -> pd.DataFrame:
    p = MASTER / family / f"home{h}.parquet"
    return pd.read_parquet(p, columns=columns) if p.exists() else pd.DataFrame()


def home_frame(h: int) -> pd.DataFrame:
    """Un intervalo por fila con ida, retorno, agua caliente, gas y entrada de radiador (si hay)."""
    b = _read("boiler", h)
    if b.empty or "ch_flow_mean" not in b:
        return pd.DataFrame()
    d = b.set_index("bin_start")[[c for c in ("ch_flow_mean", "ch_return_mean", "hw_hot_mean") if c in b]]
    d = d[d.ch_flow_mean.notna()]
    gas = _read("gas", h, ["bin_start", "gas_wh"])
    clim = _read("room_climate", h, ["bin_start"])
    if not gas.empty and not clim.empty:
        # Igual que preparar_datos.py: sin pulso es 0 solo si ese intervalo el sistema enviaba datos.
        alive = pd.Index(clim.bin_start.unique())
        g = gas.groupby("bin_start").gas_wh.sum().reindex(alive).fillna(0.0)
        d["gas_wh"] = g.reindex(d.index)
    rad = _read("radiators", h)
    if not rad.empty:
        rin = rad[rad.probe == "radiator-input"]
        if not rin.empty:
            d["rad_in_max"] = rin.groupby("bin_start")["mean"].max().reindex(d.index)
    return d


def counts_by_threshold(d: pd.DataFrame, hw_cold: float) -> pd.DataFrame:
    """Tabla de contingencia (regla × gas) por umbral, solo en intervalos sin agua caliente sanitaria."""
    if "gas_wh" not in d or "hw_hot_mean" not in d:
        return pd.DataFrame()
    q = d[d.gas_wh.notna() & d.hw_hot_mean.notna() & (d.hw_hot_mean < hw_cold)]
    if q.empty:
        return pd.DataFrame()
    flow = q.ch_flow_mean.to_numpy()
    gas = q.gas_wh.to_numpy() > 0
    rows = []
    for t in THRESHOLDS:
        on = flow >= t
        rows.append({"umbral_c": t, "on_gas": int((on & gas).sum()), "on_sin_gas": int((on & ~gas).sum()),
                     "off_gas": int((~on & gas).sum()), "off_sin_gas": int((~on & ~gas).sum())})
    return pd.DataFrame(rows)


def valley(flow: pd.Series) -> dict:
    """Valle del histograma (suavizado) entre 25 y 55 °C y modos a cada lado; NaN si no es bimodal."""
    hist, _ = np.histogram(flow, bins=HIST_EDGES)
    sm = np.convolve(hist, np.ones(3) / 3, mode="same")
    x = HIST_EDGES[:-1] + 0.5
    win = (x >= 25) & (x <= 55)
    w = np.flatnonzero(win)
    low = w[sm[w] <= sm[w].min() + 1e-9]
    i = int(low[len(low) // 2])  # centro de la meseta mínima (un tramo vacío no se resuelve hacia su borde)
    lo, hi = sm[:i], sm[i + 1:]
    if lo.size == 0 or hi.size == 0:
        return {"valle_c": np.nan}
    weak = min(lo.max(), hi.max())
    depth = sm[i] / max(weak, 1e-9)
    # Bimodal: un valle de menos de la mitad del modo menor, y los dos modos con peso (≥ 5 % del mayor).
    bimodal = depth < 0.5 and weak >= 0.05 * sm.max()
    return {"valle_c": float(x[i]), "modo_bajo_c": float(x[np.argmax(lo)]), "modo_alto_c": float(x[i + 1 + np.argmax(hi)]),
            "profundidad_relativa": float(depth), "bimodal": bool(bimodal)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hw-frio", type=float, default=35.0, help="tubería de agua caliente por debajo de esto: sin agua caliente sanitaria")
    a = p.parse_args(argv)
    _, homes = dev_homes()
    tables, valleys, deltas, rads = [], [], [], []
    hist_total = np.zeros(len(HIST_EDGES) - 1)
    for h in homes:
        d = home_frame(h)
        if d.empty:
            continue
        hist_total += np.histogram(d.ch_flow_mean, bins=HIST_EDGES)[0]
        valleys.append({"homeid": h, "intervalos": len(d), **valley(d.ch_flow_mean)})
        c = counts_by_threshold(d, a.hw_frio)
        if not c.empty:
            tables.append(c.assign(homeid=h))
        on = d.ch_flow_mean >= 40
        if "ch_return_mean" in d:
            dt = (d.ch_flow_mean - d.ch_return_mean).dropna()
            deltas.append({"homeid": h, "ida_menos_retorno_on": float(dt[on.reindex(dt.index)].median()) if on.reindex(dt.index).any() else np.nan,
                           "ida_menos_retorno_off": float(dt[~on.reindex(dt.index)].median()) if (~on.reindex(dt.index)).any() else np.nan})
        if "rad_in_max" in d and d.rad_in_max.notna().any():
            r = d.dropna(subset=["rad_in_max"])
            rads.append({"homeid": h, "radiador_on_c": float(r.rad_in_max[r.ch_flow_mean >= 40].median()),
                         "radiador_off_c": float(r.rad_in_max[r.ch_flow_mean < 40].median()), "intervalos": len(r)})

    OUT.mkdir(parents=True, exist_ok=True)
    v = pd.DataFrame(valleys)
    v.to_csv(OUT / "valle_por_vivienda.csv", index=False)
    pd.DataFrame({"desde_c": HIST_EDGES[:-1], "intervalos": hist_total.astype(int)}).to_csv(OUT / "ida_histograma.csv", index=False)
    summary: dict = {"viviendas_con_ida": int(len(v)), "hw_frio_c": a.hw_frio}
    bim = v[v.get("bimodal", pd.Series(dtype=bool)).fillna(False).astype(bool)] if "bimodal" in v else v.iloc[0:0]
    summary["valle"] = {"viviendas_bimodales": int(len(bim)),
                        "mediana_c": float(bim.valle_c.median()) if len(bim) else None,
                        "p25_c": float(bim.valle_c.quantile(0.25)) if len(bim) else None,
                        "p75_c": float(bim.valle_c.quantile(0.75)) if len(bim) else None}

    if tables:
        t = pd.concat(tables, ignore_index=True)
        t.to_csv(OUT / "contingencia_por_vivienda.csv", index=False)
        g = t.groupby("umbral_c")[["on_gas", "on_sin_gas", "off_gas", "off_sin_gas"]].sum().reset_index()
        g["sensibilidad"] = g.on_gas / (g.on_gas + g.off_gas)                 # gas sin ACS → la regla dice encendida
        g["especificidad"] = g.off_sin_gas / (g.off_sin_gas + g.on_sin_gas)   # sin gas → la regla dice apagada
        g["exactitud_equilibrada"] = (g.sensibilidad + g.especificidad) / 2
        g["p_gas_si_on"] = g.on_gas / (g.on_gas + g.on_sin_gas)
        g["fraccion_on"] = (g.on_gas + g.on_sin_gas) / g[["on_gas", "on_sin_gas", "off_gas", "off_sin_gas"]].sum(axis=1)
        # Por vivienda: umbral que mejor separa en cada una (robustez frente a pocas viviendas dominantes).
        t["ba"] = (t.on_gas / (t.on_gas + t.off_gas) + t.off_sin_gas / (t.off_sin_gas + t.on_sin_gas)) / 2
        best = t.dropna(subset=["ba"]).sort_values("ba").groupby("homeid").tail(1)
        best[["homeid", "umbral_c", "ba"]].to_csv(OUT / "mejor_umbral_por_vivienda.csv", index=False)
        g.to_csv(OUT / "acuerdo_con_gas.csv", index=False)
        at = lambda x: g.loc[g.umbral_c == x].iloc[0]  # noqa: E731
        summary["gas"] = {"viviendas": int(t.homeid.nunique()), "intervalos": int(g.iloc[0][["on_gas", "on_sin_gas", "off_gas", "off_sin_gas"]].sum()),
                          "en_40c": {k: float(at(40.0)[k]) for k in ("sensibilidad", "especificidad", "exactitud_equilibrada", "p_gas_si_on", "fraccion_on")},
                          "umbral_optimo_global_c": float(g.loc[g.exactitud_equilibrada.idxmax(), "umbral_c"]),
                          "exactitud_equilibrada_optima": float(g.exactitud_equilibrada.max()),
                          "umbral_optimo_por_vivienda_mediana_c": float(best.umbral_c.median()),
                          "umbral_optimo_por_vivienda_p25_p75_c": [float(best.umbral_c.quantile(0.25)), float(best.umbral_c.quantile(0.75))]}
    if deltas:
        dd = pd.DataFrame(deltas)
        dd.to_csv(OUT / "ida_menos_retorno.csv", index=False)
        summary["ida_menos_retorno_mediana_c"] = {"on": float(dd.ida_menos_retorno_on.median()), "off": float(dd.ida_menos_retorno_off.median())}
    if rads:
        rr = pd.DataFrame(rads)
        rr.to_csv(OUT / "radiadores.csv", index=False)
        summary["radiador_entrada_mediana_c"] = {"viviendas": int(len(rr)), "on": float(rr.radiador_on_c.median()), "off": float(rr.radiador_off_c.median())}

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].bar(HIST_EDGES[:-1], hist_total, width=0.9, color=C1, align="edge")
    ax[0].axvline(40, color=INK2, linestyle="--", linewidth=1)
    if len(bim):
        ax[0].axvspan(summary["valle"]["p25_c"], summary["valle"]["p75_c"], color=C3, alpha=0.15, linewidth=0)
    ax[0].set(xlabel="ida de calefacción (°C, media 15 min)", ylabel="intervalos", title="Ida: valle por vivienda (p25–p75)")
    if tables:
        ax[1].plot(g.umbral_c, g.sensibilidad, color=C1, label="sensibilidad")
        ax[1].plot(g.umbral_c, g.especificidad, color=C2, label="especificidad")
        ax[1].plot(g.umbral_c, g.exactitud_equilibrada, color=INK2, label="equilibrada")
        ax[1].axvline(40, color=INK2, linestyle="--", linewidth=1)
        ax[1].legend(fontsize=7)
        ax[1].set(xlabel="umbral (°C)", ylabel="acuerdo con el gas", title="Regla frente a gas (sin agua caliente)", ylim=(0, 1))
    save(fig, "umbral_calefaccion")
    (OUT / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())