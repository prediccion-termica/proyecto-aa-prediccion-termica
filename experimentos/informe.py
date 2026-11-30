"""
Figuras, tablas y cifras del artículo, generadas a partir de los CSV de `resultados/`.

Nada se copia a mano: el artículo lee `generado/cifras.tex` (macros \\cifra{...}) y las tablas `generado/*.tex`.
Si se vuelve a ejecutar un experimento, basta con regenerar el informe y recompilar.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experimentos import configuracion as C  # noqa: E402


# Etiquetas de presentación. Las claves (p. ej. «mlp_directo_P») son las históricas de los CSV y las macros y no se
# cambian; en el texto, «MLP incremental» = corrector de persistencia (aprende T(t+60) − T(t)).
NOMBRE = {
    "persistencia": "Persistencia", "fisica_previa_P": "Física por defecto (P)", "fisica_F": "Física calibrada (F)",
    "fisica_P": "Física calibrada (P)", "ridge": "Ridge", "mlp": "MLP", "mlp_directo_F": "MLP incremental (F)",
    "ridge_hibrido_F": "Ridge híbrido (F)", "mlp_hibrido_F": "MLP híbrido (F)", "mlp_directo_P": "MLP incremental (P)",
    "ridge_hibrido_P": "Ridge híbrido (P)", "mlp_hibrido_P": "MLP híbrido (P)",
}
CORTO = {"persistencia": "Persist.", "fisica_P": "Física P", "mlp_directo_P": "Increm. P", "mlp_hibrido_P": "Híbrido P",
         "fisica_F": "Física F", "mlp_hibrido_F": "Híbrido F"}
# Color por familia de modelo (la identidad la dan además la etiqueta y el marcador, nunca solo el color).
COLOR = {"referencia": "#8a8984", "fisica": "#00a888", "directo": "#257de0", "hibrido": "#f47230"}
TINTA, TINTA_2, REJILLA = "#1b1b1b", "#55544f", "#e4e3df"


def familia(modelo: str) -> str:
    if modelo.startswith("fisica"):
        return "fisica"
    if "hibrido" in modelo:
        return "hibrido"
    if modelo == "persistencia":
        return "referencia"
    return "directo"


def num(x: float, d: int = 3) -> str:
    """Número con coma decimal y signo menos tipográfico."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


def potencia(x: float) -> str:
    """6.25e-05 → $6{,}3\\cdot 10^{-5}$ (para LaTeX)."""
    m, e = f"{x:.1e}".split("e")
    return rf"${m.replace('.', '{,}')}\cdot 10^{{{int(e)}}}$"


def _leer(nombre: str) -> pd.DataFrame | None:
    ruta = C.RESULTADOS / nombre
    return pd.read_csv(ruta) if ruta.exists() else None


# ------------------------------------------------------------------------------------------------ cifras
def cifras() -> dict[str, str]:
    c: dict[str, str] = {}
    for conj in ("validacion", "prueba", "madrid"):
        r = _leer(f"{conj}_resumen.csv")
        if r is not None:
            for x in r.itertuples():
                k = f"{conj}-{x.subconjunto}-{x.grupo}-{x.modelo}"
                c |= {f"{k}-mae": num(x.mae), f"{k}-icb": num(x.mae_ic_bajo), f"{k}-ica": num(x.mae_ic_alto),
                      f"{k}-rmse": num(x.rmse_por_fila), f"{k}-sesgo": num(x.sesgo_por_fila), f"{k}-p90": num(x.p90, 2),
                      f"{k}-viv": str(x.viviendas), f"{k}-filas": f"{x.filas:,}".replace(",", "\\,")}
        d = _leer(f"{conj}_comparaciones.csv")
        if d is not None:
            for x in d.itertuples():
                k = f"{conj}-{x.subconjunto}-{x.grupo}-{x.a}-vs-{x.b}"
                c |= {f"{k}-dif": num(x.dif_mae), f"{k}-rel": num(100 * x.dif_relativa, 1),
                      f"{k}-relabs": num(abs(100 * x.dif_relativa), 1), f"{k}-icb": num(x.ic_bajo),
                      f"{k}-ica": num(x.ic_alto), f"{k}-gana": str(x.gana_a), f"{k}-viv": str(x.viviendas)}
        s = _leer(f"{conj}_semillas.csv")
        if s is not None:
            for x in s.itertuples():
                k = f"{conj}-{x.subconjunto}-{x.grupo}-{x.modelo}-sem"
                c |= {f"{k}-media": num(x.media), f"{k}-desv": num(x.desviacion, 4), f"{k}-min": num(x.minimo),
                      f"{k}-max": num(x.maximo)}
        e = _leer(f"{conj}_episodios.csv")
        if e is not None:
            for x in e.itertuples():
                k = f"{conj}-ep-{x.episodio}-{x.modelo}"
                c |= {f"{k}-mae": num(x.mae), f"{k}-prop": num(100 * x.proporcion_filas, 1), f"{k}-viv": str(x.viviendas)}
    reg = C.RESULTADOS / "entrenamiento.json"
    if reg.exists():
        r = json.loads(reg.read_text(encoding="utf-8"))
        for g, rg in r["grupos"].items():
            c |= {f"ent-{g}-filas": f"{rg['filas_ajuste']:,}".replace(",", "\\,"),
                  f"ent-{g}-filaspar": f"{rg['filas_parada']:,}".replace(",", "\\,"),
                  f"ent-{g}-viv": str(rg["viviendas_ajuste"]), f"ent-{g}-vivpar": str(rg["viviendas_parada"]),
                  f"ent-{g}-estancias": str(rg["estancias_ajuste"])}
            for m, rm in rg["modelos"].items():
                k = f"ent-{g}-{m}"
                if rm["tipo"] == "ridge":
                    c |= {f"{k}-alfa": num(rm["alfa"], 1), f"{k}-maepar": num(rm["mae_parada"], 4),
                          f"{k}-sesgo": num(rm["sesgo_ajuste"], 4)}
                    continue
                of = rm["redes"][str(C.SEMILLA)]
                maes = np.array([v["mae_parada"] for v in rm["redes"].values()])
                epocas = [v["epoca_guardada"] for v in rm["redes"].values()]
                c |= {f"{k}-epoca": str(of["epoca_guardada"]), f"{k}-epocas": str(of["epocas"]),
                      f"{k}-maepar": num(of["mae_parada"], 4), f"{k}-maeaj": num(of["mae_ajuste"], 4),
                      f"{k}-sesgo": num(of["sesgo_ajuste"], 4), f"{k}-param": str(rm["parametros"]),
                      f"{k}-tasafinal": potencia(of["tasa_final"]),
                      f"{k}-semmedia": num(maes.mean(), 4), f"{k}-semdesv": num(maes.std(ddof=1), 4),
                      f"{k}-semmin": num(maes.min(), 4), f"{k}-semmax": num(maes.max(), 4),
                      f"{k}-epocamin": str(min(epocas)), f"{k}-epocamax": str(max(epocas)),
                      f"{k}-segundos": num(rm["segundos"], 0)}
        c["ent-minutos"] = num(r["segundos"] / 60, 0)
        c["ent-python"] = r["versiones"]["python"]
        c["ent-sklearn"] = r["versiones"]["scikit-learn"]
    return c


def escribir_cifras(c: dict[str, str]) -> None:
    lineas = ["% Generado por experimentos/informe.py. No editar a mano.",
              r"\providecommand{\cifra}[1]{\ifcsname cifra@#1\endcsname\csname cifra@#1\endcsname\else\textbf{??}\fi}"]
    lineas += [rf"\expandafter\def\csname cifra@{k}\endcsname{{{v}}}" for k, v in sorted(c.items())]
    (C.GENERADO_TEX / "cifras.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ tablas
def tabla_modelos(conj: str, grupo: str, sub: str = "todo") -> str | None:
    r = _leer(f"{conj}_resumen.csv")
    if r is None:
        return None
    r = r[(r.grupo == grupo) & (r.subconjunto == sub)]
    if r.empty:
        return None
    orden = [m for m, *_ in C.MODELOS[grupo]]
    r = r.set_index("modelo").loc[[m for m in orden if m in set(r.modelo)]]
    filas = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Modelo & MAE por vivienda [IC 95\,\%] & RMSE & Sesgo & P90 \\", r"\midrule"]
    mejor = r.mae.idxmin()
    for m, x in r.iterrows():
        nombre = NOMBRE[m] if m != mejor else rf"\textbf{{{NOMBRE[m]}}}"
        filas.append(rf"{nombre} & {num(x.mae)} [{num(x.mae_ic_bajo)}; {num(x.mae_ic_alto)}] & {num(x.rmse_por_fila)}"
                     rf" & {num(x.sesgo_por_fila)} & {num(x.p90, 2)} \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas)


def tabla_comparaciones(conj: str, grupo: str, sub: str = "todo") -> str | None:
    d = _leer(f"{conj}_comparaciones.csv")
    if d is None:
        return None
    d = d[(d.grupo == grupo) & (d.subconjunto == sub)]
    if d.empty:
        return None
    filas = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Comparación ($a - b$) & Diferencia de MAE [IC 95\,\%] & Relativa & $a$ mejor en \\", r"\midrule"]
    for x in d.itertuples():
        marca = r"$^{*}$" if x.ic_alto < 0 or x.ic_bajo > 0 else ""
        filas.append(rf"{NOMBRE[x.a]} $-$ {NOMBRE[x.b]} & {num(x.dif_mae)} [{num(x.ic_bajo)}; {num(x.ic_alto)}]{marca}"
                     rf" & {num(100 * x.dif_relativa, 1)}\,\% & {x.gana_a} de {x.viviendas} \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas)


def tabla_madrid() -> str | None:
    r = _leer("madrid_resumen.csv")
    if r is None:
        return None
    nombres = {"todo": "Todo el periodo", "calefaccion": "Calefacción", "confinamiento": "Confinamiento",
               "resto": "Resto"}
    filas = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Periodo & Viviendas & Persistencia & Ridge & MLP \\", r"\midrule"]
    for sub in ("todo", "calefaccion", "confinamiento", "resto"):
        x = r[r.subconjunto == sub].set_index("modelo")
        if x.empty:
            continue
        celdas = [f"{num(x.loc[m, 'mae'])} [{num(x.loc[m, 'mae_ic_bajo'])}; {num(x.loc[m, 'mae_ic_alto'])}]"
                  for m in ("persistencia", "ridge", "mlp")]
        filas.append(rf"{nombres[sub]} & {int(x.viviendas.iloc[0])} & " + " & ".join(celdas) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas)


def tabla_episodios(conj: str) -> str | None:
    e = _leer(f"{conj}_episodios.csv")
    if e is None:
        return None
    mods = ["persistencia", "fisica_P", "mlp_directo_P", "mlp_hibrido_P", "fisica_F", "mlp_hibrido_F"]
    nombres = {"apagada": "Apagada", "encendida": "Encendida", "cambio": "Con cambio"}
    filas = [r"\begin{tabular}{l" + "c" * (len(mods) + 1) + "}", r"\toprule",
             "Calefacción & \\% filas & " + " & ".join(CORTO[m] for m in mods) + r" \\", r"\midrule"]
    for ep in C.EPISODIOS:
        x = e[e.episodio == ep].set_index("modelo")
        if x.empty:
            continue
        filas.append(rf"{nombres[ep]} & {num(100 * x.proporcion_filas.iloc[0], 1)} & "
                     + " & ".join(num(x.loc[m, "mae"]) if m in x.index else "--" for m in mods) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas)


def escribir_tablas() -> None:
    for conj in ("validacion", "prueba"):
        for grupo in C.POBLACIONES:
            for nombre, f in (("modelos", tabla_modelos), ("comparaciones", tabla_comparaciones)):
                t = f(conj, grupo)
                if t:
                    (C.GENERADO_TEX / f"tabla_{nombre}_{grupo}_{conj}.tex").write_text(t + "\n", encoding="utf-8")
        t = tabla_episodios(conj)
        if t:
            (C.GENERADO_TEX / f"tabla_episodios_{conj}.tex").write_text(t + "\n", encoding="utf-8")
    t = tabla_madrid()
    if t:
        (C.GENERADO_TEX / "tabla_madrid.tex").write_text(t + "\n", encoding="utf-8")
    t = tabla_comparaciones("madrid", "comun")
    if t:
        (C.GENERADO_TEX / "tabla_comparaciones_madrid.tex").write_text(t + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ figuras
def _estilo(ax) -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TINTA_2)
    ax.tick_params(colors=TINTA_2, labelsize=8)
    ax.grid(color=REJILLA, lw=0.6)
    ax.set_axisbelow(True)


def fig_convergencia() -> None:
    r = json.loads((C.RESULTADOS / "entrenamiento.json").read_text(encoding="utf-8"))
    paneles = [("comun", "mlp", "MLP (grupo común)"), ("fisica", "mlp_hibrido_F", "MLP híbrido (F)"),
               ("fisica", "mlp_hibrido_P", "MLP híbrido (P)")]
    fig, ejes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (g, m, titulo) in zip(ejes, paneles):
        redes = r["grupos"][g]["modelos"][m]["redes"]
        for s, red in redes.items():
            h = pd.DataFrame(red["historial"])
            oficial = int(s) == C.SEMILLA
            ax.plot(h.epoca, h.mae_parada, color=COLOR["hibrido" if "hibrido" in m else "directo"],
                    lw=1.6 if oficial else 0.7, alpha=1 if oficial else 0.45, zorder=3 if oficial else 2)
            if oficial:
                cambios = h.epoca[h.tasa.diff() < 0]
                for e in cambios:
                    ax.axvline(e, color=TINTA_2, lw=0.5, ls=":")
                ax.plot(red["epoca_guardada"], h.mae_parada[h.epoca == red["epoca_guardada"]].iloc[0], "o",
                        color=TINTA, ms=4, zorder=4)
        ax.set_title(titulo, fontsize=9, color=TINTA)
        ax.set_xlabel("época", fontsize=8, color=TINTA_2)
        _estilo(ax)
    ejes[0].set_ylabel("MAE en parada (K)", fontsize=8, color=TINTA_2)
    fig.tight_layout()
    fig.savefig(C.GENERADO_TEX / "figuras" / "convergencia.png", dpi=220)
    plt.close(fig)


def fig_modelos(conj: str) -> None:
    r = _leer(f"{conj}_resumen.csv")
    r = r[(r.grupo == "fisica") & (r.subconjunto == "todo")]
    # La física por defecto (error > 1 °C) aplastaría la escala: se omite aquí y se da en la tabla.
    orden = [m for m, *_ in C.MODELOS["fisica"] if m in set(r.modelo) and m != "fisica_previa_P"]
    r = r.set_index("modelo").loc[orden]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (m, x) in enumerate(r.iterrows()):
        f = familia(m)
        ax.errorbar(x.mae, i, xerr=[[x.mae - x.mae_ic_bajo], [x.mae_ic_alto - x.mae]], fmt="o" if "_F" in m else "s",
                    color=COLOR[f], ecolor=COLOR[f], ms=6, elinewidth=1.4, capsize=0)
        ax.text(x.mae_ic_alto + 0.004, i, num(x.mae), va="center", fontsize=7.5, color=TINTA_2)
    ax.set_yticks(range(len(r)), [NOMBRE[m] for m in r.index], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("MAE medio por vivienda (°C) e IC del 95 %", fontsize=8, color=TINTA_2)
    _estilo(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(C.GENERADO_TEX / "figuras" / f"modelos_{conj}.png", dpi=220)
    plt.close(fig)


def fig_viviendas(conj: str) -> None:
    pv = _leer(f"{conj}_por_vivienda.csv")
    pv = pv[(pv.grupo == "fisica") & (pv.semilla == C.SEMILLA)].pivot(index="id_home", columns="modelo", values="mae")
    fig, ejes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharex=True, sharey=True)
    lim = [0, float(pv[["fisica_F", "fisica_P", "mlp_hibrido_F", "mlp_hibrido_P"]].max().max()) * 1.05]
    for ax, esc in zip(ejes, ("F", "P")):
        ax.plot(lim, lim, color=TINTA_2, lw=0.8)
        fis, hib = pv[f"fisica_{esc}"], pv[f"mlp_hibrido_{esc}"]
        ax.scatter(fis, hib, s=22, marker="o", color=COLOR["hibrido"], edgecolor="white", lw=0.6)
        ax.set_title(f"Escenario {esc}: híbrido mejor en {int((hib < fis).sum())} de {len(fis)}", fontsize=8.5, color=TINTA)
        ax.set(xlim=lim, ylim=lim, aspect="equal")
        ax.set_xlabel(f"MAE de la física calibrada (°C)", fontsize=8, color=TINTA_2)
        _estilo(ax)
    ejes[0].set_ylabel("MAE del MLP híbrido (°C)", fontsize=8, color=TINTA_2)
    fig.tight_layout()
    fig.savefig(C.GENERADO_TEX / "figuras" / f"viviendas_{conj}.png", dpi=220)
    plt.close(fig)


def fig_episodios(conj: str) -> None:
    e = _leer(f"{conj}_episodios.csv")
    mods = ["persistencia", "fisica_P", "mlp_directo_P", "mlp_hibrido_P"]
    eps = [x for x in C.EPISODIOS if x in set(e.episodio)]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ancho = 0.8 / len(mods)
    for j, m in enumerate(mods):
        x = e[e.modelo == m].set_index("episodio").reindex(eps)
        pos = np.arange(len(eps)) + (j - (len(mods) - 1) / 2) * ancho
        ax.bar(pos, x.mae, width=ancho - 0.03, color=COLOR[familia(m)], alpha=0.55 if m == "persistencia" else 1,
               label=NOMBRE[m], hatch="///" if m == "mlp_directo_P" else None, edgecolor="white", lw=0.5)
    ax.set_xticks(range(len(eps)), [{"apagada": "Apagada", "encendida": "Encendida", "cambio": "Cambia en la hora"}[x]
                                    for x in eps], fontsize=8)
    ax.set_ylabel("MAE medio por vivienda (°C)", fontsize=8, color=TINTA_2)
    _estilo(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(C.GENERADO_TEX / "figuras" / f"episodios_{conj}.png", dpi=220)
    plt.close(fig)


def fig_madrid() -> None:
    pv = _leer("madrid_por_vivienda.csv")
    pv = pv[(pv.subconjunto == "todo") & (pv.semilla == C.SEMILLA)]
    t = pv.pivot(index="vivienda", columns="modelo", values="mae")
    zona = pv.drop_duplicates("vivienda").set_index("vivienda").zona
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    lim = [0, float(t.max().max()) * 1.05]
    ax.plot(lim, lim, color=TINTA_2, lw=0.8)
    for z, marca in zip(sorted(zona.unique()), "o^sDv"):
        k = zona.reindex(t.index) == z
        ax.scatter(t.persistencia[k], t.mlp[k], s=24, marker=marca, color=COLOR["directo"], edgecolor="white", lw=0.6,
                   label={"UHI": "Isla de calor", "UP": "Periferia"}.get(z, z))
    ax.set(xlim=lim, ylim=lim, aspect="equal")
    ax.set_xlabel("MAE de la persistencia (°C)", fontsize=8, color=TINTA_2)
    ax.set_ylabel("MAE del MLP (°C)", fontsize=8, color=TINTA_2)
    ax.legend(frameon=False, fontsize=7.5)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(C.GENERADO_TEX / "figuras" / "madrid.png", dpi=220)
    plt.close(fig)


def generar() -> None:
    (C.GENERADO_TEX / "figuras").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "text.color": TINTA, "axes.labelcolor": TINTA})
    escribir_cifras(cifras())
    escribir_tablas()
    if (C.RESULTADOS / "entrenamiento.json").exists():
        fig_convergencia()
    for conj in ("validacion", "prueba"):
        if (C.RESULTADOS / f"{conj}_resumen.csv").exists():
            fig_modelos(conj)
            fig_viviendas(conj)
            fig_episodios(conj)
    if (C.RESULTADOS / "madrid_resumen.csv").exists():
        fig_madrid()
    print(f"Informe generado en {C.GENERADO_TEX}")
