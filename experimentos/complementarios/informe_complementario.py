"""
Cifras y figura de los estudios complementarios para el artículo, leídas de resultados guardados (no reentrena nada).

Escribe en `entregas/entrega3_final/generado/`:
- `cifras_complementarias.tex`: macros \\cifra{comp-...} con las cifras que cita el texto (mismo mecanismo que `cifras.tex`);
- `figuras/desarrollo_e2.png`: predicción directa de temperatura, directa centrada e incremental, y ablaciones (panel A de la figura F08 del
  paquete, redibujado solo con lo que cuenta el artículo).

Fuentes:
- bloques A y B: `e2_directo_…`, `e2_centrado_…`, `e2_ablacion_…` (`evaluacion_*.json`, procedimiento de la Entrega 2,
  seis semillas, bootstrap de 1000 réplicas guardado en cada experimento);
- bloque C: `transferencia_madrid_…` y `diferencias_h4_…` (`evaluacion_*.json`, 1000 réplicas);
- recálculos nuevos con `experimentos.evaluacion.intervalo` (2000 réplicas, como el artículo): MLP oficial frente al de la
  Entrega 2 en las mismas filas, y Madrid con la media de las cinco semillas del MLP;
- Gradient Boosting: `experimentos/resultados/gradient_boosting/` (si se ha ejecutado `experimentos/gradient_boosting.py`);
- prueba de tres diferencias archivada: `prueba_tres_diferencias/evaluacion.json`.

Uso, desde la raíz del repositorio:  python -I experimentos/complementarios/informe_complementario.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from experimentos import configuracion as C  # noqa: E402
from experimentos import evaluacion  # noqa: E402
from experimentos.informe import COLOR, TINTA, TINTA_2, _estilo, num  # noqa: E402

AQUI = Path(__file__).resolve().parent
DIRECTO = AQUI / "e2_directo_20261122_235521" / "resultados" / "evaluacion_contraste.json"
CENTRADO = AQUI / "e2_centrado_20261123_002313" / "resultados" / "evaluacion_centrado.json"
ABLACION = AQUI / "e2_ablacion_20261123_003510" / "resultados" / "evaluacion_ablacion.json"
MADRID_4 = AQUI / "transferencia_madrid_20261123_184534" / "resultados" / "evaluacion_transferencia.json"
MADRID_3 = AQUI / "diferencias_h4_20261124_002100" / "resultados" / "evaluacion_madrid_dif.json"
PRUEBA_3 = AQUI / "prueba_tres_diferencias" / "evaluacion.json"
GB = C.RESULTADOS / "gradient_boosting"


def leer(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def contraste(c: dict, k: str, j: dict, mej: str, emp: str, d: int = 4) -> dict:
    """Añade a `c` las macros k-dif, k-icb, k-ica, k-mej, k-emp de un contraste guardado."""
    c |= {f"{k}-dif": num(j["dif_media"], d), f"{k}-icb": num(j["ic95"][0], d), f"{k}-ica": num(j["ic95"][1], d),
          f"{k}-mej": str(j[mej]), f"{k}-emp": str(j[emp])}
    return c


def pareado(c: dict, k: str, a: pd.Series, b: pd.Series, replicas: int = C.REPLICAS_BOOTSTRAP) -> dict:
    """Contraste emparejado por vivienda (a − b) con el bootstrap del artículo."""
    d = (a - b.reindex(a.index)).to_numpy()
    lo, hi = evaluacion.intervalo(d, replicas=replicas)
    c |= {f"{k}-dif": num(d.mean(), 4), f"{k}-icb": num(lo, 4), f"{k}-ica": num(hi, 4), f"{k}-mej": str(int((d < 0).sum())),
          f"{k}-emp": str(int((d > 0).sum())), f"{k}-rel": num(100 * d.mean() / b.mean(), 1)}
    return c


def cifras() -> dict[str, str]:
    c: dict[str, str] = {}
    # --- Entrega 2 frente al MLP oficial actual: mismas 50 viviendas y mismas filas
    e2 = pd.read_csv(RAIZ / "modelo_mlp" / "resultados" / "metricas_por_vivienda_h4.csv")
    e2 = e2[(e2.grupo == "validacion") & (e2.conjunto == "F_comun")].set_index(["modelo", "id_home"])
    v = pd.read_csv(C.RESULTADOS / "validacion_por_vivienda.csv")
    v = v[(v.grupo == "comun") & (v.semilla == C.SEMILLA)].set_index(["modelo", "id_home"])
    for m in ("persistencia", "ridge"):
        assert (e2.loc[m].n == v.loc[m].n.reindex(e2.loc[m].index)).all()
        assert (e2.loc[m].mae - v.loc[m].mae.reindex(e2.loc[m].index)).abs().max() <= 1e-12
    assert (e2.loc["mlp"].n == v.loc["mlp"].n.reindex(e2.loc["mlp"].index)).all()
    c |= {"comp-e2-mlp-mae": num(e2.loc["mlp"].mae.mean(), 4), "comp-e3-mlp-mae": num(v.loc["mlp"].mae.mean(), 4),
          "comp-e2-viv": str(len(e2.loc["mlp"])), "comp-e2-filas": f"{int(e2.loc['mlp'].n.sum()):,}".replace(",", r"\,")}
    pareado(c, "comp-e3-e2", v.loc["mlp"].mae, e2.loc["mlp"].mae)

    # --- A. Objetivo directo, centrado e incremental (procedimiento anterior, seis semillas)
    D, Ce, A = leer(DIRECTO), leer(CENTRADO), leer(ABLACION)
    mm = Ce["seis_semillas"]["mae_macro_medio"]
    c |= {"comp-obj-directo": num(mm["directo"], 4), "comp-obj-centrado": num(mm["centrado"], 4),
          "comp-obj-incremental": num(mm["incremental"], 4), "comp-obj-mu": num(Ce["mu"], 2),
          "comp-obj-recupera": f"{100 * (mm['directo'] - mm['centrado']) / (mm['directo'] - mm['incremental']):.0f}"}
    contraste(c, "comp-dir-inc", D["seis_semillas"]["directo_menos_incremental"], "viviendas_directo_mejor", "viviendas_directo_peor")
    contraste(c, "comp-cen-dir", Ce["seis_semillas"]["centrado_menos_directo"], "viviendas_centrado_mejor", "viviendas_centrado_peor")
    contraste(c, "comp-cen-inc", Ce["seis_semillas"]["centrado_menos_incremental"], "viviendas_centrado_mejor", "viviendas_centrado_peor")
    # --- B. Ablaciones
    c["comp-abl-filas"] = f"{A['identidad_filas']['filas']:,}".replace(",", r"\,")
    for k, nombre in (("sin_humedad", "hum"), ("sin_exterior", "ext"), ("sin_retardos_tin", "ret")):
        contraste(c, f"comp-abl-{nombre}", A["variantes"][k]["conjunto"], "viviendas_mejora", "viviendas_empeora", 5)
        c[f"comp-abl-{nombre}-sememp"] = str(A["variantes"][k]["semillas_que_empeoran"])  # de seis semillas
        c[f"comp-abl-{nombre}-semmej"] = str(6 - A["variantes"][k]["semillas_que_empeoran"])

    # --- C. Madrid: cuatro medias frente a tres diferencias
    M3 = leer(MADRID_3)["resultados"]["todas"]
    mae = M3["mae_macro"]
    c |= {"comp-mad-filas": f"{M3['filas']:,}".replace(",", r"\,"), "comp-mad-viv": str(M3["viviendas"])}
    for k in ("persistencia", "ridge_4niveles", "mlp_4niveles_media6", "ridge_3dif", "mlp_3dif_media6"):
        c[f"comp-mad-{k.replace('_', '')}"] = num(mae[k], 4)
    cc = M3["contrastes_conjuntos"]
    for k, nombre in (("mlp_3dif_media6 − ridge_3dif", "mlp3-ridge3"), ("mlp_3dif_media6 − persistencia", "mlp3-pers"),
                      ("ridge_3dif − persistencia", "ridge3-pers"), ("mlp_4niveles_media6 − persistencia", "mlp4-pers"),
                      ("ridge_4niveles − persistencia", "ridge4-pers")):
        contraste(c, f"comp-mad-{nombre}", cc[k], "mejora", "empeora")
    assert leer(MADRID_4)["cotejo_previo"]["filas"] == M3["filas"]

    # --- Madrid en el protocolo del artículo: MLP con la media de sus cinco semillas
    m = pd.read_csv(C.RESULTADOS / "madrid_por_vivienda.csv")
    m = m[m.subconjunto == "todo"]
    mlp5 = m[m.modelo == "mlp"].groupby("id_home").mae.mean()
    assert m[m.modelo == "mlp"].semilla.nunique() == 1 + C.SEMILLAS_EXTRA
    per = m[m.modelo == "persistencia"].set_index("id_home").mae
    rid = m[m.modelo == "ridge"].set_index("id_home").mae
    c["comp-art-mad-mlp5"] = num(mlp5.mean(), 4)
    c["comp-mad-filas-dif"] = str(int(m[m.modelo == "persistencia"].n.sum()) - M3["filas"])  # protocolo común − 4 medias
    pareado(c, "comp-art-mad-mlp5-pers", mlp5, per)
    pareado(c, "comp-art-mad-mlp5-ridge", mlp5, rid)

    # --- Prueba de tres diferencias archivada (otro protocolo, mismas 48 viviendas)
    P = leer(PRUEBA_3)
    pm = P["resultados"]["mae_macro"]
    c |= {"comp-p3-filas": f"{P['filas']:,}".replace(",", r"\,"), "comp-p3-pers": num(pm["persistencia"], 4),
          "comp-p3-ridge": num(pm["ridge_3dif"], 4), "comp-p3-mlp": num(pm["mlp_3dif_media6"], 4)}
    contraste(c, "comp-p3-mlp-ridge", P["resultados"]["principal"]["mlp_3dif_media6 − ridge_3dif"], "mejora", "empeora")

    # --- Gradient Boosting (solo si hay una ejecución real guardada)
    if (GB / "validacion_comparaciones.csv").exists():
        r = pd.read_csv(GB / "validacion_resumen.csv").set_index("modelo")
        d = pd.read_csv(GB / "validacion_comparaciones.csv").set_index("b")
        reg = leer(GB / "registro.json")
        assert reg["cotejo_persistencia"]["compatible"]
        c |= {"comp-gb-mae": num(r.loc["gradient_boosting", "mae"], 4), "comp-gb-viv": str(int(r.loc["gradient_boosting", "viviendas"])),
              "comp-gb-filas": f"{int(r.loc['gradient_boosting', 'filas']):,}".replace(",", r"\,"),
              "comp-gb-filas-ajuste": f"{reg['entrenamiento']['filas_ajuste']:,}".replace(",", r"\,"),
              "comp-gb-viv-ajuste": str(reg["entrenamiento"]["viviendas_ajuste"]),
              "comp-gb-inc-ajuste": num(reg["entrenamiento"]["mae_ajuste"], 3),
              "comp-gb-inc-parada": num(reg["entrenamiento"]["mae_parada"], 3)}
        for b in ("persistencia", "ridge", "mlp"):
            x = d.loc[b]
            c |= {f"comp-gb-{b}-dif": num(x.dif_mae, 4), f"comp-gb-{b}-icb": num(x.ic_bajo, 4),
                  f"comp-gb-{b}-ica": num(x.ic_alto, 4), f"comp-gb-{b}-mej": str(int(x.gana_a))}
    return c


def escribir_cifras(c: dict[str, str]) -> Path:
    ruta = C.GENERADO_TEX / "cifras_complementarias.tex"
    lineas = ["% Generado por experimentos/complementarios/informe_complementario.py. No editar a mano."]
    lineas += [rf"\expandafter\def\csname cifra@{k}\endcsname{{{v}}}" for k, v in sorted(c.items())]
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def figura_desarrollo() -> Path:
    """Diferencias emparejadas de MAE (seis semillas) del objetivo y de las ablaciones, con IC del 95 %."""
    D, Ce, A = leer(DIRECTO), leer(CENTRADO), leer(ABLACION)
    s = Ce["seis_semillas"]
    # Etiquetas: «directa» = predicción directa de temperatura, T(t+60); «centrada» = directa centrada (T(t+60) − media
    # de ajuste); «incremental» = corrector de persistencia. Las claves de los JSON son las históricas.
    filas = [("Directa − incremental", D["seis_semillas"]["directo_menos_incremental"], "viviendas_directo_mejor", "viviendas_directo_peor"),
             ("Centrada − directa", s["centrado_menos_directo"], "viviendas_centrado_mejor", "viviendas_centrado_peor"),
             ("Centrada − incremental", s["centrado_menos_incremental"], "viviendas_centrado_mejor", "viviendas_centrado_peor")]
    filas += [(f"Sin {e} − completa", A["variantes"][k]["conjunto"], "viviendas_mejora", "viviendas_empeora")
              for k, e in (("sin_humedad", "humedad"), ("sin_exterior", "exterior (2)"), ("sin_retardos_tin", "retardos interiores (3)"))]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for i, (_, j, mej, emp) in enumerate(filas):
        lo, hi = j["ic95"]
        color = COLOR["directo"] if hi < 0 else (COLOR["hibrido"] if lo > 0 else COLOR["referencia"])
        ax.errorbar(j["dif_media"], i, xerr=[[j["dif_media"] - lo], [hi - j["dif_media"]]], fmt="o", color=color,
                    ecolor=color, ms=5, elinewidth=1.6, capsize=0)
        ax.text(1.01, i, f"{'+' if j['dif_media'] > 0 else ''}{num(j['dif_media'], 4)}   {j[mej]}/{j[emp]}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=7, color=TINTA)
    ax.axhline(2.5, color=TINTA_2, lw=0.5, ls=":")
    ax.axvline(0, color=TINTA_2, lw=0.8)
    ax.set_yticks(range(len(filas)), [f[0] for f in filas], fontsize=7.5)
    ax.invert_yaxis()
    ax.text(1.01, -0.85, "dif. · mej./emp.", transform=ax.get_yaxis_transform(), fontsize=6.5, color=TINTA_2)
    ax.set_xlabel("Diferencia de MAE medio por vivienda (°C), primero − segundo; negativo favorece al primero",
                  fontsize=7.5, color=TINTA_2)
    _estilo(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    ruta = C.GENERADO_TEX / "figuras" / "desarrollo_e2.png"
    fig.savefig(ruta, dpi=220)
    plt.close(fig)
    return ruta


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams.update({"font.size": 8, "text.color": TINTA, "axes.labelcolor": TINTA})
    (C.GENERADO_TEX / "figuras").mkdir(parents=True, exist_ok=True)
    c = cifras()
    print(escribir_cifras(c), f"({len(c)} cifras)")
    print(figura_desarrollo())
    return 0


if __name__ == "__main__":
    sys.exit(main())
