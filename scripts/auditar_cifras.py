"""Trazabilidad de las cifras de la memoria (Entrega 3), sin datos externos.

Recalcula de forma independiente, desde las salidas guardadas por vivienda (CSV) y los registros (JSON), cada macro
\\cf{...} que usa la memoria, y la compara con el valor impreso (redondeado). No reutiliza el código de
`experimentos/informe.py`: vuelve a calcular medias por vivienda, diferencias emparejadas, recuentos e intervalos
bootstrap (misma semilla; viviendas ordenadas por identificador). Coteja además todas las filas de los CSV de resumen
que alimentan las tablas. No lee IDEAL ni la prueba: solo resultados ya guardados.

Uso, desde la raíz del repositorio:  python -I scripts/auditar_cifras.py [salida.csv]
(por defecto escribe docs/trazabilidad_cifras.csv). Termina con código 1 si alguna cifra no coincide.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAL = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "docs" / "trazabilidad_cifras.csv"
ENT = RAIZ / "entregas" / "entrega3_final"
RES = RAIZ / "experimentos" / "resultados"
COMP = RAIZ / "experimentos" / "complementarios"
SEM = 20261021


def boot(v, rep):
    """IC del 95 % de la media por bootstrap de percentiles (mismo generador y semilla que el proyecto)."""
    v = np.asarray(v, float)
    idx = np.random.default_rng(SEM).integers(0, len(v), size=(rep, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------- macros definidas y usadas
macros = {}
for f in ("cifras.tex", "cifras_complementarias.tex"):
    for k, v in re.findall(r"cifra@(.+?)\\endcsname\{(.*)\}\s*$", (ENT / "generado" / f).read_text(encoding="utf-8"), re.M):
        macros[k] = (v, f)
usos = {}
for p in [ENT / "articulo.tex", *(ENT / "texto").glob("*.tex")]:
    texto = re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))  # sin comentarios
    for k in re.findall(r"\\(?:cf|cifra)\{([^}#]+)\}", texto):
        usos.setdefault(k, set()).add(p.name)


def valor(s):
    s = s.replace("\\,", "").replace("−", "-").replace(",", ".").replace("$", "")
    if "cdot" in s:
        m, e = re.findall(r"([-\d.{}]+)\\cdot 10\^\{(-?\d+)\}", s.replace("{.}", "."))[0]
        return float(m) * 10 ** int(e), 1
    d = len(s.split(".")[1]) if "." in s else 0
    return float(s), d


# ---------- recálculo del protocolo principal
pv = {c: pd.read_csv(RES / f"{c}_por_vivienda.csv") for c in ("validacion", "prueba", "madrid")}
calc = {}
fuente = {}
for conj, d in pv.items():
    of = d[d.semilla == SEM]
    for (sub, g, mod), x in of.groupby(["subconjunto", "grupo", "modelo"]):
        x = x.sort_values("id_home")
        k = f"{conj}-{sub}-{g}-{mod}"
        lo, hi = boot(x.mae, 2000)
        w = x.n / x.n.sum()
        calc |= {f"{k}-mae": x.mae.mean(), f"{k}-icb": lo, f"{k}-ica": hi, f"{k}-viv": len(x), f"{k}-filas": int(x.n.sum()),
                 f"{k}-sesgo": float((x.sesgo * w).sum()), f"{k}-rmse": float(np.sqrt((x.rmse ** 2 * w).sum())),
                 f"{k}-p90": x.p90.mean()}
        for s in ("mae", "icb", "ica", "viv", "filas", "sesgo", "rmse", "p90"):
            fuente[f"{k}-{s}"] = (f"experimentos/resultados/{conj}_por_vivienda.csv", "mae, n, sesgo, rmse, p90 (semilla oficial)",
                                  "media por vivienda; sesgo/RMSE ponderados por n; bootstrap 2000 réplicas, semilla 20261021, viviendas por id")
    t = of.pivot_table(index=["subconjunto", "grupo", "id_home"], columns="modelo", values="mae")
    for (sub, g), x in t.groupby(level=[0, 1]):
        for a in x.columns:
            for b in x.columns:
                if a == b:
                    continue
                ab = x[[a, b]].dropna()
                if ab.empty:
                    continue
                dd = (ab[a] - ab[b]).to_numpy()
                lo, hi = boot(dd, 2000)
                k = f"{conj}-{sub}-{g}-{a}-vs-{b}"
                rel = 100 * dd.mean() / ab[b].mean()
                calc |= {f"{k}-dif": dd.mean(), f"{k}-icb": lo, f"{k}-ica": hi, f"{k}-gana": int((dd < 0).sum()),
                         f"{k}-viv": len(dd), f"{k}-rel": rel, f"{k}-relabs": abs(rel)}
                for s in ("dif", "icb", "ica", "gana", "viv", "rel", "relabs"):
                    fuente[f"{k}-{s}"] = (f"experimentos/resultados/{conj}_por_vivienda.csv", f"mae de {a} y {b} por vivienda",
                                          "diferencia a − b por vivienda; rel = dif / MAE medio de b; gana = viviendas con a < b; bootstrap 2000")
    sem = d[d.modelo.str.startswith("mlp")].groupby(["subconjunto", "grupo", "modelo", "semilla"]).mae.mean()
    for (sub, g, mod), x in sem.groupby(level=[0, 1, 2]):
        k = f"{conj}-{sub}-{g}-{mod}-sem"
        calc |= {f"{k}-media": x.mean(), f"{k}-desv": x.std(ddof=1), f"{k}-min": x.min(), f"{k}-max": x.max()}
        for s in ("media", "desv", "min", "max"):
            fuente[f"{k}-{s}"] = (f"experimentos/resultados/{conj}_por_vivienda.csv", "mae, todas las semillas",
                                  "MAE medio por vivienda de cada semilla; media, desviación (n−1), mínimo y máximo")
for conj in ("validacion", "prueba"):
    e = pd.read_csv(RES / f"{conj}_episodios_por_vivienda.csv")
    e = e[e.semilla == SEM]
    tot = e.groupby("modelo").n.sum()
    for (ep, mod), x in e.groupby(["episodio", "modelo"]):
        k = f"{conj}-ep-{ep}-{mod}"
        calc |= {f"{k}-mae": x.mae.mean(), f"{k}-prop": 100 * x.n.sum() / tot[mod], f"{k}-viv": len(x)}
        for s in ("mae", "prop", "viv"):
            fuente[f"{k}-{s}"] = (f"experimentos/resultados/{conj}_episodios_por_vivienda.csv", "mae, n por episodio",
                                  "media por vivienda con ese episodio; proporción = filas del episodio / filas del modelo")

# ---------- registro de entrenamiento (cotejo con el registro original)
r = json.loads((RES / "entrenamiento.json").read_text(encoding="utf-8"))
for g, rg in r["grupos"].items():
    calc |= {f"ent-{g}-filas": rg["filas_ajuste"], f"ent-{g}-filaspar": rg["filas_parada"], f"ent-{g}-viv": rg["viviendas_ajuste"],
             f"ent-{g}-vivpar": rg["viviendas_parada"], f"ent-{g}-estancias": rg["estancias_ajuste"]}
    for m, rm in rg["modelos"].items():
        k = f"ent-{g}-{m}"
        if rm["tipo"] == "ridge":
            calc |= {f"{k}-alfa": rm["alfa"], f"{k}-maepar": rm["mae_parada"], f"{k}-sesgo": rm["sesgo_ajuste"]}
            continue
        red = rm["redes"]
        of = red[str(SEM)]
        maes = np.array([v["mae_parada"] for v in red.values()])
        ep = [v["epoca_guardada"] for v in red.values()]
        calc |= {f"{k}-epoca": of["epoca_guardada"], f"{k}-epocas": of["epocas"], f"{k}-maepar": of["mae_parada"],
                 f"{k}-maeaj": of["mae_ajuste"], f"{k}-sesgo": of["sesgo_ajuste"], f"{k}-param": rm["parametros"],
                 f"{k}-tasafinal": of["tasa_final"], f"{k}-semmedia": maes.mean(), f"{k}-semdesv": maes.std(ddof=1),
                 f"{k}-semmin": maes.min(), f"{k}-semmax": maes.max(), f"{k}-epocamin": min(ep), f"{k}-epocamax": max(ep),
                 f"{k}-segundos": rm["segundos"]}
calc["ent-minutos"] = r["segundos"] / 60
calc["ent-python"] = r["versiones"]["python"]
calc["ent-sklearn"] = r["versiones"]["scikit-learn"]
for k in [k for k in calc if k.startswith("ent-")]:
    fuente[k] = ("experimentos/resultados/entrenamiento.json", k.replace("ent-", "grupos/…/"), "registro del entrenamiento (cotejo)")

# ---------- comparaciones complementarias, recalculadas desde los CSV por vivienda
v = pv["validacion"]
v = v[(v.grupo == "comun") & (v.semilla == SEM) & (v.subconjunto == "todo")]
e2 = pd.read_csv(RAIZ / "modelo_mlp/resultados/metricas_por_vivienda_h4.csv")
e2 = e2[(e2.grupo == "validacion") & (e2.conjunto == "F_comun")]
m3 = v[v.modelo == "mlp"].set_index("id_home").mae.sort_index()
m2 = e2[e2.modelo == "mlp"].set_index("id_home").mae.reindex(m3.index)
dd = (m3 - m2).to_numpy()
lo, hi = boot(dd, 2000)
F = ("modelo_mlp/resultados/metricas_por_vivienda_h4.csv + experimentos/resultados/validacion_por_vivienda.csv",
     "mae por vivienda del MLP (Entrega 2) y del MLP oficial", "diferencia por vivienda; bootstrap 2000")
for k, val in {"comp-e2-mlp-mae": m2.mean(), "comp-e3-mlp-mae": m3.mean(), "comp-e2-viv": len(m2),
               "comp-e2-filas": int(e2[e2.modelo == "mlp"].n.sum()), "comp-e3-e2-dif": dd.mean(), "comp-e3-e2-icb": lo,
               "comp-e3-e2-ica": hi, "comp-e3-e2-mej": int((dd < 0).sum()), "comp-e3-e2-emp": int((dd > 0).sum()),
               "comp-e3-e2-rel": 100 * dd.mean() / m2.mean()}.items():
    calc[k] = val
    fuente[k] = F
# filas idénticas en persistencia y ridge
for mod in ("persistencia", "ridge"):
    a = v[v.modelo == mod].set_index("id_home").sort_index()
    b = e2[e2.modelo == mod].set_index("id_home").reindex(a.index)
    assert (a.n == b.n).all() and (a.mae - b.mae).abs().max() < 1e-12, mod


def seis(f, filtro=None):
    d = pd.read_csv(COMP / f)
    if filtro is not None:
        d = filtro(d)
    return d


def media_semillas(d, mod, col="modelo"):
    x = d[d[col] == mod]
    assert x.semilla.nunique() == 6, (mod, x.semilla.nunique())
    return x.groupby("id_home").mae.mean().sort_index()


ct = seis("e2_directo_20261122_235521/resultados/metricas_por_vivienda_contraste.csv")
ce = seis("e2_centrado_20261123_002313/resultados/metricas_por_vivienda_centrado.csv")
dire, inc, cen = media_semillas(ct, "directo"), media_semillas(ct, "incremental"), media_semillas(ce, "directo_centrado")
FA = ("experimentos/complementarios/e2_directo_…/metricas_por_vivienda_contraste.csv y e2_centrado_…/metricas_por_vivienda_centrado.csv",
      "mae por vivienda y semilla", "media de las 6 semillas por vivienda; diferencia; bootstrap 1000")
calc |= {"comp-obj-directo": dire.mean(), "comp-obj-centrado": cen.mean(), "comp-obj-incremental": inc.mean(),
         "comp-obj-recupera": 100 * (dire.mean() - cen.mean()) / (dire.mean() - inc.mean())}
for k, a, b in (("comp-dir-inc", dire, inc), ("comp-cen-dir", cen, dire), ("comp-cen-inc", cen, inc)):
    dd = (a - b.reindex(a.index)).to_numpy()
    lo, hi = boot(dd, 1000)
    calc |= {f"{k}-dif": dd.mean(), f"{k}-icb": lo, f"{k}-ica": hi, f"{k}-mej": int((dd < 0).sum()), f"{k}-emp": int((dd > 0).sum())}
calc["comp-obj-mu"] = json.loads((COMP / "e2_centrado_20261123_002313/resultados/evaluacion_centrado.json").read_text(encoding="utf-8"))["mu"]
for k in [k for k in calc if k.startswith(("comp-obj", "comp-dir", "comp-cen"))]:
    fuente[k] = FA
fuente["comp-obj-mu"] = ("experimentos/complementarios/e2_centrado_…/evaluacion_centrado.json", "mu", "registro del experimento (cotejo)")
ab = seis("e2_ablacion_20261123_003510/resultados/metricas_por_vivienda_ablacion.csv")
ml = ab[ab.modelo == "mlp"]
comp_ = ml[ml.variante == "completa"]
calc["comp-abl-filas"] = int(ab[ab.modelo == "persistencia"].n.sum())
for var, nom in (("sin_humedad", "hum"), ("sin_exterior", "ext"), ("sin_retardos_tin", "ret")):
    a = ml[ml.variante == var].groupby("id_home").mae.mean().sort_index()
    b = comp_.groupby("id_home").mae.mean().reindex(a.index)
    dd = (a - b).to_numpy()
    lo, hi = boot(dd, 1000)
    por_sem = (ml[ml.variante == var].groupby("semilla").mae.mean() - comp_.groupby("semilla").mae.mean())
    calc |= {f"comp-abl-{nom}-dif": dd.mean(), f"comp-abl-{nom}-icb": lo, f"comp-abl-{nom}-ica": hi,
             f"comp-abl-{nom}-mej": int((dd < 0).sum()), f"comp-abl-{nom}-emp": int((dd > 0).sum()),
             f"comp-abl-{nom}-sememp": int((por_sem > 0).sum()), f"comp-abl-{nom}-semmej": int((por_sem < 0).sum())}
for k in [k for k in calc if k.startswith("comp-abl")]:
    fuente[k] = ("experimentos/complementarios/e2_ablacion_…/metricas_por_vivienda_ablacion.csv", "mae por vivienda, variante y semilla",
                 "media de 6 semillas por vivienda; variante − completa; semillas: MAE macro por semilla; bootstrap 1000")
md = seis("diferencias_h4_20261124_002100/resultados/metricas_por_vivienda_madrid.csv")
md = md[md.tramo == "todas"]
per = md[md.modelo == "persistencia"].set_index("id_home").mae.sort_index()
r4 = md[md.modelo == "ridge_4niveles"].set_index("id_home").mae.reindex(per.index)
r3 = md[md.modelo == "ridge_3dif"].set_index("id_home").mae.reindex(per.index)
m4 = media_semillas(md, "mlp_4niveles").reindex(per.index)
m3_ = media_semillas(md, "mlp_3dif").reindex(per.index)
calc |= {"comp-mad-filas": int(md[md.modelo == "persistencia"].n.sum()), "comp-mad-viv": len(per), "comp-mad-persistencia": per.mean(),
         "comp-mad-ridge4niveles": r4.mean(), "comp-mad-ridge3dif": r3.mean(), "comp-mad-mlp4nivelesmedia6": m4.mean(),
         "comp-mad-mlp3difmedia6": m3_.mean()}
for k, a, b in (("mlp3-ridge3", m3_, r3), ("mlp3-pers", m3_, per), ("ridge3-pers", r3, per), ("mlp4-pers", m4, per), ("ridge4-pers", r4, per)):
    dd = (a - b).to_numpy()
    lo, hi = boot(dd, 1000)
    calc |= {f"comp-mad-{k}-dif": dd.mean(), f"comp-mad-{k}-icb": lo, f"comp-mad-{k}-ica": hi,
             f"comp-mad-{k}-mej": int((dd < 0).sum()), f"comp-mad-{k}-emp": int((dd > 0).sum())}
for k in [k for k in calc if k.startswith("comp-mad")]:
    fuente[k] = ("experimentos/complementarios/diferencias_h4_…/metricas_por_vivienda_madrid.csv", "mae por vivienda (tramo «todas»)",
                 "media de 6 semillas por vivienda; bootstrap 1000")
mm = pv["madrid"]
mm = mm[mm.subconjunto == "todo"]
mlp5 = mm[mm.modelo == "mlp"].groupby("id_home").mae.mean().sort_index()
pe = mm[(mm.modelo == "persistencia")].set_index("id_home").mae.reindex(mlp5.index)
ri = mm[(mm.modelo == "ridge")].set_index("id_home").mae.reindex(mlp5.index)
calc["comp-art-mad-mlp5"] = mlp5.mean()
calc["comp-mad-filas-dif"] = int(mm[mm.modelo == "persistencia"].n.sum()) - calc["comp-mad-filas"]
for k, b in (("comp-art-mad-mlp5-pers", pe), ("comp-art-mad-mlp5-ridge", ri)):
    dd = (mlp5 - b).to_numpy()
    lo, hi = boot(dd, 2000)
    calc |= {f"{k}-dif": dd.mean(), f"{k}-icb": lo, f"{k}-ica": hi, f"{k}-mej": int((dd < 0).sum()), f"{k}-emp": int((dd > 0).sum()),
             f"{k}-rel": 100 * dd.mean() / b.mean()}
    lo1, hi1 = boot(dd, 1000)
    calc[f"{k}-ic1000"] = f"[{lo1:.4f}; {hi1:.4f}]"
for k in [k for k in calc if k.startswith("comp-art-mad") or k == "comp-mad-filas-dif"]:
    fuente[k] = ("experimentos/resultados/madrid_por_vivienda.csv", "mae por vivienda de las 5 semillas del MLP",
                 "promedio de los MAE de las 5 semillas por vivienda; bootstrap 2000")
P = json.loads((COMP / "prueba_tres_diferencias/evaluacion.json").read_text(encoding="utf-8"))
pm = P["resultados"]["mae_macro"]
pc = P["resultados"]["principal"]["mlp_3dif_media6 − ridge_3dif"]
calc |= {"comp-p3-filas": P["filas"], "comp-p3-pers": pm["persistencia"], "comp-p3-ridge": pm["ridge_3dif"], "comp-p3-mlp": pm["mlp_3dif_media6"],
         "comp-p3-mlp-ridge-dif": pc["dif_media"], "comp-p3-mlp-ridge-icb": pc["ic95"][0], "comp-p3-mlp-ridge-ica": pc["ic95"][1],
         "comp-p3-mlp-ridge-mej": pc["mejora"], "comp-p3-mlp-ridge-emp": pc["empeora"]}
for k in [k for k in calc if k.startswith("comp-p3")]:
    fuente[k] = ("experimentos/complementarios/prueba_tres_diferencias/evaluacion.json", "resultados/mae_macro, principal",
                 "cotejo con el registro original (no hay CSV por vivienda)")
gb = pd.read_csv(RES / "gradient_boosting/validacion_por_vivienda.csv").set_index("id_home").sort_index()
reg = json.loads((RES / "gradient_boosting/registro.json").read_text(encoding="utf-8"))
calc |= {"comp-gb-mae": gb.mae.mean(), "comp-gb-viv": len(gb), "comp-gb-filas": int(gb.n.sum()),
         "comp-gb-filas-ajuste": reg["entrenamiento"]["filas_ajuste"], "comp-gb-viv-ajuste": reg["entrenamiento"]["viviendas_ajuste"],
         "comp-gb-inc-ajuste": reg["entrenamiento"]["mae_ajuste"], "comp-gb-inc-parada": reg["entrenamiento"]["mae_parada"]}
for b in ("persistencia", "ridge", "mlp"):
    x = v[v.modelo == b].set_index("id_home").reindex(gb.index)
    assert (x.n == gb.n).all()
    dd = (gb.mae - x.mae).to_numpy()
    lo, hi = boot(dd, 2000)
    calc |= {f"comp-gb-{b}-dif": dd.mean(), f"comp-gb-{b}-icb": lo, f"comp-gb-{b}-ica": hi, f"comp-gb-{b}-mej": int((dd < 0).sum())}
for k in [k for k in calc if k.startswith("comp-gb")]:
    fuente[k] = ("experimentos/resultados/gradient_boosting/validacion_por_vivienda.csv + validacion_por_vivienda.csv",
                 "mae por vivienda", "GB − modelo por vivienda; bootstrap 2000" if "-dif" in k or "-ic" in k or "-mej" in k else "media / registro.json")

# ---------- comparación
filas = []
for k in sorted(usos):
    impreso, fich = macros.get(k, ("(sin definir)", ""))
    if k not in calc:
        filas.append([k, impreso, "", "", "", "", "no verificable", "SIN RECÁLCULO", ";".join(sorted(usos[k]))])
        continue
    c = calc[k]
    if isinstance(c, str):
        ok = c == impreso
        cs = c
    else:
        x, dec = valor(impreso)
        tol = 0.5 * 10 ** (-dec) + 1e-9 if not k.endswith("tasafinal") else abs(c) * 0.06
        ok = abs(x - c) <= tol
        cs = f"{c:.6g}"
    f0 = fuente.get(k, ("", "", ""))
    tipo = "cotejado con el registro original" if "registro" in f0[2] or "cotejo" in f0[2] else "recalculado desde salidas"
    filas.append([k, impreso, cs, *f0, tipo, "OK" if ok else "DISCREPA", ";".join(sorted(usos[k]))])
out = pd.DataFrame(filas, columns=["macro", "impreso", "recalculado", "archivo", "campo", "metodo", "tipo", "estado", "usado_en"])
out.to_csv(SAL, index=False, encoding="utf-8")
print(out.estado.value_counts().to_string())
print(out[out.estado != "OK"].to_string())
print("Madrid, promedio de 5 semillas − persistencia, IC con 1000 réplicas:", calc["comp-art-mad-mlp5-pers-ic1000"])

# ---------- todas las filas de los CSV que alimentan las tablas
mal = 0
n = 0
for conj in ("validacion", "prueba", "madrid"):
    rs = pd.read_csv(RES / f"{conj}_resumen.csv")
    for x in rs.itertuples():
        k = f"{conj}-{x.subconjunto}-{x.grupo}-{x.modelo}"
        for col, s in (("mae", "mae"), ("mae_ic_bajo", "icb"), ("mae_ic_alto", "ica"), ("rmse_por_fila", "rmse"),
                       ("sesgo_por_fila", "sesgo"), ("p90", "p90"), ("viviendas", "viv"), ("filas", "filas")):
            n += 1
            if abs(getattr(x, col) - calc[f"{k}-{s}"]) > 1e-9:
                mal += 1
                print("resumen", k, s, getattr(x, col), calc[f"{k}-{s}"])
    cp = pd.read_csv(RES / f"{conj}_comparaciones.csv")
    for x in cp.itertuples():
        k = f"{conj}-{x.subconjunto}-{x.grupo}-{x.a}-vs-{x.b}"
        for col, s in (("dif_mae", "dif"), ("ic_bajo", "icb"), ("ic_alto", "ica"), ("gana_a", "gana"), ("viviendas", "viv")):
            n += 1
            if abs(getattr(x, col) - calc[f"{k}-{s}"]) > 1e-9:
                mal += 1
                print("comparacion", k, s, getattr(x, col), calc[f"{k}-{s}"])
        n += 1
        if abs(100 * x.dif_relativa - calc[f"{k}-rel"]) > 1e-9:
            mal += 1
    if (RES / f"{conj}_episodios.csv").exists():
        ep = pd.read_csv(RES / f"{conj}_episodios.csv")
        for x in ep.itertuples():
            k = f"{conj}-ep-{x.episodio}-{x.modelo}"
            n += 2
            mal += int(abs(x.mae - calc[f"{k}-mae"]) > 1e-9) + int(abs(100 * x.proporcion_filas - calc[f"{k}-prop"]) > 1e-9)
print(f"valores de los CSV de tablas cotejados con el recálculo: {n}, discrepancias: {mal}")
sys.exit(1 if mal or (out.estado != "OK").any() else 0)
