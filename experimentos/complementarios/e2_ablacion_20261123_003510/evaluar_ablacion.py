"""Ablación de entradas: evaluación en validación (50 viviendas) con EXACTAMENTE las filas de la referencia.

Por vivienda se lee una sola vez datos.filas_admitidas (filtros de las 12 entradas) y TODOS los modelos predicen
sobre esa misma matriz (cada variante toma sus columnas de X completa). Diferencia variante − referencia completa:
positiva = quitar el bloque empeora. Resumen conjunto: media de las seis diferencias dentro de cada vivienda y
bootstrap emparejado de viviendas (evaluar.bootstrap_viviendas). La prueba no se lee.
Uso: python -I -B evaluar_ablacion.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
sys.path.insert(0, str(AQUI.parent / "e2_directo_20261122_235521"))
import comun as K  # noqa: E402
from comun import C  # noqa: E402

C.RESULTADOS = AQUI / "resultados"
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

import datos  # noqa: E402
import evaluar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = AQUI / "resultados"
t0 = time.time()
tr = json.loads((OUT / "entrenamiento_ablacion.json").read_text(encoding="utf-8"))
VAR = tr["columnas_por_variante"]
ref = {s: joblib.load(K.EPO / "resultados" / "modelos" / f"mlp_s{s}_e120.joblib") for s in K.SEMILLAS}
abl = {(v, s): joblib.load(OUT / "modelos" / f"mlp_{v}_s{s}_e120.joblib") for v in VAR for s in K.SEMILLAS}
for (v, s), a in abl.items():
    assert a["columnas"] == VAR[v] and a["modelo"].named_steps["mlp"].n_features_in_ == len(VAR[v])
idx = {v: tr["variantes"][v]["indices"] for v in VAR}
val = datos.viviendas()["validacion"]
part = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
assert len(val) == 50 and not set(val) & set(part["homes"]["test"])

filas, conteos = [], []
for h in val:
    d = datos.filas_admitidas(h)  # filtros de la referencia (C.REQUERIDAS con las 12 entradas)
    X, _, base = datos.matrices(d)
    yv = d[C.OBJETIVO].to_numpy(float)
    conteos.append({"id_home": h, "n": len(d), "sha_claves": hashlib.sha256(d[["id_room", "id_ref_utc"]].to_numpy().tobytes()).hexdigest()})
    filas.append({"id_home": h, "modelo": "persistencia", "variante": None, "semilla": None, **evaluar.metricas(yv, base)})
    for s in K.SEMILLAS:
        filas.append({"id_home": h, "modelo": "mlp", "variante": "completa", "semilla": s, **evaluar.metricas(yv, base + ref[s].predict(X))})
        for v in VAR:
            filas.append({"id_home": h, "modelo": "mlp", "variante": v, "semilla": s,
                          **evaluar.metricas(yv, base + abl[(v, s)]["modelo"].predict(X[:, idx[v]]))})
pv = pd.DataFrame(filas)
pv.to_csv(OUT / "metricas_por_vivienda_ablacion.csv", index=False)
cn = pd.DataFrame(conteos)
cn.to_csv(OUT / "conteos_validacion_por_vivienda.csv", index=False)

# Identidad de filas: n por vivienda igual para todos los modelos y para la referencia de e2_epocas; MAE de la referencia idéntico
assert (pv.groupby("id_home").n.nunique() == 1).all()
ep = pd.read_csv(K.EPO / "resultados" / "metricas_por_vivienda_presupuestos.csv", float_precision="round_trip")
ep = ep[(ep.modelo == "mlp") & (ep.presupuesto == 120)].assign(semilla=lambda x: x.semilla.astype(int)).set_index(["semilla", "id_home"]).sort_index()
rc = pv[pv.variante == "completa"].assign(semilla=lambda x: x.semilla.astype(int)).set_index(["semilla", "id_home"]).sort_index()
ident = {"viviendas": int(cn.id_home.nunique()), "filas": int(cn.n.sum()), "n_igual_en_todos_los_modelos": True,
         "n_igual_e2_epocas": bool((rc.n.values == ep.n.values).all()) and rc.index.equals(ep.index),
         "max_dif_mae_referencia_vs_e2_epocas": float((rc.mae - ep.mae).abs().max())}
print("identidad de filas:", ident, flush=True)
assert ident["filas"] == 2238527 and ident["viviendas"] == 50 and ident["n_igual_e2_epocas"] and ident["max_dif_mae_referencia_vs_e2_epocas"] <= K.ATOL

tab = lambda v, s: pv[(pv.variante == v) & (pv.semilla == s)].set_index("id_home").sort_index().mae


def contraste(x):
    lo, hi = evaluar.bootstrap_viviendas(x.to_numpy())
    return {"dif_media": float(x.mean()), "ic95": [lo, hi], "viviendas_empeora": int((x > 0).sum()),
            "viviendas_mejora": int((x < 0).sum()), "viviendas_igual": int((x == 0).sum())}


res, difs_csv = {}, {}
for v in VAR:
    por_s, ds = [], []
    for s in K.SEMILLAS:
        a, b = tab(v, s), tab("completa", s)
        ds.append(a - b)
        t = tr["variantes"][v]["semillas"][str(s)]
        por_s.append({"semilla": s, "mejor_epoca": t["mejor_epoca"], "epocas_ejecutadas": t["epocas_ejecutadas"],
                      "motivo_parada": t["motivo_parada"], "sigue_mejorando_en_techo": t["sigue_mejorando_en_techo"],
                      "mae_parada": t["mae_parada"], "mae_macro_variante": float(a.mean()), "mae_macro_completa": float(b.mean()),
                      "variante_menos_completa": contraste(a - b)})
    D = pd.concat(ds, axis=1).mean(axis=1)
    difs_csv[v] = D
    for s, dd in zip(K.SEMILLAS, ds):
        difs_csv[f"{v}_s{s}"] = dd
    res[v] = {"quitadas": tr["quitadas"][v], "columnas": VAR[v], "por_semilla": por_s, "conjunto": contraste(D),
              "mae_macro_medio_variante": float(pd.concat([tab(v, s) for s in K.SEMILLAS], axis=1).mean(axis=1).mean()),
              "semillas_que_empeoran": int(sum(f["variante_menos_completa"]["dif_media"] > 0 for f in por_s)),
              "corridas_en_techo_mejorando": [f["semilla"] for f in por_s if f["sigue_mejorando_en_techo"]],
              "corridas_que_llegan_a_120": [f["semilla"] for f in por_s if f["epocas_ejecutadas"] == K.TECHO]}
completa_media = float(pd.concat([tab("completa", s) for s in K.SEMILLAS], axis=1).mean(axis=1).mean())
pd.DataFrame(difs_csv).rename_axis("id_home").reset_index().to_csv(OUT / "diferencias_por_vivienda_ablacion.csv", index=False)
salida = {"identidad_filas": ident, "mae_macro_medio_completa": completa_media,
          "persistencia_mae_macro": float(pv[pv.modelo == "persistencia"].mae.mean()), "variantes": res,
          "segundos": round(time.time() - t0, 1)}
(OUT / "evaluacion_ablacion.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

print(f"\nreferencia completa: MAE macro medio de las 6 semillas {completa_media:.6f}")
for v, r in res.items():
    c = r["conjunto"]
    print(f"\n== {v} (quita {r['quitadas']}): MAE medio {r['mae_macro_medio_variante']:.6f} | conjunto {c['dif_media']:+.6f} "
          f"[{c['ic95'][0]:+.5f}, {c['ic95'][1]:+.5f}] empeora {c['viviendas_empeora']} / mejora {c['viviendas_mejora']} "
          f"| semillas que empeoran {r['semillas_que_empeoran']}/6 | llegan a 120: {r['corridas_que_llegan_a_120']}")
    for f in r["por_semilla"]:
        x = f["variante_menos_completa"]
        print(f"   {f['semilla']}: época {f['mejor_epoca']}/{f['epocas_ejecutadas']} ({f['motivo_parada']}) parada {f['mae_parada']:.6f} "
              f"| val {f['mae_macro_variante']:.6f} vs {f['mae_macro_completa']:.6f} | {x['dif_media']:+.6f} "
              f"[{x['ic95'][0]:+.5f}, {x['ic95'][1]:+.5f}] empeora {x['viviendas_empeora']} / mejora {x['viviendas_mejora']}")
print("\nsegundos:", salida["segundos"])
