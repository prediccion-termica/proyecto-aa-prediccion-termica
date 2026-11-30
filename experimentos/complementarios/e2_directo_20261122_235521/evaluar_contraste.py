"""Evalúa MLP directo frente a incremental (techo 120) en las MISMAS filas de las 50 viviendas de validación.

Directo: ŷ = salida del modelo (°C). Incremental: ŷ = base_persist_c + salida (K → °C). Persistencia y Ridge
reproducido (e2_repro) como referencias fijas. Reutiliza datos.* y evaluar.metricas / evaluar.bootstrap_viviendas
(bootstrap emparejado de viviendas, 1000 réplicas, semilla del proyecto). La prueba no se lee.
Resumen conjunto: por vivienda, media de las seis diferencias (directo − incremental); luego bootstrap de viviendas.
Uso: python -I -B evaluar_contraste.py
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun as K  # noqa: E402
from comun import C  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import datos  # noqa: E402
import evaluar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
ridge = joblib.load(K.REF / "resultados" / "modelos_h4.joblib")["ridge"]
inc = {s: joblib.load(K.EPO / "resultados" / "modelos" / f"mlp_s{s}_e120.joblib") for s in K.SEMILLAS}
dirm = {s: joblib.load(K.MODELOS / f"mlp_directo_s{s}_e{K.TECHO}.joblib") for s in K.SEMILLAS}
val = datos.viviendas()["validacion"]
part = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
assert len(val) == 50 and not set(val) & set(part["homes"]["test"])

filas = []
for h in val:  # vivienda a vivienda; todas las predicciones sobre el mismo DataFrame d
    d = datos.filas_admitidas(h)
    if d.empty:
        continue
    Xv, _, base = datos.matrices(d)
    yv = d[C.OBJETIVO].to_numpy(float)
    filas.append({"id_home": h, "modelo": "persistencia", "semilla": None, **evaluar.metricas(yv, base)})
    filas.append({"id_home": h, "modelo": "ridge", "semilla": None, **evaluar.metricas(yv, base + ridge.predict(Xv))})
    for s in K.SEMILLAS:
        filas.append({"id_home": h, "modelo": "incremental", "semilla": s, **evaluar.metricas(yv, base + inc[s].predict(Xv))})
        filas.append({"id_home": h, "modelo": "directo", "semilla": s, **evaluar.metricas(yv, dirm[s].predict(Xv))})
pv = pd.DataFrame(filas)
pv.to_csv(K.AQUI / "resultados" / "metricas_por_vivienda_contraste.csv", index=False)
t_pred = time.time() - t0

# Mismas filas para todos los modelos: n idéntico por vivienda
n_por_modelo = pv.groupby("id_home").n.nunique()
assert (n_por_modelo == 1).all(), "algún modelo se evaluó con filas distintas"

# Cotejo con referencias reproducidas
ref = pd.read_csv(K.REF / "resultados" / "metricas_por_vivienda_h4.csv", float_precision="round_trip")
ref = ref[(ref.grupo == "validacion") & (ref.conjunto == "F_comun")]
ev = pd.read_csv(K.EPO / "resultados" / "metricas_por_vivienda_presupuestos.csv", float_precision="round_trip")
chk = {}
for mod in ("persistencia", "ridge"):
    a = pv[pv.modelo == mod].set_index("id_home").sort_index(); b = ref[ref.modelo == mod].set_index("id_home").sort_index()
    chk[mod] = {"n_iguales": a.n.equals(b.n), "max_dif_mae": float((a.mae - b.mae).abs().max()), "mae_macro": float(a.mae.mean())}
a = pv[pv.modelo == "incremental"].assign(semilla=lambda x: x.semilla.astype(int)).set_index(["semilla", "id_home"]).sort_index()
b = ev[(ev.modelo == "mlp") & (ev.presupuesto == 120)].assign(semilla=lambda x: x.semilla.astype(int)).set_index(["semilla", "id_home"]).sort_index()
assert a.index.equals(b.index)
chk["incremental_vs_e2_epocas"] = {"max_dif_mae": float((a.mae - b.mae).abs().max()), "n_iguales": bool((a.n.values == b.n.values).all())}
print("cotejo:", json.dumps(chk, ensure_ascii=False), flush=True)

tab = lambda mod, s=None: pv[(pv.modelo == mod) & ((pv.semilla == s) if s else True)].set_index("id_home").sort_index().mae


def contraste(dif: pd.Series) -> dict:
    v = dif.to_numpy()
    lo, hi = evaluar.bootstrap_viviendas(v)
    return {"dif_media": float(v.mean()), "ic95": [lo, hi], "viviendas_directo_mejor": int((v < 0).sum()),
            "viviendas_directo_peor": int((v > 0).sum()), "viviendas_igual": int((v == 0).sum())}


tr_d = json.loads((K.AQUI / "resultados" / "entrenamiento_directo.json").read_text(encoding="utf-8"))
tr_i = json.loads((K.EPO / "resultados" / "entrenamiento_presupuestos.json").read_text(encoding="utf-8"))
mae_r, mae_p = tab("ridge"), tab("persistencia")
por_semilla, difs = [], []
for s in K.SEMILLAS:
    md, mi = tab("directo", s), tab("incremental", s)
    d, i = tr_d["directo"][str(s)], tr_i["semillas"][str(s)]["120"]
    dif = md - mi
    difs.append(dif)
    por_semilla.append({
        "semilla": s,
        "directo": {"mejor_epoca": d["mejor_epoca"], "epocas_ejecutadas": d["epocas_ejecutadas"], "motivo_parada": d["motivo_parada"],
                    "sigue_mejorando_en_techo": d["sigue_mejorando_en_techo"], "mae_parada": d["mae_parada_modelo"],
                    "mae_macro_val": float(md.mean()), "ic95_val": list(evaluar.bootstrap_viviendas(md.to_numpy())),
                    "menos_ridge": contraste(md - mae_r), "menos_persistencia": contraste(md - mae_p)},
        "incremental": {"mejor_epoca": i["mejor_epoca"], "epocas_ejecutadas": i["epocas_ejecutadas"], "motivo_parada": i["motivo_parada"],
                        "mae_parada": i["mae_parada_modelo"], "mae_macro_val": float(mi.mean()),
                        "ic95_val": list(evaluar.bootstrap_viviendas(mi.to_numpy())), "menos_ridge": contraste(mi - mae_r)},
        "directo_menos_incremental": contraste(dif),
        "dif_mae_parada": d["mae_parada_modelo"] - i["mae_parada_modelo"]})
D = pd.concat(difs, axis=1).mean(axis=1)  # media de las seis diferencias dentro de cada vivienda
MD = pd.concat([tab("directo", s) for s in K.SEMILLAS], axis=1).mean(axis=1)
MI = pd.concat([tab("incremental", s) for s in K.SEMILLAS], axis=1).mean(axis=1)
ds = [f["directo_menos_incremental"]["dif_media"] for f in por_semilla]
conjunto = {"criterio": "por vivienda, media de las 6 diferencias directo − incremental; bootstrap emparejado de las 50 viviendas",
            "directo_menos_incremental": contraste(D),
            "dif_por_semilla": {"min": min(ds), "max": max(ds), "semillas_directo_mejor": int(sum(x < 0 for x in ds)),
                                "semillas_con_ic_que_excluye_0": int(sum(f["directo_menos_incremental"]["ic95"][0] > 0 or f["directo_menos_incremental"]["ic95"][1] < 0 for f in por_semilla))},
            "mae_macro_val_directo_media_semillas": float(MD.mean()), "mae_macro_val_incremental_media_semillas": float(MI.mean()),
            "directo_menos_ridge": contraste(MD - mae_r), "incremental_menos_ridge": contraste(MI - mae_r),
            "directo_menos_persistencia": contraste(MD - mae_p),
            "semillas_directo_en_techo_mejorando": [f["semilla"] for f in por_semilla if f["directo"]["sigue_mejorando_en_techo"]],
            "referencias": {"persistencia_mae_macro": float(mae_p.mean()), "ridge_mae_macro": float(mae_r.mean())}}
salida = {"atol": K.ATOL, "cotejo": chk, "filas_validacion": int(pv[pv.modelo == "persistencia"].n.sum()),
          "viviendas_validacion": int(pv[pv.modelo == "persistencia"].id_home.nunique()),
          "por_semilla": por_semilla, "seis_semillas": conjunto,
          "segundos": {"prediccion": round(t_pred, 1), "total": round(time.time() - t0, 1)}}
(K.AQUI / "resultados" / "evaluacion_contraste.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
pd.DataFrame({"id_home": D.index, "dif_media_6_semillas": D.values, **{f"dif_s{s}": d.values for s, d in zip(K.SEMILLAS, difs)}}).to_csv(
    K.AQUI / "resultados" / "diferencias_por_vivienda_contraste.csv", index=False)

print(f"\nvalidación: {salida['viviendas_validacion']} viviendas, {salida['filas_validacion']} filas")
print("semilla | DIRECTO época/ejec motivo parada val | INCREMENTAL época/ejec parada val | directo − incremental [IC] (dir mejor/peor)")
for f in por_semilla:
    a, b, c = f["directo"], f["incremental"], f["directo_menos_incremental"]
    print(f"{f['semilla']} | {a['mejor_epoca']}/{a['epocas_ejecutadas']} {a['motivo_parada']} {a['mae_parada']:.6f} {a['mae_macro_val']:.6f}"
          f" | {b['mejor_epoca']}/{b['epocas_ejecutadas']} {b['mae_parada']:.6f} {b['mae_macro_val']:.6f}"
          f" | {c['dif_media']:+.6f} [{c['ic95'][0]:+.5f}, {c['ic95'][1]:+.5f}] ({c['viviendas_directo_mejor']}/{c['viviendas_directo_peor']})"
          f" | directo − ridge {a['menos_ridge']['dif_media']:+.5f}")
print("\nseis semillas:", json.dumps(conjunto, ensure_ascii=False, indent=1))
print("segundos:", salida["segundos"])
