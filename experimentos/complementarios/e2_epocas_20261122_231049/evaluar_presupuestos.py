"""Tarea 2: evalúa los presupuestos de 60 y 120 épocas en las MISMAS filas de las 50 viviendas de validación.

Reutiliza datos.viviendas, datos.filas_admitidas, datos.matrices, evaluar.metricas y evaluar.bootstrap_viviendas
(bootstrap emparejado de VIVIENDAS, 1000 réplicas, semilla del proyecto). Ridge y persistencia: referencias fijas
(ridge reproducido en e2_repro_20261122_203207). La prueba no se lee.
Uso: python -I -B evaluar_presupuestos.py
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
mlps = {(s, e): joblib.load(K.MODELOS / f"mlp_s{s}_e{e}.joblib") for s in K.SEMILLAS for e in K.PRESUPUESTOS}
val = datos.viviendas()["validacion"]
part = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
assert not set(val) & set(part["homes"]["test"]) and len(val) == 50

filas = []
for h in val:  # vivienda a vivienda
    d = datos.filas_admitidas(h)
    if d.empty:
        continue
    Xv, _, base = datos.matrices(d)
    yv = d[C.OBJETIVO].to_numpy(float)
    filas.append({"id_home": h, "modelo": "persistencia", "semilla": None, "presupuesto": None, **evaluar.metricas(yv, base)})
    filas.append({"id_home": h, "modelo": "ridge", "semilla": None, "presupuesto": None, **evaluar.metricas(yv, base + ridge.predict(Xv))})
    for (s, e), mod in mlps.items():
        filas.append({"id_home": h, "modelo": "mlp", "semilla": s, "presupuesto": e, **evaluar.metricas(yv, base + mod.predict(Xv))})
pv = pd.DataFrame(filas)
pv.to_csv(K.AQUI / "resultados" / "metricas_por_vivienda_presupuestos.csv", index=False)
t_pred = time.time() - t0

# Comprobaciones con la reproducción de referencia
ref = pd.read_csv(K.REF / "resultados" / "metricas_por_vivienda_h4.csv", float_precision="round_trip")
ref = ref[(ref.grupo == "validacion") & (ref.conjunto == "F_comun")]
chk = {}
for mod, sel in (("persistencia", pv.modelo == "persistencia"), ("ridge", pv.modelo == "ridge"),
                 ("mlp", (pv.modelo == "mlp") & (pv.semilla == C.SEMILLA) & (pv.presupuesto == 60))):
    a = pv[sel].set_index("id_home").sort_index()
    b = ref[ref.modelo == mod].set_index("id_home").sort_index()
    chk[mod] = {"viviendas": len(a), "filas": int(a.n.sum()), "n_iguales": a.n.equals(b.n),
                "max_dif_mae": float((a.mae - b.mae).abs().max()), "mae_macro": float(a.mae.mean())}
print("cotejo con e2_repro (validación):", json.dumps(chk, ensure_ascii=False))


def tabla(modelo, semilla=None, presupuesto=None):
    x = pv[(pv.modelo == modelo) & ((pv.semilla == semilla) if semilla else True) & ((pv.presupuesto == presupuesto) if presupuesto else True)]
    return x.set_index("id_home").sort_index().mae


def resumen_dif(d):
    d = d.to_numpy() if hasattr(d, "to_numpy") else d
    lo, hi = evaluar.bootstrap_viviendas(d)
    return {"dif_media": float(d.mean()), "ic95": [lo, hi], "viviendas_mejora": int((d < 0).sum()),
            "viviendas_empeora": int((d > 0).sum()), "viviendas_igual": int((d == 0).sum())}


tr = json.loads((K.AQUI / "resultados" / "entrenamiento_presupuestos.json").read_text(encoding="utf-8"))
mae_r, mae_p = tabla("ridge"), tabla("persistencia")
por_semilla = []
for s in K.SEMILLAS:
    m60, m120 = tabla("mlp", s, 60), tabla("mlp", s, 120)
    t = tr["semillas"][str(s)]
    fila = {"semilla": s, "comparten_resultado": t["comparten_resultado"]}
    for e, m in ((60, m60), (120, m120)):
        lo, hi = evaluar.bootstrap_viviendas(m.to_numpy())
        fila[f"e{e}"] = {"mejor_epoca": t[str(e)]["mejor_epoca"], "epocas_ejecutadas": t[str(e)]["epocas_ejecutadas"],
                         "motivo_parada": t[str(e)]["motivo_parada"], "mae_parada": t[str(e)]["mae_parada_modelo"],
                         "mae_macro_val": float(m.mean()), "ic95_val": [lo, hi], "mlp_menos_ridge": resumen_dif(m - mae_r)}
    fila["dif_120_menos_60"] = resumen_dif(m120 - m60)
    fila["dif_parada_120_menos_60"] = t["120"]["mae_parada_modelo"] - t["60"]["mae_parada_modelo"]
    por_semilla.append(fila)

# Resumen de las seis semillas sin elegir ganadora: por vivienda, media de las 6 semillas; la unidad sigue siendo la vivienda
M60 = pd.concat([tabla("mlp", s, 60) for s in K.SEMILLAS], axis=1).mean(axis=1)
M120 = pd.concat([tabla("mlp", s, 120) for s in K.SEMILLAS], axis=1).mean(axis=1)
difs_semilla = [f["dif_120_menos_60"]["dif_media"] for f in por_semilla]
conjunto = {"criterio": "media por vivienda de las 6 semillas; bootstrap emparejado de las 50 viviendas",
            "mae_macro_val_60": float(M60.mean()), "mae_macro_val_120": float(M120.mean()),
            "dif_120_menos_60": resumen_dif(M120 - M60),
            "dif_por_semilla": {"min": min(difs_semilla), "max": max(difs_semilla), "media": float(np.mean(difs_semilla)),
                                "semillas_negativas": int(sum(d < 0 for d in difs_semilla)), "semillas_cero": int(sum(d == 0 for d in difs_semilla))},
            "mae_parada_media_60": float(np.mean([f["e60"]["mae_parada"] for f in por_semilla])),
            "mae_parada_media_120": float(np.mean([f["e120"]["mae_parada"] for f in por_semilla])),
            "mlp60_menos_ridge": resumen_dif(M60 - mae_r), "mlp120_menos_ridge": resumen_dif(M120 - mae_r),
            "referencias": {"ridge_mae_macro": float(mae_r.mean()), "persistencia_mae_macro": float(mae_p.mean())}}
salida = {"atol": K.ATOL, "cotejo_validacion": chk, "por_semilla": por_semilla, "seis_semillas": conjunto,
          "filas_validacion": int(pv[pv.modelo == "persistencia"].n.sum()), "segundos": {"prediccion": round(t_pred, 1), "total": round(time.time() - t0, 1)}}
(K.AQUI / "resultados" / "evaluacion_presupuestos.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

print("\nsemilla | e60: época/ejec motivo parada val | e120: época/ejec motivo parada val | Δval(120−60) IC [mejora/empeora/igual]")
for f in por_semilla:
    a, b, d = f["e60"], f["e120"], f["dif_120_menos_60"]
    print(f"{f['semilla']} | {a['mejor_epoca']}/{a['epocas_ejecutadas']} {a['motivo_parada']} {a['mae_parada']:.6f} {a['mae_macro_val']:.6f}"
          f" | {b['mejor_epoca']}/{b['epocas_ejecutadas']} {b['motivo_parada']} {b['mae_parada']:.6f} {b['mae_macro_val']:.6f}"
          f" | {d['dif_media']:+.6f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] [{d['viviendas_mejora']}/{d['viviendas_empeora']}/{d['viviendas_igual']}]"
          f" | Δparada {f['dif_parada_120_menos_60']:+.6f}")
print("\nseis semillas:", json.dumps(conjunto, ensure_ascii=False, indent=1))
print("segundos:", salida["segundos"])
