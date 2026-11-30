"""Evaluación externa exploratoria IDEAL → Madrid (h = 4, 60 min) bajo el contrato PROVISIONAL de Madrid.

Solo lectura: Parquet horario de madrid_contrato_20261123_175456 y modelos ya entrenados de medias_h4_20261123_163331.
Nada se reentrena, recalibra ni selecciona con Madrid. Persistencia = tmean_t0_c; Ridge/MLP = tmean_t0_c + Δ̂ (escaladores
guardados). Métricas con evaluar.metricas; IC con evaluar.bootstrap_viviendas (1000 remuestreos de viviendas, semilla 20261021).
Uso: python -I -B evaluar_transferencia.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
TRABAJO = Path(__import__("os").environ.get("COMP_TRABAJO", AQUI.parent))  # experimentos no incluidos (ver README)
sys.path.insert(0, str(AQUI.parent / "e2_directo_20261122_235521"))
import comun as K  # noqa: E402,F401  (rutas de modelo_mlp; no modifica nada)
from comun import C  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = AQUI / "resultados"
MAD = TRABAJO / "madrid_contrato_20261123_175456" / "resultados"
MED = TRABAJO / "medias_h4_20261123_163331" / "resultados"
PARQUET = MAD / "madrid_medias_h4_horario.parquet"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
t0 = time.time()
assert C.REPLICAS_BOOTSTRAP == 1000 and C.SEMILLA == 20261021

# --- 1. Cotejo de huellas y contrato antes de predecir
man = json.loads((MAD / "madrid_contrato.json").read_text(encoding="utf-8"))
prep = json.loads((MAD / "preparacion_resumen.json").read_text(encoding="utf-8"))
contrato = json.loads((MED / "contrato_columnas.json").read_text(encoding="utf-8"))
ENTRADAS = [e["columna"] for e in sorted(contrato["entradas_en_orden"], key=lambda e: e["pos"])]
assert ENTRADAS == ["tmean_t0_c", "tmean_lag1_c", "tmean_lag2_c", "tmean_lag4_c"]
NIVEL = contrato["objetivo_para_evaluar"]["columna"]
cot = {"parquet_sha256": sha(PARQUET), "parquet_sha256_manifiesto": man["archivos"]["principal"]["sha256_parquet"],
       "contrato_sha256": sha(MED / "contrato_columnas.json"), "contrato_sha256_manifiesto": man["contrato_seguido"]["sha256"]}
d = pd.read_parquet(PARQUET)
claves = ["id_home", "id_room", "id_ref_utc"]
huella = hashlib.sha256(d[claves].assign(id_home=d.id_home.str[1:].astype(np.int64)).drop(columns="id_room").to_numpy(np.int64).tobytes()).hexdigest()
cot.update({"huella_claves": huella, "huella_claves_manifiesto": man["archivos"]["principal"]["huella_claves"], "filas": len(d),
            "viviendas": int(d.id_home.nunique()), "claves_unicas": bool(not d.duplicated(claves).any()),
            "orden_columnas_entradas": list(d.columns[3:7]), "todas_ref_horaria": bool(d.ref_horaria.all())})
assert cot["parquet_sha256"] == cot["parquet_sha256_manifiesto"] and cot["contrato_sha256"] == cot["contrato_sha256_manifiesto"]
assert huella == cot["huella_claves_manifiesto"] and len(d) == 182426 and cot["viviendas"] == 20 and cot["claves_unicas"]
assert cot["orden_columnas_entradas"] == ENTRADAS and cot["todas_ref_horaria"]
for n, dk in {"t0": 0, "lag1": -1, "lag2": -2, "lag4": -4, "t4": 4}.items():
    assert ((d[f"marca_{n}_utc_s"] - d.id_ref_utc) == dk * 900).all()
assert np.allclose(d.dtmean_h4_k, d[NIVEL] - d.tmean_t0_c, atol=1e-12, rtol=0)

nombres = {"ridge": "ridge_medias_h4.joblib", **{f"mlp_{s}": f"mlp_medias_s{s}_e120.joblib" for s in K.SEMILLAS}}
mods, cot["modelos"] = {}, {}
for clave, f in nombres.items():
    p = MED / "modelos" / f
    h = sha(p)
    esperado = prep["modelos_sin_modificar"][f]["sha256_antes"]
    m = joblib.load(p)
    assert h == esperado and m["entradas"] == ENTRADAS and m["modelo"].n_features_in_ == 4
    esc = m["modelo"][0]
    assert esc.mean_.tolist() == prep["compatibilidad_modelos_ideal"][f]["escalador_media"]
    cot["modelos"][f] = {"sha256": h, "coincide_manifiesto": True, "escalador_media": esc.mean_.tolist(), "escalador_escala": esc.scale_.tolist()}
    mods[clave] = m["modelo"]
print("cotejo previo superado:", {k: v for k, v in cot.items() if k != "modelos"}, flush=True)

# --- 2. Predicciones sobre las mismas filas (sin reentrenar ni recalibrar)
X = d[ENTRADAS].to_numpy(dtype=np.float64)
y = d[NIVEL].to_numpy(float)
base = d.tmean_t0_c.to_numpy(float)
pred = {"persistencia": base, **{k: base + m.predict(X) for k, m in mods.items()}}
for k in list(mods):
    assert all(joblib.load(MED / "modelos" / nombres[k])["modelo"][0].mean_.tolist() == cot["modelos"][nombres[k]]["escalador_media"] for _ in [0])

# --- 3. Métricas por vivienda, macro y micro
filas = []
for h, idx in d.groupby("id_home", sort=True).indices.items():
    for k, p in pred.items():
        filas.append({"id_home": h, "zona": d.zona.iloc[idx[0]], "modelo": k.split("_")[0], "semilla": int(k.split("_")[1]) if k.startswith("mlp_") else None,
                      **evaluar.metricas(y[idx], p[idx])})
pv = pd.DataFrame(filas)
assert (pv.groupby("id_home").n.nunique() == 1).all() and pv[pv.modelo == "persistencia"].n.sum() == len(d)
pv.to_csv(OUT / "metricas_por_vivienda.csv", index=False)
tab = lambda mod, s=None: pv[(pv.modelo == mod) & ((pv.semilla == s) if s else pv.semilla.isna())].set_index("id_home").sort_index().mae
micro = {k: float(np.mean(np.abs(p - y))) for k, p in pred.items()}


def contraste(x):
    lo, hi = evaluar.bootstrap_viviendas(x.to_numpy())
    return {"dif_media": float(x.mean()), "ic95": [lo, hi], "viviendas_mejora": int((x < 0).sum()), "viviendas_empeora": int((x > 0).sum()),
            "viviendas_iguales": int((x == 0).sum())}


pers, rid = tab("persistencia"), tab("ridge")
mlp6 = pd.concat([tab("mlp", s) for s in K.SEMILLAS], axis=1).mean(axis=1)  # media de MAE por vivienda (no es un ensemble)
por_s = []
for s in K.SEMILLAS:
    a = tab("mlp", s)
    por_s.append({"semilla": s, "mae_macro": float(a.mean()), "mae_micro": micro[f"mlp_{s}"],
                  "mlp_menos_persistencia": contraste(a - pers), "mlp_menos_ridge": contraste(a - rid)})
conj = {"criterio": "MLP: media de los MAE de las seis semillas dentro de cada vivienda; después contraste y bootstrap emparejado por vivienda",
        "mlp_menos_persistencia": contraste(mlp6 - pers), "mlp_menos_ridge": contraste(mlp6 - rid), "ridge_menos_persistencia": contraste(rid - pers),
        "mae_macro": {"persistencia": float(pers.mean()), "ridge": float(rid.mean()), "mlp_media_6": float(mlp6.mean())},
        "mae_macro_ic95": {k: list(evaluar.bootstrap_viviendas(v.to_numpy())) for k, v in (("persistencia", pers), ("ridge", rid), ("mlp_media_6", mlp6))},
        "mae_micro": {"persistencia": micro["persistencia"], "ridge": micro["ridge"],
                      "mlp_media_de_micro_6": float(np.mean([micro[f"mlp_{s}"] for s in K.SEMILLAS]))}}
dif = pd.DataFrame({"id_home": pers.index, "zona": pv.groupby("id_home").zona.first().reindex(pers.index).values,
                    "filas": pv[pv.modelo == "persistencia"].set_index("id_home").n.reindex(pers.index).values,
                    "mae_persistencia": pers.values, "mae_ridge": rid.values, "mae_mlp_media6": mlp6.values,
                    "mlp_menos_persistencia": (mlp6 - pers).values, "mlp_menos_ridge": (mlp6 - rid).values, "ridge_menos_persistencia": (rid - pers).values,
                    **{f"mlp_s{s}_menos_persistencia": (tab("mlp", s) - pers).values for s in K.SEMILLAS},
                    **{f"mlp_s{s}_menos_ridge": (tab("mlp", s) - rid).values for s in K.SEMILLAS}})
dif.to_csv(OUT / "diferencias_por_vivienda.csv", index=False)

# --- 4. Contexto (no es una explicación causal): validación de IDEAL y descripción de las distribuciones
ideal = json.loads((MED / "evaluacion_medias.json").read_text(encoding="utf-8"))
mi = pd.read_parquet(MED / "muestra_medias_h4.parquet")
mi = mi[mi.grupo == "ajuste"]
q = lambda s: {f"p{int(p * 100)}": float(np.quantile(s, p)) for p in (0.01, 0.5, 0.99)}
contexto = {"ideal_validacion": {"viviendas": ideal["viviendas_validacion"], "filas": ideal["filas_validacion"], **ideal["conjunto"]["mae_macro"],
                                 "mlp_menos_persistencia": ideal["conjunto"]["mlp_menos_persistencia"], "mlp_menos_ridge": ideal["conjunto"]["mlp_menos_ridge"],
                                 "ridge_menos_persistencia": ideal["conjunto"]["ridge_menos_persistencia"]},
            "distribuciones": {"tmean_t0_c": {"ideal_ajuste": q(mi.tmean_t0_c), "madrid": q(d.tmean_t0_c)},
                               "abs_delta_60min": {"ideal_ajuste": q(mi.dtmean_h4_k.abs()), "madrid": q(d.dtmean_h4_k.abs())},
                               "delta_lag1": {"ideal_ajuste": q(mi.tmean_t0_c - mi.tmean_lag1_c), "madrid": q(d.tmean_t0_c - d.tmean_lag1_c)}},
            "fraccion_filas_madrid_fuera_rango_ajuste_ideal": {c: float(((d[c] < mi[c].min()) | (d[c] > mi[c].max())).mean()) for c in ENTRADAS}}
salida = {"etiqueta": "EVALUACIÓN EXTERNA EXPLORATORIA bajo el contrato PROVISIONAL de Madrid (estadística del valor y convenio de la marca sin documentar)",
          "interpretacion_ic": "IC 95 % por remuestreo de las 20 viviendas de Madrid con las semillas y modelos fijos: refleja variación entre estas viviendas, no la de reentrenar ni la de otras muestras de viviendas o periodos",
          "cotejo_previo": cot, "reglas": {"filas": "todas las del Parquet horario (sin filtros adicionales)", "persistencia": "tmean_t0_c",
                                            "ridge_mlp": "tmean_t0_c + Δ̂ con los escaladores y parámetros de IDEAL", "objetivo": NIVEL,
                                            "bootstrap": "evaluar.bootstrap_viviendas, 1000 réplicas, semilla 20261021, percentiles",
                                            "mlp_conjunto": "media de MAE de las seis semillas por vivienda (no es el error de un ensemble)",
                                            "sin": ["reentrenar", "recalibrar", "cambiar limpieza", "elegir semillas con Madrid", "abrir la prueba de IDEAL"]},
          "por_semilla": por_s, "conjunto": conj, "contexto": contexto, "segundos": round(time.time() - t0, 1),
          "codigo_sha256": sha(Path(__file__))}
(OUT / "evaluacion_transferencia.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

print("\nsemilla | MAE macro | MAE micro | MLP − pers [IC] (mejora) | MLP − ridge [IC] (mejora)")
for f in por_s:
    a, b = f["mlp_menos_persistencia"], f["mlp_menos_ridge"]
    print(f"{f['semilla']} | {f['mae_macro']:.5f} | {f['mae_micro']:.5f} | {a['dif_media']:+.5f} [{a['ic95'][0]:+.5f}, {a['ic95'][1]:+.5f}] ({a['viviendas_mejora']}) "
          f"| {b['dif_media']:+.5f} [{b['ic95'][0]:+.5f}, {b['ic95'][1]:+.5f}] ({b['viviendas_mejora']})")
print("\nconjunto:", json.dumps(conj, indent=1, ensure_ascii=False))
print("\ncontexto:", json.dumps(contexto, indent=1, ensure_ascii=False))
print("\npor vivienda:\n", dif[["id_home", "zona", "filas", "mae_persistencia", "mae_ridge", "mae_mlp_media6", "mlp_menos_persistencia", "mlp_menos_ridge"]].round(4).to_string(index=False))
