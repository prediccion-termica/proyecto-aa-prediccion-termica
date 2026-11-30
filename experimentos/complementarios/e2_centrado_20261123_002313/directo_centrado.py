"""Control: MLP directo con el objetivo CENTRADO (y_temp_c − mu), h = 4 (60 min).

mu = media de y_temp_c en las filas de AJUSTE (no se divide por la desviación típica).
Entrenamiento: entrenar.ajustar_mlp sin cambios, con objetivo y − mu en ajuste y en parada, techo de 120 épocas.
Predicción: ŷ = mu + salida. Validación: mismas 50 viviendas y filas; prueba sin abrir.
Compara con el directo original y el incremental de e2_directo_20261122_235521 (reutilizados tras verificarlos).
Uso: python -I -B directo_centrado.py
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
DIR = AQUI.parent / "e2_directo_20261122_235521"
sys.path.insert(0, str(DIR))  # reutiliza comun.py del contraste anterior (rutas, comprobaciones, motivo())
import comun as K  # noqa: E402
from comun import C  # noqa: E402

C.RESULTADOS = AQUI / "resultados"  # comun.py apuntaba a su propia carpeta
import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402

import datos  # noqa: E402
import entrenar  # noqa: E402
import evaluar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = AQUI / "resultados"

# --- Verificar que el protocolo y los resultados anteriores son reutilizables
cfg = K.configuracion()
prev = json.loads((DIR / "resultados" / "entrenamiento_directo.json").read_text(encoding="utf-8"))
pc = prev["configuracion"]
claves = ["variables", "capas_ocultas", "activacion", "solver", "alfa_l2", "lote", "tasa_aprendizaje", "paciencia",
          "mejora_minima", "techo_epocas", "semillas", "horizonte", "muestra_sha256", "codigo_sha256"]
verif = {k: json.loads(json.dumps(cfg[k])) == pc[k] for k in claves}  # tupla (32, 16) == lista [32, 16] del JSON
verif["muestra_igual_historica"] = cfg["muestra_sha256"] == K.sha(K.HIST / "muestra_h4.parquet")
print("verificación de configuración:", verif, flush=True)
assert all(verif.values())

# --- mu solo con ajuste
m = pd.read_parquet(K.MUESTRA)
aj, pa = m[m.grupo == "ajuste"], m[m.grupo == "parada"]
X, _, _ = datos.matrices(aj)
Xp, _, _ = datos.matrices(pa)
y_aj, y_pa = aj[C.OBJETIVO].to_numpy(float), pa[C.OBJETIVO].to_numpy(float)
mu = float(y_aj.mean())
print(f"mu (media de y_temp_c en {len(y_aj)} filas de ajuste) = {mu!r} °C", flush=True)

# --- Entrenamiento (seis semillas, techo 120)
reg = {"creado": time.strftime("%Y-%m-%d %H:%M:%S"), "mu": mu, "mu_filas": len(y_aj), "configuracion": cfg,
       "verificacion": verif, "semillas": {}}
t0 = time.time()
for s in K.SEMILLAS:
    C.EPOCAS_MAX = K.TECHO
    t = time.time()
    modelo, hist = entrenar.ajustar_mlp(X, y_aj - mu, Xp, y_pa - mu, semilla=s)
    C.EPOCAS_MAX = 60
    joblib.dump({"modelo": modelo, "mu": mu}, OUT / "modelos" / f"mlp_centrado_s{s}_e120.joblib")
    sel = [h for h in hist if h["guardada"]][-1]
    r = {"epocas_ejecutadas": len(hist), "mejor_epoca": sel["epoca"],
         "mae_parada_centrado": sel["mae_parada"],                                   # MAE de (y − mu) frente a la salida
         "mae_parada_c": mean_absolute_error(y_pa, mu + modelo.predict(Xp)),         # MAE en °C tras sumar mu
         "segundos": round(time.time() - t, 1), **K.motivo(hist, K.TECHO), "historial": hist}
    reg["semillas"][str(s)] = r
    print(f"centrado {s}: época {r['mejor_epoca']}/{r['epocas_ejecutadas']} ({r['motivo_parada']}) parada {r['mae_parada_c']:.6f} °C "
          f"| sigue mejorando en techo: {r['sigue_mejorando_en_techo']} | {r['segundos']} s", flush=True)
reg["segundos_entrenamiento"] = round(time.time() - t0, 1)
(OUT / "entrenamiento_centrado.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

# --- Validación: mismas viviendas y filas
t1 = time.time()
modelos = {s: joblib.load(OUT / "modelos" / f"mlp_centrado_s{s}_e120.joblib")["modelo"] for s in K.SEMILLAS}
val = datos.viviendas()["validacion"]
part = json.loads(C.PARTICIONES.read_text(encoding="utf-8"))
assert len(val) == 50 and not set(val) & set(part["homes"]["test"])
filas = []
for h in val:
    d = datos.filas_admitidas(h)
    Xv, _, base = datos.matrices(d)
    yv = d[C.OBJETIVO].to_numpy(float)
    filas.append({"id_home": h, "modelo": "persistencia", "semilla": None, **evaluar.metricas(yv, base)})
    for s in K.SEMILLAS:
        filas.append({"id_home": h, "modelo": "directo_centrado", "semilla": s, **evaluar.metricas(yv, mu + modelos[s].predict(Xv))})
pv = pd.DataFrame(filas)
pv.to_csv(OUT / "metricas_por_vivienda_centrado.csv", index=False)

# --- Reutilizar directo original e incremental (verificando viviendas, filas y semillas)
ant = pd.read_csv(DIR / "resultados" / "metricas_por_vivienda_contraste.csv", float_precision="round_trip")
p_new = pv[pv.modelo == "persistencia"].set_index("id_home").sort_index()
p_old = ant[ant.modelo == "persistencia"].set_index("id_home").sort_index()
reuso = {"viviendas_iguales": list(p_new.index) == list(p_old.index), "viviendas": len(p_new),
         "filas": int(p_new.n.sum()), "n_por_vivienda_iguales": p_new.n.equals(p_old.n),
         "mae_persistencia_identico": float((p_new.mae - p_old.mae).abs().max()) == 0.0,
         "semillas_iguales": sorted(ant[ant.modelo == "directo"].semilla.dropna().astype(int).unique().tolist()) == K.SEMILLAS}
print("verificación de reutilización:", reuso, flush=True)
assert all(v for k, v in reuso.items() if k not in ("viviendas", "filas")) and reuso["filas"] == 2238527 and reuso["viviendas"] == 50

tab = lambda df, mod, s: df[(df.modelo == mod) & (df.semilla == s)].set_index("id_home").sort_index().mae


def contraste(v):
    lo, hi = evaluar.bootstrap_viviendas(v.to_numpy())
    return {"dif_media": float(v.mean()), "ic95": [lo, hi], "viviendas_centrado_mejor": int((v < 0).sum()), "viviendas_centrado_peor": int((v > 0).sum())}


por_semilla, d_dir, d_inc = [], [], []
for s in K.SEMILLAS:
    c, dr, ic = tab(pv, "directo_centrado", s), tab(ant, "directo", s), tab(ant, "incremental", s)
    d_dir.append(c - dr); d_inc.append(c - ic)
    por_semilla.append({"semilla": s, "mejor_epoca": reg["semillas"][str(s)]["mejor_epoca"],
                        "epocas_ejecutadas": reg["semillas"][str(s)]["epocas_ejecutadas"],
                        "motivo_parada": reg["semillas"][str(s)]["motivo_parada"], "mae_parada_c": reg["semillas"][str(s)]["mae_parada_c"],
                        "mae_macro_centrado": float(c.mean()), "mae_macro_directo": float(dr.mean()), "mae_macro_incremental": float(ic.mean()),
                        "centrado_menos_directo": contraste(c - dr), "centrado_menos_incremental": contraste(c - ic)})
conj = {"criterio": "por vivienda, media de las 6 diferencias; bootstrap emparejado de las 50 viviendas (1000 réplicas)",
        "centrado_menos_directo": contraste(pd.concat(d_dir, axis=1).mean(axis=1)),
        "centrado_menos_incremental": contraste(pd.concat(d_inc, axis=1).mean(axis=1)),
        "mae_macro_medio": {"centrado": float(pd.concat([tab(pv, "directo_centrado", s) for s in K.SEMILLAS], axis=1).mean(axis=1).mean()),
                            "directo": float(pd.concat([tab(ant, "directo", s) for s in K.SEMILLAS], axis=1).mean(axis=1).mean()),
                            "incremental": float(pd.concat([tab(ant, "incremental", s) for s in K.SEMILLAS], axis=1).mean(axis=1).mean()),
                            "ridge": float(ant[ant.modelo == "ridge"].mae.mean()), "persistencia": float(p_new.mae.mean())}}
pd.DataFrame({"id_home": d_dir[0].index, "centrado_menos_directo_media": pd.concat(d_dir, axis=1).mean(axis=1).values,
              "centrado_menos_incremental_media": pd.concat(d_inc, axis=1).mean(axis=1).values}).to_csv(OUT / "diferencias_por_vivienda_centrado.csv", index=False)
salida = {"mu": mu, "reutilizacion": reuso, "por_semilla": por_semilla, "seis_semillas": conj,
          "segundos": {"entrenamiento": reg["segundos_entrenamiento"], "evaluacion": round(time.time() - t1, 1)}}
(OUT / "evaluacion_centrado.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

print("\nsemilla | época/ejec motivo | parada °C | MAE val: centrado directo incremental | centrado−directo [IC] | centrado−incremental [IC]")
for f in por_semilla:
    a, b = f["centrado_menos_directo"], f["centrado_menos_incremental"]
    print(f"{f['semilla']} | {f['mejor_epoca']}/{f['epocas_ejecutadas']} {f['motivo_parada']} | {f['mae_parada_c']:.6f} | "
          f"{f['mae_macro_centrado']:.6f} {f['mae_macro_directo']:.6f} {f['mae_macro_incremental']:.6f} | "
          f"{a['dif_media']:+.5f} [{a['ic95'][0]:+.5f}, {a['ic95'][1]:+.5f}] ({a['viviendas_centrado_mejor']}/50) | "
          f"{b['dif_media']:+.5f} [{b['ic95'][0]:+.5f}, {b['ic95'][1]:+.5f}] ({b['viviendas_centrado_mejor']}/50)")
print("\nseis semillas:", json.dumps(conj, ensure_ascii=False, indent=1))
print("segundos:", salida["segundos"])
