"""Ablación de entradas del MLP incremental (h = 4, 60 min): entrenamiento.

Las filas son SIEMPRE las de la referencia de 12 entradas: la muestra verificada (construida con los filtros de las 12)
y, en validación, datos.filas_admitidas con C.REQUERIDAS original. Cada variante solo selecciona columnas de la matriz
completa X (12 columnas) DESPUÉS de filtrar, así que quitar una columna no admite filas nuevas.
Entrenamiento: entrenar.ajustar_mlp sin cambios (StandardScaler ajustado con las filas de ajuste de la variante),
objetivo Δ = y_temp_c − base_persist_c, seis semillas, techo de 120 épocas.
Uso: python -I -B entrenar_ablacion.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]  # raíz del repositorio (experimentos/complementarios/<experimento>/)
sys.path.insert(0, str(AQUI.parent / "e2_directo_20261122_235521"))  # comun.py: rutas, comprobaciones, motivo()
import comun as K  # noqa: E402
from comun import C  # noqa: E402

C.RESULTADOS = AQUI / "resultados"
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402

import datos  # noqa: E402
import entrenar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = AQUI / "resultados"
COMPLETAS = list(C.VARIABLES)
QUITAR = {"sin_humedad": ["hum_t0_pct"],
          "sin_exterior": ["ext_t0_c", "ext_lag4_c"],
          "sin_retardos_tin": ["tin_lag1_c", "tin_lag2_c", "tin_lag4_c"]}
VARIANTES = {v: [c for c in COMPLETAS if c not in q] for v, q in QUITAR.items()}
assert all(set(q) <= set(COMPLETAS) for q in QUITAR.values())
assert "tin_t0_c" in VARIANTES["sin_retardos_tin"] and "tin_mean_t0_c" in VARIANTES["sin_retardos_tin"]
assert C.REQUERIDAS == [C.OBJETIVO, C.BASE] + COMPLETAS  # filtros de la referencia: no se tocan

cfg = K.configuracion()
assert cfg["muestra_sha256"] == K.sha(K.HIST / "muestra_h4.parquet")
m = pd.read_parquet(K.MUESTRA)
aj, pa = m[m.grupo == "ajuste"], m[m.grupo == "parada"]
X, y, _ = datos.matrices(aj)          # 12 columnas, filas de la referencia
Xp, yp, _ = datos.matrices(pa)
claves = lambda d: hashlib.sha256(d[["id_home", "id_room", "id_ref_utc", "id_horizon_steps"]].to_numpy().tobytes()).hexdigest()
filas = {"ajuste": len(y), "parada": len(yp), "sha_claves_ajuste": claves(aj), "sha_claves_parada": claves(pa),
         "por_vivienda": m.groupby(["grupo", "id_home"]).size().rename("n").reset_index().to_dict("records")}
assert len(y) == 200070 and len(yp) == 50010

# --- Verificar la referencia completa reutilizada (e2_epocas, techo 120)
tr = json.loads((K.EPO / "resultados" / "entrenamiento_presupuestos.json").read_text(encoding="utf-8"))
ref = {}
for s in K.SEMILLAS:
    mod = joblib.load(K.EPO / "resultados" / "modelos" / f"mlp_s{s}_e120.joblib")
    p = mod.named_steps["mlp"].get_params()
    ok = (mod.named_steps["mlp"].n_features_in_ == 12 and p["hidden_layer_sizes"] == C.CAPAS_OCULTAS and p["alpha"] == C.ALFA_L2
          and p["batch_size"] == C.TAMANO_LOTE and p["learning_rate_init"] == C.TASA_APRENDIZAJE and p["random_state"] == s)
    mae = mean_absolute_error(yp, mod.predict(Xp))
    ref[str(s)] = {"hiperparametros_ok": ok, "dif_mae_parada": abs(mae - tr["semillas"][str(s)]["120"]["mae_parada_modelo"])}
ref_ok = all(r["hiperparametros_ok"] and r["dif_mae_parada"] <= K.ATOL for r in ref.values())
print("referencia completa (e2_epocas e120) verificada:", ref_ok, ref, flush=True)
assert ref_ok

reg = {"creado": time.strftime("%Y-%m-%d %H:%M:%S"), "configuracion": cfg, "columnas_completas": COMPLETAS,
       "quitadas": QUITAR, "columnas_por_variante": VARIANTES, "filas": filas, "verificacion_referencia": ref, "variantes": {}}
t0 = time.time()
for v, cols in VARIANTES.items():
    idx = [COMPLETAS.index(c) for c in cols]
    reg["variantes"][v] = {"indices": idx, "semillas": {}}
    for s in K.SEMILLAS:
        C.EPOCAS_MAX = K.TECHO
        t = time.time()
        modelo, hist = entrenar.ajustar_mlp(X[:, idx], y, Xp[:, idx], yp, semilla=s)
        C.EPOCAS_MAX = 60
        joblib.dump({"modelo": modelo, "columnas": cols}, OUT / "modelos" / f"mlp_{v}_s{s}_e120.joblib")
        sel = [h for h in hist if h["guardada"]][-1]
        r = {"epocas_ejecutadas": len(hist), "mejor_epoca": sel["epoca"], "mae_parada": mean_absolute_error(yp, modelo.predict(Xp[:, idx])),
             "segundos": round(time.time() - t, 1), **K.motivo(hist, K.TECHO), "historial": hist}
        reg["variantes"][v]["semillas"][str(s)] = r
        print(f"{v} {s}: época {r['mejor_epoca']}/{r['epocas_ejecutadas']} ({r['motivo_parada']}) parada {r['mae_parada']:.6f} "
              f"| techo mejorando: {r['sigue_mejorando_en_techo']} | {r['segundos']} s", flush=True)
reg["segundos_total"] = round(time.time() - t0, 1)
(OUT / "entrenamiento_ablacion.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("total", reg["segundos_total"], "s")
