"""Tarea 1: MLP incremental h = 4 con límite de 60 y de 120 épocas, seis semillas (20261021–20261026).

Reutiliza entrenar.ajustar_mlp SIN cambios. Lo único que se altera en memoria es C.EPOCAS_MAX (60 o 120) durante
cada llamada; la parada temprana (paciencia 6, mejora mínima 1e-4, mejor época guardada) sigue activa.
Cada presupuesto es una corrida completa con la regla original, así que el checkpoint de 60 es exactamente
el del experimento original. Se comprueba además que las 60 primeras épocas de la corrida de 120 son idénticas.
Uso: python -I -B entrenar_presupuestos.py
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))  # con -I la carpeta del script no está en la ruta
import comun as K  # noqa: F401  (fija rutas y comprueba hiperparámetros)
from comun import C

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error

import datos
import entrenar

sys_out = __import__("sys").stdout
sys_out.reconfigure(encoding="utf-8")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(K.MUESTRA) == sha(K.HIST / "muestra_h4.parquet"), "la muestra de referencia no es la histórica"
m = pd.read_parquet(K.MUESTRA)
X, y, _ = datos.matrices(m[m.grupo == "ajuste"])
Xp, yp, _ = datos.matrices(m[m.grupo == "parada"])
print(f"muestra: ajuste {len(y)} filas, parada {len(yp)} filas (sha256 = histórica)", flush=True)
assert len(y) == 200070 and len(yp) == 50010


def motivo(hist, limite):
    sin_mejora_final = sum(1 for _ in __import__("itertools").takewhile(lambda h: not h["guardada"], reversed(hist)))
    if len(hist) < limite:
        return f"paciencia (detenida en la época {len(hist)})"
    if sin_mejora_final >= C.PACIENCIA:
        return f"paciencia en la última época permitida ({limite})"
    return f"límite de {limite} épocas"


registro = {"creado": time.strftime("%Y-%m-%d %H:%M:%S"), "fijo": K.FIJO, "atol": K.ATOL,
            "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                          "scikit-learn": sklearn.__version__}, "semillas": {}}
t_total = time.time()
for s in K.SEMILLAS:
    r = {}
    for lim in K.PRESUPUESTOS:
        C.EPOCAS_MAX = lim
        t0 = time.time()
        modelo, hist = entrenar.ajustar_mlp(X, y, Xp, yp, semilla=s)
        dt = time.time() - t0
        sel = [h for h in hist if h["guardada"]][-1]
        joblib.dump(modelo, K.MODELOS / f"mlp_s{s}_e{lim}.joblib")
        r[str(lim)] = {"epocas_ejecutadas": len(hist), "mejor_epoca": sel["epoca"], "mae_parada_historial": sel["mae_parada"],
                       "mae_parada_modelo": mean_absolute_error(yp, modelo.predict(Xp)),
                       "mae_ajuste_modelo": mean_absolute_error(y, modelo.predict(X)),
                       "motivo_parada": motivo(hist, lim), "segundos": round(dt, 1), "historial": hist}
    C.EPOCAS_MAX = 60
    h60, h120 = r["60"]["historial"], r["120"]["historial"]
    r["prefijo_identico"] = h120[:len(h60)] == h60
    r["comparten_resultado"] = len(h60) < 60
    registro["semillas"][str(s)] = r
    print(f"semilla {s}: 60→ época {r['60']['mejor_epoca']}/{r['60']['epocas_ejecutadas']} ({r['60']['motivo_parada']}) "
          f"parada {r['60']['mae_parada_modelo']:.6f} | 120→ época {r['120']['mejor_epoca']}/{r['120']['epocas_ejecutadas']} "
          f"({r['120']['motivo_parada']}) parada {r['120']['mae_parada_modelo']:.6f} | prefijo idéntico {r['prefijo_identico']} "
          f"| {r['60']['segundos']}+{r['120']['segundos']} s", flush=True)
registro["segundos_total"] = round(time.time() - t_total, 1)

# Cotejo del presupuesto de 60 con el registro histórico (entrenamiento_h4.json del 13/11)
jh = json.loads((K.HIST / "entrenamiento_h4.json").read_text(encoding="utf-8"))
ref = {20261021: {"epocas": len(jh["mlp"]["historial"]), "mejor_epoca": jh["mlp"]["mejor_epoca"],
                  "mae_parada": jh["mlp"]["historial"][jh["mlp"]["mejor_epoca"] - 1]["mae_parada"], "historial": jh["mlp"]["historial"]}}
for v in jh["variabilidad_semillas"]:
    ref[v["semilla"]] = {"epocas": v["epocas"], "mejor_epoca": v["mejor_epoca"], "mae_parada": v["mae_parada"], "mae_ajuste": v["mae_ajuste"]}
cot = {}
for s in K.SEMILLAS:
    n, h = registro["semillas"][str(s)]["60"], ref[s]
    mae_n = n["mae_parada_historial"] if s == 20261021 else n["mae_parada_modelo"]
    c = {"epocas": (n["epocas_ejecutadas"], h["epocas"]), "mejor_epoca": (n["mejor_epoca"], h["mejor_epoca"]),
         "mae_parada": (mae_n, h["mae_parada"]), "dif_mae_parada": abs(mae_n - h["mae_parada"])}
    if "mae_ajuste" in h:
        c["dif_mae_ajuste"] = abs(n["mae_ajuste_modelo"] - h["mae_ajuste"])
    if s == 20261021:
        c["historial_identico"] = n["historial"] == h["historial"]
    c["ok"] = c["epocas"][0] == c["epocas"][1] and c["mejor_epoca"][0] == c["mejor_epoca"][1] and c["dif_mae_parada"] <= K.ATOL \
        and c.get("dif_mae_ajuste", 0) <= K.ATOL and c.get("historial_identico", True)
    cot[str(s)] = c
    print(f"cotejo 60 vs histórico {s}: {c}", flush=True)
registro["cotejo_historico_60"] = cot
(K.AQUI / "resultados" / "entrenamiento_presupuestos.json").write_text(
    json.dumps(registro, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("total", registro["segundos_total"], "s | cotejo ok:", all(c["ok"] for c in cot.values()))
