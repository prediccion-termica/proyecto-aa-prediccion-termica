"""Entrena el MLP DIRECTO (objetivo y_temp_c, °C) con las seis semillas y techo de 120 épocas.

Reutiliza entrenar.ajustar_mlp sin cambios: mismo StandardScaler de entradas ajustado solo con ajuste, mismo
MLPRegressor, misma parada temprana por MAE en las viviendas de parada. Lo único distinto es el vector objetivo:
y = y_temp_c en lugar de Δ = y_temp_c − base_persist_c. No se escala el objetivo.
Además verifica que los checkpoints incrementales de e2_epocas (techo 120) son reutilizables.
Uso: python -I -B entrenar_directo.py
"""
import json
import platform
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
import sklearn  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402

import datos  # noqa: E402
import entrenar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cfg = K.configuracion()
assert cfg["muestra_sha256"] == K.sha(K.HIST / "muestra_h4.parquet"), "muestra distinta de la histórica"
m = pd.read_parquet(K.MUESTRA)
aj, pa = m[m.grupo == "ajuste"], m[m.grupo == "parada"]
X, d_aj, _ = datos.matrices(aj)
Xp, d_pa, _ = datos.matrices(pa)
y_aj, y_pa = aj[C.OBJETIVO].to_numpy(float), pa[C.OBJETIVO].to_numpy(float)
assert len(y_aj) == 200070 and len(y_pa) == 50010
print(f"muestra verificada: ajuste {len(y_aj)}, parada {len(y_pa)}", flush=True)

# --- 1. Verificación de los checkpoints incrementales reutilizados (e2_epocas, presupuesto 120)
tr = json.loads((K.EPO / "resultados" / "entrenamiento_presupuestos.json").read_text(encoding="utf-8"))
ver = {"muestra_sha256_igual": True, "versiones_e2_epocas": tr["versiones"], "fijo_e2_epocas": tr["fijo"], "semillas": {}}
for s in K.SEMILLAS:
    mod = joblib.load(K.EPO / "resultados" / "modelos" / f"mlp_s{s}_e120.joblib")
    red = mod.named_steps["mlp"]
    p = red.get_params()
    hp_ok = (p["hidden_layer_sizes"] == C.CAPAS_OCULTAS and p["activation"] == C.ACTIVACION and p["alpha"] == C.ALFA_L2
             and p["batch_size"] == C.TAMANO_LOTE and p["learning_rate_init"] == C.TASA_APRENDIZAJE
             and p["solver"] == "adam" and p["random_state"] == s)
    esc = mod.named_steps["escala"]
    from sklearn.preprocessing import StandardScaler
    esc_ok = bool(np.array_equal(esc.mean_, StandardScaler().fit(X).mean_) and np.array_equal(esc.scale_, StandardScaler().fit(X).scale_))
    mae_p = mean_absolute_error(d_pa, mod.predict(Xp))
    reg = tr["semillas"][str(s)]["120"]
    ver["semillas"][str(s)] = {"hiperparametros_ok": hp_ok, "escalado_igual_ajuste": esc_ok,
                               "mae_parada_recalculado": mae_p, "mae_parada_registrado": reg["mae_parada_modelo"],
                               "dif": abs(mae_p - reg["mae_parada_modelo"]), "mejor_epoca": reg["mejor_epoca"],
                               "ok": hp_ok and esc_ok and abs(mae_p - reg["mae_parada_modelo"]) <= K.ATOL}
ver["ok"] = all(v["ok"] for v in ver["semillas"].values()) and tr["versiones"]["scikit-learn"] == sklearn.__version__
print("verificación incremental:", json.dumps({s: (v["ok"], v["dif"]) for s, v in ver["semillas"].items()}), "| global", ver["ok"], flush=True)
assert ver["ok"], "los checkpoints incrementales no son reutilizables: habría que reentrenarlos"

# --- 2. MLP directo
registro = {"creado": time.strftime("%Y-%m-%d %H:%M:%S"), "configuracion": cfg, "verificacion_incremental": ver,
            "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                          "scikit-learn": sklearn.__version__}, "directo": {}}
t_total = time.time()
for s in K.SEMILLAS:
    C.EPOCAS_MAX = K.TECHO
    t0 = time.time()
    modelo, hist = entrenar.ajustar_mlp(X, y_aj, Xp, y_pa, semilla=s)
    dt = time.time() - t0
    C.EPOCAS_MAX = 60
    sel = [h for h in hist if h["guardada"]][-1]
    joblib.dump(modelo, K.MODELOS / f"mlp_directo_s{s}_e{K.TECHO}.joblib")
    mot = K.motivo(hist, K.TECHO)
    registro["directo"][str(s)] = {"epocas_ejecutadas": len(hist), "mejor_epoca": sel["epoca"],
                                   "mae_parada_modelo": mean_absolute_error(y_pa, modelo.predict(Xp)),
                                   "mae_ajuste_modelo": mean_absolute_error(y_aj, modelo.predict(X)),
                                   "segundos": round(dt, 1), **mot, "historial": hist}
    r = registro["directo"][str(s)]
    print(f"directo {s}: época {r['mejor_epoca']}/{r['epocas_ejecutadas']} ({r['motivo_parada']}) parada {r['mae_parada_modelo']:.6f} "
          f"ajuste {r['mae_ajuste_modelo']:.6f} | sigue mejorando en techo: {r['sigue_mejorando_en_techo']} | {dt:.1f} s", flush=True)
registro["segundos_total"] = round(time.time() - t_total, 1)
(K.AQUI / "resultados" / "entrenamiento_directo.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("total", registro["segundos_total"], "s")
