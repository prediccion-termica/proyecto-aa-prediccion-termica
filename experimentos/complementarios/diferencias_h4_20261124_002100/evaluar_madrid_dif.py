"""Paso 3b: SEGUIMIENTO EXPLORATORIO en Madrid. La variante de tres diferencias se propuso DESPUÉS de observar el diagnóstico de
transferencia y se evalúa en las mismas 20 viviendas, bajo el contrato PROVISIONAL de Madrid (estadística del valor y convenio de la
marca sin confirmar). Antes de cargar nada se comprueba congelado.json (código, columnas, configuración, modelos y tablas).
Mismas filas que la evaluación del modelo original de cuatro medias. Sin reajustar ni seleccionar modelos o semillas.
Uso: python -I -B evaluar_madrid_dif.py
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import contrato_dif as D  # noqa: E402

congelado = json.loads((AQUI / "resultados" / "congelado.json").read_text(encoding="utf-8"))
for rel, h in congelado["sha256"].items():
    p = Path(rel) if Path(rel).is_absolute() else AQUI / rel
    assert D.sha(p) == h, f"cambió tras congelar: {rel}"
print(f"congelado.json verificado: {len(congelado['sha256'])} ficheros sin cambios desde {congelado['creado']}", flush=True)

import evaluacion_comun as E  # noqa: E402
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = AQUI / "resultados"
t0 = time.time()
cons = json.loads((OUT / "construccion_dif.json").read_text(encoding="utf-8"))
md = pd.read_parquet(OUT / "tablas" / "madrid_dif_h4.parquet")
src = pd.read_parquet(D.MAD / "resultados" / "madrid_medias_h4_horario.parquet")
assert D.huella_madrid(md) == cons["verificacion"]["madrid"]["manifiesto"] and len(md) == 182426 and md.id_home.nunique() == 20
assert (md[D.T.CLAVES].to_numpy() == src[D.T.CLAVES].to_numpy()).all()
d = pd.concat([md, src[D.NIVELES[1:]]], axis=1)
assert (d[D.ENTRADAS].to_numpy() == D.diferencias(d).to_numpy()).all()
mods = {k: joblib.load(D.MED / "resultados" / "modelos" / f) for k, f in E.MODELOS_4.items()} | {k: joblib.load(OUT / "modelos" / f) for k, f in E.MODELOS_3.items()}
pv = E.metricas_por_vivienda("Madrid", d, E.predecir(d, mods))
rep = E.reproducir(pv, pd.read_csv(D.TRA / "resultados" / "metricas_por_vivienda.csv", float_precision="round_trip"))
print("reproducción cuatro niveles en Madrid (transferencia_madrid_20261123_184534):", rep, flush=True)
res = E.resumir(pv)
pv.to_csv(OUT / "metricas_por_vivienda_madrid.csv", index=False)
E.diferencias_por_vivienda(pv).to_csv(OUT / "diferencias_por_vivienda_madrid.csv", index=False)
salida = {"etiqueta": "SEGUIMIENTO EXPLORATORIO: variante propuesta tras observar el diagnóstico de transferencia; mismas 20 viviendas; contrato PROVISIONAL de Madrid",
          "ic": "bootstrap emparejado de viviendas (1000 réplicas, semilla 20261021): variación entre estas 20 viviendas con modelos y semillas fijos",
          "reproduccion_4niveles": rep, "resultados": res, "tramo_retrospectivo": "|Δ observado| < 0,1 °C: solo agrupa errores después de predecir",
          "congelado_sha256": D.sha(OUT / "congelado.json"), "segundos": round(time.time() - t0, 1)}
(OUT / "evaluacion_madrid_dif.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print(E.tabla_impresa(res))
print("segundos:", salida["segundos"])
