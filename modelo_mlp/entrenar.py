"""
ARCHIVO PRINCIPAL DEL MLP. Entrena las dos referencias aprendidas (ridge y MLP) del escenario F común.

Qué hace:
  1. Lee la muestra de `datos.py` (ajuste ≈ 200 000 filas; parada ≈ 50 000 de otras viviendas).
  2. Ridge: StandardScaler + Ridge para cada α de la rejilla; se queda el de menor MAE en las viviendas de parada.
  3. MLP: StandardScaler + MLPRegressor (scikit-learn), entrenado época a época con parada temprana por
     viviendas: después de cada época se mide el MAE en las viviendas de parada y se guarda la mejor época.
  4. Opcional (--curva): curva de aprendizaje con 1/8, 1/4, 1/2 y toda la muestra.
Qué recibe: `resultados/muestra_h{H}.parquet`.
Qué produce: `resultados/modelos_h{H}.joblib` (modelos ajustados) y `resultados/entrenamiento_h{H}.json`
(configuración, versiones, curva de entrenamiento, α elegido, tiempos).
Papel: es el único sitio donde se ajustan parámetros. La validación y la prueba no se leen aquí.

Qué aprende el modelo: la corrección Δ = y − T(k) (K). Predicción final: ŷ = T(k) + Δ̂ (°C).

Uso: .venv/Scripts/python.exe -I machine_learning/modelo_mlp/entrenar.py [--curva] [--semillas N]
"""
import argparse
import copy
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configuracion as C  # noqa: E402
import datos  # noqa: E402


def ajustar_ridge(X, y, X_par, y_par) -> tuple:
    """Ridge: min ‖y − Xβ‖² + α‖β‖² sobre entradas estandarizadas.

    Es la referencia LINEAL: si el MLP no la mejora, la no linealidad no aporta nada. La penalización α‖β‖²
    estabiliza la solución cuando las entradas están muy correlacionadas (T(k), sus retardos y su media lo
    están). α se elige con las viviendas de parada. Devuelve (modelo, α elegido, MAE de parada por α).
    """
    mae = {}
    mejores = None
    for alfa in C.RIDGE_ALFAS:
        modelo = make_pipeline(StandardScaler(), Ridge(alpha=alfa)).fit(X, y)
        mae[alfa] = mean_absolute_error(y_par, modelo.predict(X_par))
        if mejores is None or mae[alfa] < mae[mejores[1]]:
            mejores = (modelo, alfa)
    return mejores[0], mejores[1], mae


def ajustar_mlp(X, y, X_par, y_par, semilla: int = C.SEMILLA) -> tuple:
    """MLP con parada temprana por viviendas. Devuelve (modelo, historial por época).

    - Normalización: StandardScaler (z = (x − μ)/σ) ajustado SOLO con la muestra de ajuste. Con entradas en
      escalas parecidas, Adam avanza a ritmo similar en todos los pesos y la penalización L2 trata igual a
      todas las variables. μ y σ no ven la parada, la validación ni la prueba, para no filtrar su información.
    - Pérdida: error cuadrático medio (la única de MLPRegressor) + α_L2·‖W‖²/2. Minimizarla estima la media
      condicional E[Δ | x]. Se informa además del MAE, que es más robusto a los picos de los sensores.
    - Activación ReLU (max(0, z)): da la no linealidad que el ridge no tiene (por ejemplo, la respuesta
      distinta según la hora o según lo lejos que esté la estancia del exterior) y no se satura para z > 0.
      Limitación: una neurona con z < 0 para todas las filas deja de aprender («ReLU muerta»). Si pasara, se
      probaría tanh o una tasa de aprendizaje menor.
    - Parada temprana: tras cada época (partial_fit = una pasada por la muestra, en lotes barajados) se mide el
      MAE en las viviendas de parada. Se guarda la mejor época y se detiene tras PACIENCIA épocas sin una
      mejora de al menos MEJORA_MINIMA. Si el error de ajuste baja y el de parada sube, eso es sobreajuste.
      No se usa el early_stopping integrado de scikit-learn porque aparta FILAS al azar, que son de las mismas
      viviendas que el ajuste y darían una señal optimista.
    """
    escala = StandardScaler().fit(X)
    Xz, Xz_par = escala.transform(X), escala.transform(X_par)
    red = MLPRegressor(hidden_layer_sizes=C.CAPAS_OCULTAS, activation=C.ACTIVACION, solver="adam",
                       alpha=C.ALFA_L2, batch_size=C.TAMANO_LOTE, learning_rate_init=C.TASA_APRENDIZAJE,
                       shuffle=True, random_state=semilla)
    historial, mejor, mejor_red, espera = [], np.inf, None, 0
    for epoca in range(1, C.EPOCAS_MAX + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            red.partial_fit(Xz, y)
        mae_ajuste = mean_absolute_error(y, red.predict(Xz))
        mae_parada = mean_absolute_error(y_par, red.predict(Xz_par))
        guardada = mae_parada < mejor - C.MEJORA_MINIMA  # ¿mejora suficiente? entonces esta época es la que se guarda
        historial.append({"epoca": epoca, "perdida_ajuste": float(red.loss_), "mae_ajuste": mae_ajuste,
                          "mae_parada": mae_parada, "guardada": bool(guardada)})
        if guardada:
            mejor, mejor_red, espera = mae_parada, copy.deepcopy(red), 0
        else:
            espera += 1
            if espera >= C.PACIENCIA:
                break
    return Pipeline([("escala", escala), ("mlp", mejor_red)]), historial


def curva_aprendizaje(m: pd.DataFrame, X_par, y_par) -> list[dict]:
    """MLP y ridge con submuestras anidadas (1/8, 1/4, 1/2, 1) del mismo cupo por vivienda.

    Si el error de parada sigue bajando al duplicar los datos, más datos ayudarían. Si se estanca, el límite
    está en las variables o en el modelo, no en el tamaño de la muestra.
    """
    ajuste = m[m.grupo == "ajuste"]
    cupo = int(ajuste.orden.max()) + 1
    filas = []
    for fraccion in (0.125, 0.25, 0.5, 1.0):
        sub = ajuste[ajuste.orden < max(1, int(round(cupo * fraccion)))]
        X, y, _ = datos.matrices(sub)
        ridge, alfa, _ = ajustar_ridge(X, y, X_par, y_par)
        mlp, hist = ajustar_mlp(X, y, X_par, y_par)
        filas.append({"fraccion": fraccion, "filas": len(sub), "ridge_mae_ajuste": mean_absolute_error(y, ridge.predict(X)),
                      "ridge_mae_parada": mean_absolute_error(y_par, ridge.predict(X_par)),
                      "mlp_mae_ajuste": mean_absolute_error(y, mlp.predict(X)),
                      "mlp_mae_parada": mean_absolute_error(y_par, mlp.predict(X_par)), "epocas": len(hist)})
    return filas


def variabilidad_semillas(X, y, X_par, y_par, n: int) -> list[dict]:
    """Repite el MLP con `n` semillas distintas (misma arquitectura, datos e hiperparámetros).

    Mide cuánto cambia el resultado solo por la inicialización y el orden de los lotes. Sirve para saber si una
    diferencia entre modelos es mayor que ese «ruido de optimización». Solo se miden las viviendas de parada:
    no se elige ninguna semilla, el modelo oficial sigue siendo el de SEMILLA.
    """
    filas = []
    for k in range(n):
        semilla = C.SEMILLA + 1 + k
        mlp, hist = ajustar_mlp(X, y, X_par, y_par, semilla=semilla)
        filas.append({"semilla": semilla, "epocas": len(hist), "mejor_epoca": [h for h in hist if h["guardada"]][-1]["epoca"],
                      "mae_ajuste": mean_absolute_error(y, mlp.predict(X)), "mae_parada": mean_absolute_error(y_par, mlp.predict(X_par))})
    return filas


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Entrena ridge y MLP (escenario F común).")
    p.add_argument("--curva", action="store_true", help="calcula también la curva de aprendizaje")
    p.add_argument("--semillas", type=int, default=0, help="repite el MLP con N semillas más (variabilidad)")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # con -I no se respeta PYTHONIOENCODING y la consola es cp1252
    t0 = time.time()
    m = pd.read_parquet(datos.ruta_muestra())
    X, y, _ = datos.matrices(m[m.grupo == "ajuste"])
    X_par, y_par, _ = datos.matrices(m[m.grupo == "parada"])
    ridge, alfa, mae_alfas = ajustar_ridge(X, y, X_par, y_par)
    t_ridge = time.time() - t0
    t1 = time.time()
    mlp, hist = ajustar_mlp(X, y, X_par, y_par)
    t_mlp = time.time() - t1
    mejor = [h for h in hist if h["guardada"]][-1]  # la época cuyos pesos se han guardado
    joblib.dump({"ridge": ridge, "mlp": mlp, "variables": C.VARIABLES, "horizonte": C.HORIZONTE},
                C.RESULTADOS / f"modelos_h{C.HORIZONTE}.joblib")
    registro = {
        "creado": time.strftime("%Y-%m-%d %H:%M:%S"), "semilla": C.SEMILLA, "horizonte": C.HORIZONTE,
        "objetivo": f"Δ = {C.OBJETIVO} − {C.BASE}", "variables": C.VARIABLES,
        "viviendas": {k: v for k, v in datos.viviendas().items()},
        "filas": {"ajuste": len(y), "parada": len(y_par)},
        "ridge": {"alfas_mae_parada": mae_alfas, "alfa_elegido": alfa},
        "mlp": {"capas_ocultas": C.CAPAS_OCULTAS, "activacion": C.ACTIVACION, "alfa_l2": C.ALFA_L2,
                "lote": C.TAMANO_LOTE, "tasa_aprendizaje": C.TASA_APRENDIZAJE, "epocas_max": C.EPOCAS_MAX,
                "paciencia": C.PACIENCIA, "parametros": int(sum(w.size for w in mlp[-1].coefs_) + sum(b.size for b in mlp[-1].intercepts_)),
                "mejor_epoca": mejor["epoca"], "historial": hist},
        "tiempos_s": {"ridge": round(t_ridge, 1), "mlp": round(t_mlp, 1), "total": round(time.time() - t0, 1)},
        "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                      "scikit-learn": sklearn.__version__},
    }
    if a.curva:
        registro["curva_aprendizaje"] = curva_aprendizaje(m, X_par, y_par)
    if a.semillas:
        registro["variabilidad_semillas"] = variabilidad_semillas(X, y, X_par, y_par, a.semillas)
    registro["tiempos_s"]["total"] = round(time.time() - t0, 1)
    (C.RESULTADOS / f"entrenamiento_h{C.HORIZONTE}.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"ridge α={alfa}; MLP mejor época {mejor['epoca']} (MAE parada {mejor['mae_parada']:.4f} K); {registro['tiempos_s']['total']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())