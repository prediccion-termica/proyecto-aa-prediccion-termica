"""
Ajuste de los modelos aprendidos: ridge (referencia lineal) y perceptrón multicapa.

Los dos aprenden una CORRECCIÓN r = y − base sobre entradas estandarizadas, y predicen ŷ = base + r̂:
- con base = persistencia, r es el cambio de temperatura en la próxima hora (modelo incremental o corrector de persistencia);
- con base = física, r es el error del modelo físico (modelo híbrido).

Novedad respecto a la Entrega 2 (convergencia). La red se entrenaba con Adam a tasa fija y se paraba tras
6 épocas sin mejorar en las viviendas de parada. Con tasa fija los pasos no se hacen más pequeños y el error de
parada oscila de una época a otra; esa oscilación bastaba para detener el entrenamiento antes de llegar al
mínimo (prueba de ello: un sesgo medio de +0,018 K en los propios datos de ajuste, cuando en un mínimo de la
pérdida cuadrática la derivada respecto al sesgo de salida, que no se penaliza, obliga a que la corrección media
predicha sea igual a la observada). Ahora la tasa se divide por 2 cada 5 épocas sin mejora (reducción en meseta)
y la paciencia sube a 15 épocas.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from experimentos import configuracion as C


def ajustar_ridge(X, r, X_par, r_par) -> tuple[Pipeline, float, dict]:
    """min ‖r − Xβ‖² + α‖β‖² con X estandarizada; α de la rejilla con menor MAE en las viviendas de parada."""
    mae, mejor = {}, None
    for alfa in C.RIDGE_ALFAS:
        modelo = make_pipeline(StandardScaler(), Ridge(alpha=alfa)).fit(X, r)
        mae[alfa] = float(mean_absolute_error(r_par, modelo.predict(X_par)))
        if mejor is None or mae[alfa] < mae[mejor[1]]:
            mejor = (modelo, alfa)
    return mejor[0], mejor[1], mae


def ajustar_mlp(X, r, X_par, r_par, semilla: int = C.SEMILLA) -> tuple[Pipeline, list[dict]]:
    """MLP 32-16 con ReLU, Adam y parada temprana por viviendas, con reducción de la tasa en meseta.

    Cada época es una pasada por la muestra de ajuste en lotes barajados (`partial_fit`). Después se mide el MAE
    en las viviendas de parada: si mejora en más de MEJORA_MINIMA se guarda una copia de la red; si no, cuenta
    como época sin mejora. Cada REDUCIR_TRAS épocas sin mejora la tasa de Adam se multiplica por FACTOR_TASA
    (sin bajar de TASA_MINIMA), y tras PACIENCIA épocas sin mejora se detiene. Se devuelve la red guardada.

    scikit-learn no ofrece reducción de la tasa para Adam; se cambia `learning_rate_init` del optimizador interno
    (`_optimizer`), que `partial_fit` reutiliza entre llamadas. Comprobado con scikit-learn 1.9.1 (versión fijada).
    """
    escala = StandardScaler().fit(X)  # μ y σ solo con la muestra de ajuste
    Xz, Xz_par = escala.transform(X), escala.transform(X_par)
    red = MLPRegressor(hidden_layer_sizes=C.CAPAS_OCULTAS, activation=C.ACTIVACION, solver="adam",
                       alpha=C.ALFA_L2, batch_size=C.TAMANO_LOTE, learning_rate_init=C.TASA_APRENDIZAJE,
                       shuffle=True, random_state=semilla)
    historial, mejor, mejor_red, espera = [], np.inf, None, 0
    for epoca in range(1, C.EPOCAS_MAX + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            red.partial_fit(Xz, r)
        tasa = float(red._optimizer.learning_rate_init)
        mae_par = float(mean_absolute_error(r_par, red.predict(Xz_par)))
        guardada = mae_par < mejor - C.MEJORA_MINIMA
        historial.append({"epoca": epoca, "perdida": float(red.loss_), "mae_parada": mae_par, "tasa": tasa,
                          "guardada": bool(guardada)})
        if guardada:
            mejor, mejor_red, espera = mae_par, copy.deepcopy(red), 0
            continue
        espera += 1
        if espera >= C.PACIENCIA:
            break
        if espera % C.REDUCIR_TRAS == 0:
            red._optimizer.learning_rate_init = max(tasa * C.FACTOR_TASA, C.TASA_MINIMA)
    return Pipeline([("escala", escala), ("mlp", mejor_red)]), historial


def corregir(modelo, X: np.ndarray, base: np.ndarray) -> np.ndarray:
    """ŷ = base + corrección del modelo."""
    return base + modelo.predict(X)


def parametros(modelo: Pipeline) -> int:
    red = modelo[-1]
    return int(sum(w.size for w in red.coefs_) + sum(b.size for b in red.intercepts_))
