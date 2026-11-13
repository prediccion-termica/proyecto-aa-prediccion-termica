"""
Configuración del primer experimento (escenario F común). Todos los parámetros que se pueden cambiar están aquí.

Qué hace: define rutas, semilla, horizonte, variables, tamaño de la muestra e hiperparámetros.
Qué recibe: nada (solo constantes).
Qué produce: nada; lo importan `datos.py`, `entrenar.py` y `evaluar.py`.
Papel: es el «contrato» del experimento en código. Si se cambia algo aquí, cambia el experimento y queda
registrado en el JSON de cada ejecución.
"""
from pathlib import Path

# --- Rutas (el dataset no se copia: se lee de data/processed/termico_v1) ---
ML = Path(__file__).resolve().parents[1]
DATASET = ML / "data" / "processed" / "termico_v1"
PARTICIONES = ML / "splits" / "particiones.json"
RESULTADOS = Path(__file__).resolve().parent / "resultados"

SEMILLA = 20261021  # la misma semilla del proyecto: particiones, muestra, MLP

# --- Problema ---
HORIZONTE = 4  # pasos de 15 min: 4 = predecir la temperatura dentro de 1 h (también admite 1 y 2)
OBJETIVO = "y_temp_c"  # temperatura interior medida al final del intervalo k+h (°C)
BASE = "base_persist_c"  # referencia sobre la que se aprende la corrección: persistencia T(k)
# El modelo aprende la CORRECCIÓN  Δ = y − T(k)  y predice  ŷ = T(k) + Δ̂.  En el híbrido final (escenarios F/P)
# la base será la física (base_physF_cal_c o base_phys_cal_c) y el modelo aprenderá el error de la física.

# Entradas del escenario F común: solo lo medido hasta el instante k y que Madrid también podría tener.
# Se quitan del contrato inicial tin_rate_15m_k, tin_rate_1h_k y ext_gap_t0_k porque son combinaciones
# lineales EXACTAS de otras entradas (T(k) − T(k−1), T(k) − T(k−4), T(k) − T_ext(k)): la primera capa del MLP
# y el ridge, que son lineales en las entradas, ya pueden formarlas, y solo añadirían colinealidad.
VARIABLES = [
    "tin_t0_c",       # temperatura interior al final de k (°C)
    "tin_mean_t0_c",  # media del intervalo k (°C): resume la tendencia dentro de los 15 min
    "tin_lag1_c",     # T(k−1)
    "tin_lag2_c",     # T(k−2)
    "tin_lag4_c",     # T(k−4), hace 1 h
    "hum_t0_pct",     # humedad relativa interior en k (%)
    "ext_t0_c",       # temperatura exterior de la estación de la zona en k (°C)
    "ext_lag4_c",     # temperatura exterior hace 1 h (°C)
    "t_hour_sin", "t_hour_cos",    # hora local en codificación cíclica (las 23:45 y las 00:00 quedan cerca)
    "t_month_sin", "t_month_cos",  # mes en codificación cíclica (estación)
]
# Columnas que deben ser finitas para admitir la fila (casos completos; no se imputa nada).
REQUERIDAS = [OBJETIVO, BASE] + VARIABLES

# --- Viviendas ---
FRACCION_PARADA = 0.2  # 20 % de las viviendas de ENTRENAMIENTO se apartan para la parada temprana

# --- Muestra de entrenamiento ---
TAMANO_MUESTRA = 200_000   # filas de ajuste, repartidas por igual entre viviendas (ver datos.py)
TAMANO_PARADA = 50_000     # filas de las viviendas apartadas para la parada temprana

# --- Ridge (referencia lineal) ---
RIDGE_ALFAS = [0.1, 1.0, 10.0, 100.0]  # se elige con las viviendas de parada, nunca con validación ni prueba

# --- MLP ---
CAPAS_OCULTAS = (32, 16)  # hipótesis inicial: 12 → 32 → 16 → 1 = 961 parámetros (≈ 200 filas por parámetro)
ACTIVACION = "relu"
ALFA_L2 = 1e-4            # penalización L2 de los pesos (regularización)
TAMANO_LOTE = 256
TASA_APRENDIZAJE = 1e-3   # Adam
EPOCAS_MAX = 60
PACIENCIA = 6             # épocas sin mejorar en las viviendas de parada antes de detenerse
MEJORA_MINIMA = 1e-4      # K: una mejora menor no cuenta

# --- Evaluación ---
REPLICAS_BOOTSTRAP = 1000  # remuestreo de VIVIENDAS para los intervalos de confianza