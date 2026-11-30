"""
Configuración de los experimentos finales (Entrega 3). Todo lo que se puede cambiar está aquí.

Se fijó ANTES de ver ningún resultado de validación o de prueba. Las únicas decisiones que se toman con datos
(α del ridge y época de parada del MLP) se toman con las viviendas de PARADA, que son de entrenamiento.

Grupos de experimentos (cada grupo compara sus modelos sobre exactamente las mismas filas):

- «comun»: entradas que también existen en Madrid (interior, humedad, exterior, hora y mes). Es el experimento
  de la Entrega 2 con la optimización corregida, y el único modelo que se puede llevar a Madrid.
- «fisica»: filas donde el modelo físico se puede calcular (estancias con radiador y τ calibrada, calefacción
  conocida). Aquí se contrasta la pregunta central: ¿mejora la física si una red aprende su error?
  · Escenario F (pronóstico): solo información hasta el instante k; la física congela la calefacción y el
    exterior en sus valores de k (`base_physF_cal_c`).
  · Escenario P (planificador): además se conoce la calefacción que se va a aplicar en la próxima hora y la
    temperatura exterior prevista (aquí, la medida: es una previsión perfecta y por tanto una cota optimista).
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATASET = RAIZ / "data" / "processed" / "termico_v1"
PARTICIONES = RAIZ / "splits" / "particiones.json"
RESULTADOS = Path(__file__).resolve().parent / "resultados"
DATOS_MADRID = RAIZ / "data" / "external" / "madrid"
GENERADO_TEX = RAIZ / "entregas" / "entrega3_final" / "generado"

SEMILLA = 20261021        # la del proyecto: particiones, muestras y red oficial
SEMILLAS_EXTRA = 4        # redes adicionales por modelo para medir la variabilidad (5 en total)
HORIZONTE = 4             # pasos de 15 min: 1 h
OBJETIVO = "y_temp_c"

# --- Viviendas y muestras (igual que en la Entrega 2) ---
FRACCION_PARADA = 0.2
TAMANO_MUESTRA = 200_000
TAMANO_PARADA = 50_000

# --- Variables ---
VAR_COMUN = [
    "tin_t0_c", "tin_mean_t0_c", "tin_lag1_c", "tin_lag2_c", "tin_lag4_c",  # estado y tendencia interior
    "hum_t0_pct",                                                            # humedad relativa interior
    "ext_t0_c", "ext_lag4_c",                                                # exterior ahora y hace 1 h
    "t_hour_sin", "t_hour_cos", "t_month_sin", "t_month_cos",               # ciclos diario y anual
]
VAR_CALEFACCION = ["heat_t0", "heat_last_1h", "heat_last_6h"]  # calefacción deducida hasta k (pasado)
VAR_PLAN = ["ctrl_ext_mean_c", "ctrl_heat_mean"]               # lo que el planificador conoce de la próxima hora
VAR_F = VAR_COMUN + VAR_CALEFACCION
VAR_P = VAR_F + VAR_PLAN

FISICA_F = "base_physF_cal_c"   # física calibrada, calefacción y exterior congelados en k
FISICA_P = "base_phys_cal_c"    # física calibrada con la calefacción y el exterior de la próxima hora
FISICA_PREVIA = "base_phys_prior_c"  # física con los parámetros por defecto de la aplicación (escenario P)
PERSISTENCIA = "base_persist_c"

# Población de cada grupo: columnas que deben ser finitas (casos completos; no se imputa nada) y filtros.
POBLACIONES = {
    "comun": {"requeridas": [OBJETIVO, PERSISTENCIA] + VAR_COMUN, "solo_con_radiador": False},
    "fisica": {"requeridas": [OBJETIVO, PERSISTENCIA, FISICA_F, FISICA_P, FISICA_PREVIA] + VAR_P,
               "solo_con_radiador": True},
}

# Modelos de cada grupo: (nombre, tipo, base, variables). La predicción es  ŷ = base + corrección aprendida;
# en las referencias no hay corrección (ŷ = base).
#   · base = persistencia → el modelo aprende el cambio de temperatura en la hora (MLP «incremental» o corrector
#     de persistencia; las claves `mlp_directo_*` son históricas y se conservan en CSV, macros y tests).
#   · base = física       → el modelo aprende el error de la física (modelo «híbrido»).
MODELOS = {
    "comun": [
        ("persistencia", "referencia", PERSISTENCIA, None),
        ("ridge", "ridge", PERSISTENCIA, VAR_COMUN),
        ("mlp", "mlp", PERSISTENCIA, VAR_COMUN),
    ],
    "fisica": [
        ("persistencia", "referencia", PERSISTENCIA, None),
        ("fisica_previa_P", "referencia", FISICA_PREVIA, None),
        ("fisica_F", "referencia", FISICA_F, None),
        ("fisica_P", "referencia", FISICA_P, None),
        ("mlp_directo_F", "mlp", PERSISTENCIA, VAR_F),
        ("ridge_hibrido_F", "ridge", FISICA_F, VAR_F),
        ("mlp_hibrido_F", "mlp", FISICA_F, VAR_F),
        ("mlp_directo_P", "mlp", PERSISTENCIA, VAR_P),
        ("ridge_hibrido_P", "ridge", FISICA_P, VAR_P),
        ("mlp_hibrido_P", "mlp", FISICA_P, VAR_P),
    ],
}

# Comparaciones por pares fijadas de antemano (a − b; negativo = «a» se equivoca menos).
COMPARACIONES = {
    "comun": [("mlp", "persistencia"), ("ridge", "persistencia"), ("mlp", "ridge")],
    "fisica": [
        ("fisica_F", "persistencia"), ("fisica_P", "persistencia"), ("fisica_P", "fisica_previa_P"),
        ("mlp_hibrido_F", "fisica_F"),       # hipótesis principal, escenario F
        ("mlp_hibrido_P", "fisica_P"),       # hipótesis principal, escenario P
        ("mlp_hibrido_F", "mlp_directo_F"),  # ¿aporta la física?
        ("mlp_hibrido_P", "mlp_directo_P"),
        ("mlp_hibrido_F", "ridge_hibrido_F"),  # ¿aporta la no linealidad?
        ("mlp_hibrido_P", "ridge_hibrido_P"),
        ("mlp_hibrido_P", "mlp_hibrido_F"),  # ¿cuánto vale conocer el plan de la próxima hora?
        ("mlp_hibrido_F", "persistencia"), ("mlp_hibrido_P", "persistencia"),
    ],
}

# --- Ridge ---
RIDGE_ALFAS = [0.1, 1.0, 10.0, 100.0]

# --- MLP: arquitectura e hiperparámetros de la Entrega 2 ---
CAPAS_OCULTAS = (32, 16)
ACTIVACION = "relu"
ALFA_L2 = 1e-4
TAMANO_LOTE = 256
TASA_APRENDIZAJE = 1e-3
MEJORA_MINIMA = 1e-4  # K
# --- ... y la corrección de la optimización (la única novedad respecto a la Entrega 2) ---
EPOCAS_MAX = 200
PACIENCIA = 15        # épocas sin mejorar en parada antes de detenerse (antes 6)
REDUCIR_TRAS = 5      # cada 5 épocas sin mejorar, la tasa de Adam se multiplica por FACTOR_TASA
FACTOR_TASA = 0.5
TASA_MINIMA = 1e-5

# --- Evaluación ---
REPLICAS_BOOTSTRAP = 2000
# Episodios de calefacción para el análisis de errores (grupo «fisica»), según la calefacción de la última
# hora (pasado) y la de la próxima hora (plan): estable apagada, estable encendida o con cambio.
EPISODIOS = ("apagada", "encendida", "cambio")

# --- Madrid (experimento de transferencia) ---
ZENODO_REGISTRO = "20367908"
MADRID_LAT, MADRID_LON = 40.4168, -3.7038     # Puerta del Sol: una única serie exterior para las 20 viviendas
MADRID_INICIO, MADRID_FIN = "2019-05-01", "2020-11-30"
MADRID_CONFINAMIENTO = ("2020-03-14", "2020-06-21")  # estado de alarma (BOE 14/03/2020 – 21/06/2020)
MADRID_TEMPORADA_CALEFACCION = (11, 12, 1, 2, 3)     # meses
RANGO_T_INTERIOR = (0.0, 40.0)  # el mismo rango físico que en IDEAL
RANGO_HUMEDAD = (0.0, 100.0)
