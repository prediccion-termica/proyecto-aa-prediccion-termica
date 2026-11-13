"""
Prueba manual del MLP del primer experimento (Entrega 2): predice la temperatura interior dentro de 1 h.

Qué hace: carga el MLP ya entrenado (con su StandardScaler, dentro del mismo Pipeline guardado por entrenar.py),
  pide las 10 magnitudes medidas, calcula la codificación cíclica de la hora y del mes exactamente como en la
  preparación de datos (scripts/entrega2.py) y aplica la MISMA ruta de predicción que la evaluación:
  ŷ = T(t) + Δ̂, con Δ̂ = mlp.predict(X) sobre las 12 variables de configuracion.VARIABLES en su orden.
Qué recibe: resultados/modelos_h4.joblib y, para avisar de entradas fuera del dominio, resultados/muestra_h4.parquet.
Qué produce: Δ̂ (K) y la temperatura prevista (°C) por pantalla. No entrena ni modifica nada.

Uso (desde la raíz del proyecto):
  .venv/Scripts/python.exe -I machine_learning/modelo_mlp/predecir.py            # pregunta los valores
  .venv/Scripts/python.exe -I machine_learning/modelo_mlp/predecir.py --ejemplo  # caso ilustrativo

Limitaciones: el modelo se entrenó con viviendas escocesas (IDEAL, 2016-2018) y sin información de calefacción;
  fuera de ese dominio la predicción no está validada. El ejemplo es ilustrativo, no una validación.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configuracion as C  # noqa: E402

MODELOS = C.RESULTADOS / f"modelos_h{C.HORIZONTE}.joblib"
MUESTRA = C.RESULTADOS / f"muestra_h{C.HORIZONTE}.parquet"

# Magnitudes que se piden (nombre de columna, texto, unidad). Hora y mes se convierten después a seno/coseno.
PREGUNTAS = [
    ("tin_t0_c", "Temperatura interior ahora, T(t)", "°C"),
    ("tin_mean_t0_c", "Media de la temperatura interior en los últimos 15 min", "°C"),
    ("tin_lag1_c", "Temperatura interior hace 15 min", "°C"),
    ("tin_lag2_c", "Temperatura interior hace 30 min", "°C"),
    ("tin_lag4_c", "Temperatura interior hace 1 h", "°C"),
    ("hum_t0_pct", "Humedad relativa interior ahora", "%"),
    ("ext_t0_c", "Temperatura exterior ahora", "°C"),
    ("ext_lag4_c", "Temperatura exterior hace 1 h", "°C"),
    ("t_hour_local", "Hora local (0-24, admite decimales: 22.5 = 22:30)", "h"),
    ("t_month", "Mes (1-12)", ""),
]

# Caso ilustrativo y físicamente coherente: noche de enero, estancia que se enfría con 5 °C fuera.
EJEMPLO = {"tin_t0_c": 19.5, "tin_mean_t0_c": 19.55, "tin_lag1_c": 19.6, "tin_lag2_c": 19.7, "tin_lag4_c": 19.9,
           "hum_t0_pct": 55.0, "ext_t0_c": 5.0, "ext_lag4_c": 5.6, "t_hour_local": 22.0, "t_month": 1}


def entradas(valores: dict) -> pd.DataFrame:
    """Valores medidos → tabla con las 12 variables del modelo, en el orden de configuracion.VARIABLES.

    La codificación cíclica es la de scripts/entrega2.py: hora h → sin/cos(2πh/24); mes m → sin/cos(2π(m−1)/12).
    """
    hora = float(valores["t_hour_local"]) % 24
    mes = int(valores["t_month"])
    if not 1 <= mes <= 12:
        raise ValueError("el mes debe estar entre 1 y 12")
    fila = {k: float(valores[k]) for k, _, _ in PREGUNTAS[:8]}
    fila["t_hour_sin"], fila["t_hour_cos"] = np.sin(2 * np.pi * hora / 24), np.cos(2 * np.pi * hora / 24)
    fila["t_month_sin"], fila["t_month_cos"] = np.sin(2 * np.pi * (mes - 1) / 12), np.cos(2 * np.pi * (mes - 1) / 12)
    return pd.DataFrame([fila])[C.VARIABLES]


def predecir(modelos: dict, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Misma ruta que evaluar.predicciones: Δ̂ = mlp(X) y ŷ = T(t) + Δ̂ (el Pipeline aplica su propio escalado)."""
    X = x[C.VARIABLES].to_numpy(float)
    delta = modelos["mlp"].predict(X)
    return delta, x["tin_t0_c"].to_numpy(float) + delta


def dominio() -> pd.DataFrame | None:
    """Percentiles 0,5 y 99,5 de cada magnitud en la muestra de AJUSTE (el dominio que vio el modelo)."""
    if not MUESTRA.exists():
        return None
    m = pd.read_parquet(MUESTRA, columns=["grupo"] + [k for k, _, _ in PREGUNTAS[:8]])
    return m[m.grupo == "ajuste"].drop(columns="grupo").quantile([0.005, 0.995])


def avisos(valores: dict, q: pd.DataFrame | None) -> list[str]:
    """Entradas fuera del intervalo central del 99 % del ajuste, y saltos físicamente raros."""
    out = []
    if q is not None:
        for k, texto, u in PREGUNTAS[:8]:
            lo, hi = q.loc[0.005, k], q.loc[0.995, k]
            if not lo <= valores[k] <= hi:
                out.append(f"{texto} = {valores[k]:g} {u}: fuera del 99 % central del entrenamiento [{lo:.1f}; {hi:.1f}]")
    else:
        out.append("No se encuentra la muestra de entrenamiento: no se puede comprobar el dominio.")
    if abs(valores["tin_t0_c"] - valores["tin_lag4_c"]) > 3:
        out.append("La temperatura interior cambia más de 3 K en 1 h: episodio poco frecuente en los datos.")
    if not 0 <= valores["hum_t0_pct"] <= 100:
        out.append("La humedad relativa debe estar entre 0 y 100 %.")
    return out


def preguntar() -> dict:
    valores = {}
    for k, texto, u in PREGUNTAS:
        while True:
            r = input(f"{texto}{f' ({u})' if u else ''}: ").strip().replace(",", ".")
            try:
                valores[k] = int(r) if k == "t_month" else float(r)
                break
            except ValueError:
                print("  Escribe un número.")
    return valores


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not MODELOS.exists():
        print(f"No existe {MODELOS}. Ejecuta antes entrenar.py (ver README.md).")
        return 1
    modelos = joblib.load(MODELOS)
    if list(modelos["variables"]) != C.VARIABLES or modelos["horizonte"] != C.HORIZONTE:
        print("El modelo guardado no corresponde al contrato actual de variables u horizonte.")
        return 1
    if "--ejemplo" in argv:
        print("Caso ilustrativo (no es una validación):")
        valores = EJEMPLO
        for k, texto, u in PREGUNTAS:
            print(f"  {texto}: {valores[k]} {u}")
    else:
        valores = preguntar()
    for a in avisos(valores, dominio()):
        print("AVISO:", a)
    delta, y = predecir(modelos, entradas(valores))
    print(f"\nCambio previsto en 1 h (Δ̂): {delta[0]:+.3f} K")
    print(f"Temperatura interior prevista dentro de 1 h: {y[0]:.2f} °C")
    print("Error absoluto medio del modelo en validación: 0,248 °C por vivienda (IDEAL, Escocia).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())