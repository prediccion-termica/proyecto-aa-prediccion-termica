# Primer experimento: MLP en el escenario F común

¿Mejora un perceptrón multicapa la predicción de la temperatura de una estancia dentro de 1 h frente a la persistencia y frente a un modelo lineal? Las entradas son solo lo medido hasta el instante de la predicción y que también existe en los datos de Madrid: temperatura interior y sus retardos, humedad, temperatura exterior, hora y mes. El modelo aprende el cambio de temperatura en la hora siguiente y se lo suma a la temperatura actual.

| Archivo | Qué hace |
|---|---|
| `configuracion.py` | Todos los parámetros del experimento: horizonte, variables, tamaño de la muestra e hiperparámetros |
| `datos.py` | Reparte las viviendas de entrenamiento en ajuste (117) y parada (30) y construye una muestra con el mismo número de filas por vivienda |
| `entrenar.py` | Ajusta el ridge (eligiendo α con las viviendas de parada) y el MLP con parada temprana por viviendas |
| `evaluar.py` | MAE, RMSE y sesgo por vivienda en validación, con intervalos de confianza por bootstrap de viviendas, y las figuras |
| `predecir.py` | Prueba manual del modelo guardado con valores introducidos a mano |

Se ejecutan en el orden `datos.py`, `entrenar.py` y `evaluar.py`. Los resultados se guardan en `resultados/`; en el repositorio solo se conservan `resumen_h4.csv` y `metricas_por_vivienda_h4.csv`, porque el resto se regenera.

Las pruebas están en `tests/test_modelo_mlp.py`.