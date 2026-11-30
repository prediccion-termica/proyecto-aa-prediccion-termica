# Predicción térmica residencial con un modelo híbrido físico-neuronal

Proyecto final de **Aprendizaje Automático** (Grado en Ingeniería Matemática, Universidad Francisco de Vitoria, curso 2026–2027).

**Autores:** Sara Miguel Winterburn e Ignacio Ramos Nicolás.

## De qué trata

La aplicación Energía Inteligente, desarrollada en el Proyecto Integrador, predice la temperatura de cada estancia con la ley de enfriamiento de Newton, pero los parámetros de ese modelo son orientativos y no se habían contrastado de forma sistemática con mediciones reales. Con los datos del proyecto IDEAL (255 viviendas escocesas, de las que usamos las 245 con datos suficientes) medimos cuánto se equivoca y estudiamos si un perceptrón multicapa que aprende su error (modelo híbrido) mejora la predicción a una hora en viviendas no vistas, y si esa mejora se conserva en 20 viviendas de Madrid.

## Estado

|          Entrega          |                           Contenido                           |  Estado   |
|---------------------------|---------------------------------------------------------------|-----------|
| 1 · Propuesta (23/10)     | Pregunta, datos y diseño experimental                         | Entregada |
| 2 · Primer avance (13/11) | Limpieza de IDEAL y primer MLP frente a persistencia y ridge  | Entregada |
| 3 · Entrega final (30/11) | Modelo híbrido, evaluación en prueba y transferencia a Madrid | Entregada |

El artículo final está en `entregas/entrega3_final/Entrega3_Final.pdf`; su fuente es el LaTeX de esa carpeta (`articulo.tex`).

## Resultados principales

Evaluación única en las 48 viviendas de prueba (47 con física calculable), horizonte de 1 h. MAE medio por vivienda en °C, con IC del 95 % por bootstrap de viviendas:

|                   Modelo                    | Sin información futura (F) | Con la calefacción y el exterior de la próxima hora (P) |
|---------------------------------------------|----------------------------|---------------------------------------------------------|
| Persistencia                                | 0,286 [0,254; 0,317]       | 0,286 [0,254; 0,317]                                    |
| Física con los parámetros de la aplicación  | —                          | 1,469 [1,352; 1,590]                                    |
| Física calibrada                            | 0,276 [0,250; 0,303]       | 0,267 [0,242; 0,291]                                    |
| MLP híbrido (aprende el error de la física) | 0,251 [0,232; 0,271]       | 0,201 [0,187; 0,217]                                    |
| MLP incremental (corrige la persistencia)   | 0,234 [0,215; 0,254]       | **0,188** [0,174; 0,203]                                |

- El híbrido mejora a la física calibrada en los dos escenarios, así que la hipótesis no se rechaza. Pero el MLP incremental (corrector de persistencia, mismas entradas) es mejor que el híbrido en casi todas las viviendas: tal como está calibrada, la física no aporta a la red.
- El escenario P usa la calefacción y la temperatura exterior medidas de la próxima hora: es una cota optimista, no un pronóstico comparable al de F.
- En Madrid, sin reajustar nada, el ridge mejora a la persistencia un 12 %; el MLP empeora fuera de la temporada de calefacción, con temperaturas interiores que en Escocia son poco frecuentes.

## Estructura

|     Carpeta     |                                                      Contenido                                                                   |
|-----------------|----------------------------------------------------------------------------------------------------------------------------------|
| `ideal/`        | Lectura del ZIP de IDEAL sin descomprimirlo, agregación a 15 min, metadatos, meteorología, modelo físico, particiones y métricas |
| `scripts/`      | Preparación del dataset, análisis exploratorio y estudio del umbral de calefacción                                               |
| `modelo_mlp/`   | Primer experimento (Entrega 2): ridge y MLP con parada temprana por viviendas                                                    |
| `experimentos/` | Experimentos finales (Entrega 3): convergencia, modelo híbrido, prueba, Madrid, figuras y tablas del artículo                    |
| `experimentos/complementarios/` | Pruebas de desarrollo posteriores a la Entrega 2 y un estudio exploratorio de Madrid; no forman parte del artículo (ver su README) |
| `tests/`        | Pruebas con datos sintéticos (no necesitan IDEAL)                                                                                |
| `config/`       | Qué sensores se extraen                                                                                                          |
| `splits/`       | Particiones congeladas por vivienda (entrenamiento, validación y prueba)                                                         |
| `docs/`         | Fuente y licencia de los datos, dataset maestro, particiones, auditoría y figuras del análisis exploratorio                      |
| `entregas/`     | Documentos de cada entrega                                                                                                       |

Los datos no están en el repositorio: el ZIP original ocupa 32,3 GB y todo lo derivado se regenera con los pasos de abajo en la carpeta `data/`.

## Cómo reproducirlo

Requisitos: Python 3.13 o 3.14 y las dependencias de `requirements.txt`.

```bash
python -m venv .venv
.venv/Scripts/activate # en Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
python -I -m unittest discover -s tests -t tests
```

Para regenerar los datos hace falta el ZIP de IDEAL (`DS_10283_3647.zip`, Edinburgh DataShare, doi:10.7488/ds/2836) y su carpeta de metadatos. Desde la raíz del repositorio:

```bash
Z=ruta/a/DS_10283_3647.zip
M=ruta/a/IDEAL_Dataset/metadata
python -I ideal/weather.py --zip "$Z" --metadata "$M" --out data/interim/weather
python -I ideal/extract.py --zip "$Z" --inner room_and_appliance_sensors.zip --out data/interim/room --select config/seleccion_estancias.json --resume
python -I ideal/extract.py --zip "$Z" --inner household_sensors.zip --out data/interim/household --select config/seleccion_vivienda.json --resume
python -I scripts/preparar_datos.py --metadata "$M"
python -I scripts/entrega2.py --pasos dataset
```

La extracción es reanudable (`--resume`) y procesa el ZIP en flujo, así que funciona con menos de 1 GB de memoria libre. Tarda varias horas.

El primer experimento (Entrega 2) se reproduce con:

```bash
python -I modelo_mlp/datos.py       # muestra de ajuste y de parada
python -I modelo_mlp/entrenar.py    # ridge y MLP
python -I modelo_mlp/evaluar.py     # métricas en validación y figuras
```

Los experimentos finales (Entrega 3), en este orden:

```bash
python -I experimentos/ejecutar.py entrenar           # muestras, ridge y MLP (5 semillas), unos 15 min
python -I experimentos/ejecutar.py validacion         # las 50 viviendas de validación
python -I experimentos/ejecutar.py madrid             # transferencia a Madrid
python -I experimentos/ejecutar.py prueba --confirmo  # evaluación final, una sola vez
python -I experimentos/ejecutar.py informe            # figuras, tablas y cifras del artículo
```

Comparaciones suplementarias (no cambian los resultados principales ni abren la prueba):

```bash
python -I experimentos/gradient_boosting.py --datos <ruta a termico_v1>   # Gradient Boosting en validación (anexo F)
python -I experimentos/complementarios/informe_complementario.py          # cifras complementarias del artículo (Gradient Boosting, anexo D)
```

Para `madrid`, los dos ZIP del registro de Zenodo (`MADRID UHI.zip` y `MADRID UP.zip`) van en `data/external/madrid/`; la temperatura exterior se descarga sola de Open-Meteo.

### Qué se puede comprobar sin los datos

| Comprobación | Qué hace falta | Cómo |
|---|---|---|
| Pruebas del código (datos sintéticos) | Solo el repositorio | `python -I -m unittest discover -s tests -t tests` |
| Tablas, figuras y cifras del artículo a partir de los resultados guardados | Solo el repositorio | `python -I experimentos/ejecutar.py informe` y `python -I experimentos/complementarios/informe_complementario.py`: regeneran `entregas/entrega3_final/generado/` byte a byte |
| Cada cifra del artículo frente a los CSV por vivienda | Solo el repositorio | `python -I scripts/auditar_cifras.py`: recalcula medias, diferencias, recuentos e intervalos y los compara con las macros (resultado en `docs/trazabilidad_cifras.csv`) |
| Preparación de datos, entrenamiento, validación y Gradient Boosting | ZIP de IDEAL (32,3 GB) | Pasos de arriba |
| Transferencia a Madrid | ZIP de Zenodo y descarga de Open-Meteo | `python -I experimentos/ejecutar.py madrid` |
| Evaluación en prueba | — | Ya se hizo una vez; el código no permite repetirla |

Los resultados de `experimentos/resultados/` son las salidas guardadas de esos pasos. Regenerar el informe desde ellos comprueba las tablas y las cifras, no el entrenamiento: para eso hace falta volver a ejecutar los pasos con IDEAL.

## Decisiones principales

- **No se imputa nada.** Un dato que falta sigue faltando y la fila que lo necesita no se usa.
- **Solo se eliminan las lecturas imposibles**: en IDEAL, temperatura interior fuera de 0–40 °C y exterior fuera de −25 a 40 °C; en Madrid, además, humedad fuera de 0–100 %. Los valores extremos reales se conservan.
- **Las particiones son por vivienda completa**, porque las filas de una misma estancia están muy correlacionadas y lo que queremos medir es el error en viviendas nuevas.
- **Cada entrada usa solo información disponible en el instante de la predicción.** Las columnas con información del futuro llevan el prefijo `ctrl_` y solo se usan en el escenario de planificación.
- **El conjunto de prueba no se usa** para ninguna decisión. Se evaluó una única vez al final: el código comprueba que los modelos son los mismos que se validaron y no permite repetir la evaluación. 

## Datos

IDEAL Household Energy Dataset (Goddard et al., 2021), licencia CC BY 4.0. Viviendas de Madrid: Pérez González et al. (2026), Zenodo, doi:10.5281/zenodo.20367908, licencia CC BY 4.0. Temperatura exterior de Madrid: reanálisis ERA5 (Hersbach et al., 2020) servido por Open-Meteo, CC BY 4.0. 
