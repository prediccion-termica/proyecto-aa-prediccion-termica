# Predicción térmica residencial con un modelo híbrido físico-neuronal

Proyecto final de **Aprendizaje Automático** (Grado en Ingeniería Matemática, Universidad Francisco de Vitoria, curso 2026–2027).

**Autores:** Sara Miguel Winterburn e Ignacio Ramos Nicolás.

## De qué trata

Una aplicación de planificación energética desarrollada en Proyecto Integrador II predice la temperatura de cada estancia con la ley de enfriamiento de Newton, pero ese modelo nunca se ha comparado con mediciones reales. En este proyecto usamos los datos del proyecto IDEAL (255 viviendas de Escocia) para medir cuánto se equivoca y estudiar si un perceptrón multicapa puede corregirlo. Después evaluaremos si esa corrección sirve también en 20 viviendas de Madrid.

## Estado

| Entrega | Contenido | Estado |
|---|---|---|
| 1 · Propuesta (23/10) | Pregunta, datos y diseño experimental | Entregada |
| 2 · Primer avance (13/11) | Limpieza de IDEAL y primer MLP frente a persistencia y ridge | Entregada |
| 3 · Entrega final (30/11) | Modelo híbrido, transferencia a Madrid y evaluación en prueba | En curso |

Primeros resultados (horizonte de 1 h, 50 viviendas de validación que el modelo no ha visto):

| Modelo | MAE medio por vivienda (°C) | IC 95 % |
|---|---|---|
| Persistencia | 0,302 | [0,269; 0,337] |
| Ridge | 0,257 | [0,235; 0,280] |
| MLP 12-32-16-1 | 0,248 | [0,227; 0,270] |

Las 48 viviendas de prueba no se han usado todavía.

## Estructura

| Carpeta | Contenido |
|---|---|
| `ideal/` | Lectura del ZIP de IDEAL sin descomprimirlo, agregación a 15 min, metadatos, meteorología, modelo físico, particiones y métricas |
| `scripts/` | Preparación del dataset, análisis exploratorio y estudio del umbral de calefacción |
| `modelo_mlp/` | Primer experimento: ridge y MLP con parada temprana por viviendas |
| `tests/` | Pruebas con datos sintéticos (no necesitan IDEAL) |
| `config/` | Qué sensores se extraen |
| `splits/` | Particiones congeladas por vivienda (entrenamiento, validación y prueba) |
| `docs/` | Fuente y licencia de los datos, dataset maestro, particiones, auditoría y figuras |
| `entregas/` | Documentos de cada entrega |

Los datos no están en el repositorio: el ZIP original ocupa 32,3 GB y todo lo derivado se regenera con los pasos de abajo en la carpeta `data/`.

## Cómo reproducirlo

Requisitos: Python 3.13 y las dependencias de `requirements.txt`.

```bash
python -m venv .venv
.venv/Scripts/activate          # en Linux o macOS: source .venv/bin/activate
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

El experimento del MLP se ejecuta en tres pasos:

```bash
python -I modelo_mlp/datos.py       # muestra de ajuste y de parada
python -I modelo_mlp/entrenar.py    # ridge y MLP
python -I modelo_mlp/evaluar.py     # métricas en validación y figuras
```

## Decisiones principales

- **No se imputa nada.** Un dato que falta sigue faltando y la fila que lo necesita no se usa.
- **Solo se eliminan las lecturas imposibles** (más de 40 °C dentro de una vivienda, humedad fuera de 0–100 %). Los valores extremos reales se conservan.
- **Las particiones son por vivienda completa**, porque las filas de una misma estancia están muy correlacionadas y lo que queremos medir es el error en viviendas nuevas.
- **Cada entrada usa solo información disponible en el instante de la predicción.** Las columnas con información del futuro llevan el prefijo `ctrl_` y solo se usan en el escenario de planificación.
- **El conjunto de prueba no se usa** para ninguna decisión y se evaluará una única vez al final.

## Uso de herramientas de IA

Hemos usado Claude Code (Anthropic, Claude Opus 5.5) y, en módulos concretos, Codex (OpenAI) como asistentes para limpiar el dataset y comprobar que nuestras ideas y procedimientos eran los correctos. El detalle está en `docs/uso_ia.md`.

## Datos

IDEAL Household Energy Dataset (Goddard et al., 2021), licencia CC BY 4.0. Viviendas de Madrid: Pérez González et al. (2026), Zenodo, doi:10.5281/zenodo.20367908, licencia CC BY 4.0. Más detalles en `docs/fuente_y_licencia.md`.