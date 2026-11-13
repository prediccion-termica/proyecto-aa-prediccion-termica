# Particiones: entrenamiento, validación y prueba

Archivo versionado: `splits/particiones.json`, junto con `splits/elegibilidad.csv`. Lo genera
`scripts/preparar_datos.py --pasos splits` y lo construye `ideal/splits.py`.

## Por qué se reparten viviendas completas

La pregunta del trabajo es si se generaliza **a viviendas que el modelo no ha visto**. Si filas de
una misma casa estuvieran a la vez en entrenamiento y en prueba, el modelo podría aprender las
particularidades de esa casa: su aislamiento, sus horarios, su termostato. Las métricas serían
optimistas. Por eso cada vivienda pertenece a un único conjunto.

## Elegibilidad

Solo se mira la **cantidad** de datos; ningún valor objetivo influye. Una vivienda es elegible si
cumple estas dos condiciones:

- al menos una estancia tiene ≥ 30 días de temperatura (`min_room_days`) con cobertura ≥ 50 %
  (`min_room_coverage`);
- la sonda de ida de la calefacción tiene ≥ 30 días (`min_boiler_days`). Sin ella no se sabe cuándo
  calienta la caldera.

Los umbrales están en `config/preparacion.json` y se copian en el manifiesto. Las viviendas no
elegibles aparecen en `not_eligible`, y `elegibilidad.csv` explica el motivo de cada una.

## Reparto

- 60 % entrenamiento, 20 % validación y 20 % prueba.
- Estratificado por tipo de instalación (`enhanced`/`standard`) y tipo de vivienda (piso o casa),
  para que los tres conjuntos se parezcan.
- En cada estrato, el método del mayor resto respeta las proporciones.
- Semilla fija: `20261021`. Con los mismos datos y la misma semilla, el reparto es idéntico
  (`tests/test_splits.py`).

Las cifras finales están en `counts` y `by_stratum` del manifiesto. El apartado de resultados de
`calidad.md` las resume.

## Ventana de calibración

La app calibra cada vivienda con una medición inicial. Para imitarlo, los primeros
**14 días** de datos de cada vivienda (`calibration_until_utc`) son los únicos que la física calibrada
puede usar para estimar su constante de tiempo τ. Esto también se aplica a validación y prueba.

**Todas las métricas se calculan después de esa ventana** (`in_calibration_window == False`).

## Reglas contra las fugas

1. **La prueba no se abre hasta la evaluación final.** Los scripts de este módulo no leen sus filas
   (`preparar_datos.py --pasos fisica` y `eda.py` las saltan).
   `evaluation.save_record` exige `allow_test=True` para guardar un resultado de prueba.
2. Toda elección (variables, filtros, umbrales como `flow_on_c`, hiperparámetros) se hace con
   entrenamiento y validación.
3. Las normalizaciones se ajustan solo con entrenamiento (`splits.fit_scaler`) y después se aplican
   a los demás conjuntos.
4. **Integridad:** el manifiesto incluye la huella SHA-256 de las listas de viviendas.
   `load_manifest` falla si alguien mueve una vivienda a mano.
5. Para cambiar las particiones (por ejemplo, si cambia la elegibilidad) hay que regenerarlas con el
   script, hacer commit del nuevo manifiesto y anotar el motivo. Los resultados anteriores dejan de
   ser comparables.

## Validación cruzada (si se necesitara)

El conjunto de validación es fijo. Si hiciera falta más estabilidad para elegir hiperparámetros, se
usaría validación cruzada **por grupos** (`GroupKFold` con `homeid`) solo dentro de entrenamiento y
validación. La prueba nunca entra.