# Estudios complementarios (desarrollo posterior a la Entrega 2)

Esta carpeta recoge, de forma selectiva, experimentos de desarrollo hechos partiendo de la Entrega 2 (objetivo, ablaciones y Madrid con tres diferencias). **No se incluyen en el artículo final**: se conservan como registro del trabajo. El script `informe_complementario.py` también escribe las cifras del Gradient Boosting y de dos contrastes que sí cita el artículo. **No forman parte del protocolo principal** (`experimentos/ejecutar.py`) ni cambian sus modelos o resultados. La comparación con Gradient Boosting (Anexo F) está fuera de esta carpeta, en `experimentos/gradient_boosting.py`.

Los originales completos, con registros y comandos, están en el paquete `paquete_reproducible_20261124` (`proyecto/.trabajo/<experimento>/`; índice en `INDICE_EVIDENCIAS.md`, entradas E07–E10, E17, E19–E22). Las huellas SHA-256 del original y de la copia de cada fichero están en `PROCEDENCIA.csv`.

## Nomenclatura

| Nombre en la memoria | Qué aprende el modelo | Claves históricas en código y JSON |
|---|---|---|
| Predicción directa de temperatura | T(t+60) | `directo` |
| Predicción directa centrada | T(t+60) − media fija calculada solo en ajuste; la media se suma al reconstruir | `centrado` |
| MLP incremental o corrector de persistencia | T(t+60) − T(t); se suma T(t) al reconstruir | `incremental`; en el protocolo principal, `mlp`, `mlp_directo_F`, `mlp_directo_P` |
| MLP híbrido o corrector de la física | error de la física calibrada; se suma la física al reconstruir | `mlp_hibrido_F`, `mlp_hibrido_P` |

Las claves históricas no se renombran porque son columnas de CSV congelados, claves de JSON con huella SHA-256 y nombres de macros de la memoria. Solo cambian las etiquetas que ve el lector, en `experimentos/informe.py` (`NOMBRE`, `CORTO`) y en `informe_complementario.py`.

«Promedio de MAE entre semillas» significa que en cada vivienda se promedian los MAE de las redes entrenadas con distintas semillas. **No es un ensemble**, que promediaría las predicciones antes de medir el error. «Semilla oficial» es la red entrenada con la semilla del proyecto (20261021); es la que entra en las tablas principales.

## Qué hay y de dónde sale cada cifra

| Bloque | Afirmación de la memoria | Resultado | Figura | Sección |
|---|---|---|---|---|
| A. Objetivo | Directa 0,2705, directa centrada 0,2506, incremental 0,2464 °C (seis semillas, mismas filas). La centrada recupera ≈ 83 % de la brecha. Directa − incremental +0,0241 [0,0224; 0,0257], 0/50 | `e2_directo_…/resultados/evaluacion_contraste.json`, `e2_centrado_…/resultados/evaluacion_centrado.json` (`seis_semillas`) | `desarrollo_e2.png` | Anexo D; mención en 4.2 |
| B. Ablaciones | Sin humedad +0,00032 [−0,00027; 0,00103], 25/25; sin exterior −0,00158 [−0,00227; −0,00097], 38/12; sin retardos interiores +0,01079 [0,00898; 0,01351], 0/50 | `e2_ablacion_…/resultados/evaluacion_ablacion.json` (`variantes.*.conjunto`) | `desarrollo_e2.png` | Anexo D; mención en 4.2 |
| Referencia de A y B | Red de la Entrega 2 con techo de 120 épocas y seis semillas; las ablaciones comprueban que su modelo completo coincide con ella en todas las viviendas | `e2_epocas_…/resultados/` | — | (apoyo de A y B) |
| C. Madrid, cuatro medias | Persistencia 0,2122; Ridge 0,2142; MLP (promedio de MAE de seis semillas) 0,2566 °C; 182 426 referencias, 20 viviendas | `transferencia_madrid_…/resultados/evaluacion_transferencia.json` y `diferencias_h4_…/resultados/evaluacion_madrid_dif.json` | `figuras/F11_madrid_4niveles_vs_3dif.png` | 4.6 y Anexo E |
| C. Madrid, tres diferencias | Ridge 0,1805, MLP 0,1804 °C; MLP − Ridge −0,0001 [−0,0024; +0,0023], 10/10, inconcluso; ambos mejoran a la persistencia | `diferencias_h4_…/resultados/evaluacion_madrid_dif.json` (`resultados.todas`) | ídem | 4.6 y Anexo E |
| Prueba con otro protocolo | Tres diferencias en las 48 viviendas de prueba: MLP 0,2187, Ridge 0,2349, −0,0162 [−0,0210; −0,0122], 42/48 | `prueba_tres_diferencias/evaluacion.json` | — | Anexo E |

`figuras/F11_madrid_4niveles_vs_3dif.png` es la **versión corregida** de la F11 del paquete (pie con la formulación «inconcluso»); sus datos de trazado están al lado (`F11_datos_*.csv`). `F11.py` y su `manifiesto.json` se quedan en el paquete porque el manifiesto guarda rutas absolutas del equipo original.

Las cifras que cita el texto se generan, sin escribirlas a mano, con:

```bash
python -I experimentos/complementarios/informe_complementario.py
```

Este script escribe `entregas/entrega3_final/generado/cifras_complementarias.tex` y `generado/figuras/desarrollo_e2.png` (el panel A de la F08 del paquete, redibujado solo con las filas que cuenta la memoria). Solo lee resultados guardados y no reentrena nada. También recalcula, con el bootstrap de la memoria (`evaluacion.intervalo`: 2000 réplicas, semilla 20261021, viviendas ordenadas por identificador), dos contrastes nuevos a partir de resultados ya guardados:

- MLP de la semilla oficial actual frente al de la Entrega 2, en las mismas 50 viviendas y 2 238 527 filas del grupo común: 0,2482 → 0,2443 °C, −0,0039 [−0,0052; −0,0027], menor en 39 viviendas (−1,6 %). La persistencia y el Ridge coinciden exactamente con los de la Entrega 2, y el script lo comprueba antes de escribir. Fuentes: `modelo_mlp/resultados/metricas_por_vivienda_h4.csv` y `experimentos/resultados/validacion_por_vivienda.csv`.
- Madrid con el promedio de MAE de las cinco semillas del MLP del protocolo principal: 0,2234 °C; MLP − persistencia +0,0112 [−0,0017; +0,0254], 8/20, inconcluso; el Ridge obtiene menor MAE que ese promedio en las 20 viviendas. Fuente: `experimentos/resultados/madrid_por_vivienda.csv`. Con 1000 réplicas el IC es [−0,0014; +0,0249]; la conclusión no cambia y en todos los documentos se usa la versión de 2000 réplicas.

## Alcance

- A y B se hicieron en **validación** con el procedimiento de entrenamiento de la Entrega 2 (tasa fija, paciencia 6, techo de 120 épocas, semillas 20261021–20261026) y bootstrap emparejado de viviendas con 1000 réplicas. Son comparaciones de desarrollo: no son una confirmación independiente, no se repitieron con el MLP mejorado y sus MAE no se comparan con los del protocolo principal.
- C usa otra preparación de Madrid (cada valor se toma como media de su intervalo) y otras entradas (cuatro medias interiores o sus tres diferencias, sin humedad, exterior ni calendario). La segunda transferencia es exploratoria: se diseñó tras examinar la primera en las mismas viviendas. Sigue sin confirmarse qué estadística es el valor de Madrid y si la marca indica el inicio o el final del intervalo.
- La prueba de tres diferencias y la del protocolo principal son dos protocolos distintos sobre las mismas 48 viviendas reservadas, con filas, entradas y objetivo diferentes. Sus MAE no se comparan entre sí y no se usaron para elegir modelo.

## Cómo se reproducen (y qué insumos externos necesitan)

Los scripts son copias de los del paquete con las rutas adaptadas a esta carpeta (solo cambian las líneas de rutas; ver `PROCEDENCIA.csv`, columna `adaptado`). No se ha corregido nada más en ellos, aunque algunos importan módulos que no usan, para que sigan siendo comparables con el original. Los modelos (`.joblib`), las muestras y las tablas Parquet **no** están en el repositorio. Las rutas se indican con variables de entorno:

| Variable | Qué debe contener | Valor por defecto |
|---|---|---|
| `PAQ_TERMICO` | `processed/termico_v1` (un `home<id>.parquet` por vivienda) | `data/processed/termico_v1` |
| `COMP_TRABAJO` | una carpeta `.trabajo` con los experimentos que no se copian (`e2_repro_…`, `medias_h4_…`, `madrid_contrato_…`); por ejemplo, la de la copia anterior `proyecto-aa-prediccion-termica-main/.trabajo` | esta carpeta |
| `PAQ_ML` | una carpeta cuyo `modelo_mlp/resultados/` contenga la muestra histórica `muestra_h4.parquet` y `entrenamiento_h4.json` de la Entrega 2 | la raíz del repositorio (se generan con `modelo_mlp/datos.py` y `modelo_mlp/entrenar.py`) |

**Los scripts escriben en su propia carpeta `resultados/` y sobrescribirían los resultados históricos.** Para reproducir, hay que hacerlo en una copia del repositorio y comparar después con las huellas de `PROCEDENCIA.csv`. Ninguno escribe en `experimentos/resultados/` ni en `entregas/`. Solo `informe_complementario.py` escribe en `generado/`, con nombres propios (`cifras_complementarias.tex`, `desarrollo_e2.png`) que no coinciden con los del flujo principal.

Desde la raíz de una copia del repositorio, con las variables anteriores:

```bash
# A y B (entrenan 6 semillas por variante; no se han vuelto a ejecutar en esta integración)
python -I -B experimentos/complementarios/e2_epocas_20261122_231049/entrenar_presupuestos.py
python -I -B experimentos/complementarios/e2_epocas_20261122_231049/evaluar_presupuestos.py
python -I -B experimentos/complementarios/e2_directo_20261122_235521/entrenar_directo.py
python -I -B experimentos/complementarios/e2_directo_20261122_235521/evaluar_contraste.py
python -I -B experimentos/complementarios/e2_centrado_20261123_002313/directo_centrado.py
python -I -B experimentos/complementarios/e2_ablacion_20261123_003510/entrenar_ablacion.py
python -I -B experimentos/complementarios/e2_ablacion_20261123_003510/evaluar_ablacion.py

# C, cuatro medias en Madrid (solo evalúa modelos congelados; unos segundos)
COMP_TRABAJO=<copia anterior>/.trabajo python -I -B experimentos/complementarios/transferencia_madrid_20261123_184534/evaluar_transferencia.py
```

Comprobaciones hechas en esta integración (2026-11-30):

- Todos los scripts copiados se analizan sin errores de sintaxis, y `comun.py` de `e2_epocas` y `e2_directo` se importan sin errores y resuelven sus rutas dentro del repositorio.
- `evaluar_transferencia.py`, ejecutado desde aquí con `COMP_TRABAJO` apuntando a la copia anterior, reprodujo `metricas_por_vivienda.csv` y `diferencias_por_vivienda.csv` **byte a byte**. En `evaluacion_transferencia.json` solo cambiaron el tiempo de ejecución y la huella del propio script adaptado; se restauró el JSON histórico.
- Las tres ablaciones se recalcularon desde `diferencias_por_vivienda_ablacion.csv` con `modelo_mlp.evaluar.bootstrap_viviendas` (1000 réplicas, semilla 20261021, viviendas ordenadas): medias, IC y recuentos idénticos a los del JSON.

**No autónomo: tres diferencias en Madrid.** `diferencias_h4_…/evaluar_madrid_dif.py` verifica antes un `congelado.json` con rutas absolutas del equipo original y necesita los modelos y tablas de tres diferencias; ese `congelado.json` no se copia. Se conserva como código del método (`contrato_dif.py`, `evaluacion_comun.py`). La reproducción comprobada se hace desde el paquete, en su raíz:

```bash
python -I -B herramientas/reproducir_transferencia2.py <carpeta de salida> --sustituir-rooms
```

Reproduce las 182 426 filas, las métricas por vivienda (CSV idénticos byte a byte) y los contrastes con sus IC (`comprobacion/transferencia2_*/comprobaciones.csv` del paquete).

## Gradient Boosting (Anexo F)

```bash
python -I experimentos/gradient_boosting.py --datos <carpeta termico_v1>
```

Configuración fija: `GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1, loss="squared_error", subsample=1.0, random_state=20261021)`, las 12 entradas del grupo común, la muestra de ajuste del protocolo principal (200 070 filas de 117 viviendas) y el objetivo incremental. Se evalúa solo en las 50 viviendas de validación; las de prueba están bloqueadas en la lectura y `tests/test_gradient_boosting.py` lo comprueba.

Antes de publicar comparaciones, el script coteja con `experimentos/resultados/validacion_por_vivienda.csv` las viviendas, las filas de cada una (2 238 527 en total) y el MAE de persistencia por vivienda (diferencia máxima 8·10⁻¹⁷). El CSV archivado no guarda claves de filas, así que la identidad fila a fila no se comprueba; la huella de las claves queda en `registro.json` para el futuro. Si el cotejo falla, no se escribe ninguna comparación y el intento queda en `registro_rechazado.json`, sin tocar una ejecución válida anterior. Salidas: `experimentos/resultados/gradient_boosting/` y `entregas/entrega3_final/generado/tabla_gradient_boosting.tex`.

Resultado guardado: MAE 0,2868 °C [0,2616; 0,3141]; GB − persistencia −0,0151 [−0,0254; −0,0053], 37/50; GB − Ridge +0,0297 [0,0247; 0,0351], 1/50; GB − MLP +0,0425 [0,0345; 0,0510], 1/50.

## Discrepancias y decisiones

| Punto | Fuentes en conflicto | Decisión | Evidencia |
|---|---|---|---|
| Ablación del exterior | Las notas anteriores la resumían como «inconcluso» | Se corrige: quitar las dos temperaturas exteriores **mejoró** ligeramente el MAE (−0,00158 [−0,00227; −0,00097], 38/12; 5 de 6 semillas). La conclusión se limita a ese predictor, esas filas y ese entrenamiento | `e2_ablacion_…/resultados/evaluacion_ablacion.json`; recalculado desde `diferencias_por_vivienda_ablacion.csv` (diferencia = variante − completa) |
| Ablación de humedad | — | Inconclusa: +0,00032 [−0,00027; 0,00103], 25/25; 4 de 6 semillas empeoran. Efecto pequeño en cualquiera de los dos sentidos; la redundancia con las temperaturas es solo una hipótesis | ídem |
| Retardos interiores | — | Se conserva como evidencia del entrenamiento anterior: +0,01079 [0,00898; 0,01351], empeora en las 50 viviendas y en las 6 semillas. No se repitió con el MLP mejorado | ídem |
| IC del MLP − Ridge con cuatro medias (validación) | Notas: [−0,0114; −0,0052]; `evaluacion_ideal_dif.json`: [−0,0111; −0,0053] | Se mantiene como referencia la salida del experimento original, `medias_h4_…/resultados/evaluacion_medias.json`: −0,0080 [−0,0114; −0,0052], 40/50. Los valores por vivienda de los dos ficheros coinciden (diferencia máxima 1·10⁻¹⁶); el IC distinto se debe a que `evaluacion_ideal_dif.json` remuestrea las viviendas en otro orden. Con las viviendas ordenadas por identificador, 1000 réplicas y semilla 20261021, los datos del segundo fichero dan el mismo IC que el primero. No se usa en la memoria | Paquete, `proyecto/.trabajo/medias_h4_20261123_163331/` y `diferencias_h4_20261124_002100/`; `INDICE_FIGURAS.md` (F08) |
| Filas de Madrid | 182 434 (protocolo principal) frente a 182 426 (cuatro medias y tres diferencias) | Cada cifra se usa con su preparación. Las reglas de cambio de hora difieren: el protocolo principal descarta la hora repetida de octubre (`experimentos/madrid.py`); la preparación de cuatro medias descarta además 58 referencias cuya ventana cruza un cambio de hora. Los identificadores de vivienda no coinciden (1000–1019 frente a D01–D20) y no hay correspondencia archivada, así que la diferencia de 8 no se ha reconciliado vivienda a vivienda | `experimentos/resultados/madrid_por_vivienda.csv`; `diferencias_h4_…/resultados/metricas_por_vivienda_madrid.csv`; paquete, `madrid_contrato_…/resultados/preparacion_resumen.json` |
| Madrid, MLP con cinco semillas | 1000 frente a 2000 réplicas | Se usan 2000 réplicas, como el resto de la memoria: +0,0112 [−0,0017; +0,0254], 8/20, inconcluso; Ridge menor en 20/20. La semilla oficial (+0,0251, 5/20) se presenta aparte | `informe_complementario.py` → `cifras_complementarias.tex` |
| Híbridos | Notas: híbrido de 15 entradas (12 + predicción física, estado de calefacción y τ), 0,3064 / 0,2491 / 0,2475 °C | Son dos híbridos distintos y cada uno se cita con su protocolo. El de la memoria recibe las 12 entradas más 3 de calefacción (F) y además 2 del plan (P), con la física calibrada como base, y se evalúa en el grupo físico (49 viviendas de validación, 47 de prueba). El de desarrollo (paquete, E11–E13) usa el entrenamiento anterior y otras entradas. En los dos, el corrector de persistencia queda por delante dentro del mismo escenario | `experimentos/configuracion.py` (`VAR_F`, `VAR_P`); paquete, `INDICE_EVIDENCIAS.md` E11–E13 |
| Filas de validación en las notas | 2 238 527 frente a 2 261 744 | Son conjuntos distintos: 2 238 527 es el grupo común (última lectura); 2 261 744, la preparación de cuatro medias (media del intervalo) | `experimentos/resultados/validacion_por_vivienda.csv`; paquete, `INDICE_EVIDENCIAS.md` E19 |
| Mejora del MLP | — | 0,2482 → 0,2443 °C en las mismas filas (−1,6 %), atribuida al conjunto de cambios del entrenamiento: máximo de 200 épocas, paciencia de 15 y tasa de Adam a la mitad cada 5 épocas sin mejora. Se guarda la red de la época con menor MAE en parada; la paciencia solo decide cuándo parar | `experimentos/configuracion.py`, `experimentos/modelos.py`, `cifras_complementarias.tex` |
| Prueba de tres diferencias | — | Otro objetivo, otras entradas y otras filas elegibles sobre las mismas 48 viviendas. Se cita como otro protocolo y no se usa para elegir entre Ridge y MLP | `prueba_tres_diferencias/evaluacion.json` |
