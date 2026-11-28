# Dataset maestro y tablas por tarea

El dataset maestro es la versión ordenada de IDEAL. No depende de ningún algoritmo. Las tablas por
tarea (temperatura, electricidad y gas) se derivan de él y ya llevan el convenio temporal que evita
las fugas. Nada de esto se versiona en Git: se regenera con los comandos del `README.md`.

## Cadena de producción

```
ZIP original (32,3 GB, solo lectura)
  └─ extract.py / weather.py ── agregados a 15 min por sensor     data/interim/{room,household,weather}
       └─ master.py ─────────── dataset maestro por familia       data/master/
            └─ datasets.py ──── tablas por tarea                  data/tasks/{thermal,electricity,gas}/
```

Cada paso es determinista. Los manifiestos `manifest.jsonl` registran cada archivo leído: CRC,
lecturas leídas, descartadas y conservadas, primera y última marca de tiempo y versión del extractor.

## Rejilla temporal

- Intervalo *k* = [k·900, (k+1)·900) segundos UTC; columna `bin_start` = k·900.
- Una fila solo existe si hubo lecturas en ese intervalo. No se rellena ni se interpola nada.
- Las horas locales (Reino Unido, con cambio de horario) se calculan solo en las tablas por tarea
  (`hour_local`, `dow`, `month`).

### Cómo se agrega cada tipo de señal (aggregate.py)

| Tipo | Señales | Cálculo en el intervalo |
|------|---------|-------------------------|
| Instantánea | temperatura y humedad de estancia, sondas de caldera y radiador | `n`, `mean`, `min`, `max`, `last`, `last_offset_s` (segundos desde el inicio del intervalo hasta la última lectura) |
| Potencia | red (1 s), subcircuitos (5 s), aparatos | Energía `energy_wh` = ∫P dt por retención de orden cero, limitada a `max_hold_s` (10 s red, 30 s subcircuitos, 3720 s aparatos, que solo informan al cambiar). `covered_s` = segundos cubiertos. `max_w` = potencia máxima. Las potencias nunca se suman como si fueran energías. |
| Pulsos | gas | Suma de los Wh de los pulsos (`gas_wh`) |

Las escalas de IDEAL se aplican al leer (temperatura en décimas de °C → °C). Las lecturas con hora
inválida, no numéricas o que retroceden en el tiempo se descartan y se cuentan en el manifiesto.

## Tablas del maestro (`data/master/`)

### Estáticas (una fila por entidad)

`homes`, `rooms`, `sensors` y `appliances`. El diccionario completo (tipo, unidad, naturaleza y
fuente de cada variable) está en [`diccionario_tablas_estaticas.md`](diccionario_tablas_estaticas.md),
que genera `catalog.py`. Decisiones:

- Superficie en décimas de m² → m²; 0 se toma como desconocido. Altura en cm → m.
- `volume_m3` se deriva y es desconocido si falta un dato.
- Los totales de la vivienda son desconocidos si falta alguna estancia (no se suma una casa incompleta).
- **No se cargan** la tabla de personas ni los ingresos (datos personales que el problema no necesita).

### Series (una carpeta por familia y un archivo por vivienda)

| Familia | Columnas principales | Clave |
|---------|----------------------|-------|
| `room_climate` | `temp_{n,mean,min,max,last,last_offset_s}`, `hum_*` (si hay sensor), `temp_sensorid` | `homeid`, `roomid`, `bin_start` |
| `boiler` | `ch_flow_*`, `ch_return_*`, `hw_hot_*`, `hw_cold_*` con `mean`, `last` y `n` (ida y retorno de calefacción, agua caliente y fría) | `homeid`, `bin_start` |
| `radiators` | estadísticas instantáneas + `probe` (entrada o salida del radiador) | `homeid`, `roomid`, `sensorid`, `bin_start` |
| `electricity` | `mains_wh`, `mains_covered_s`, `mains_max_w`, `mains_n` | `homeid`, `bin_start` |
| `circuits` | `energy_wh`, `covered_s`, `max_w` + `circuit` | `homeid`, `sensorid`, `bin_start` |
| `appliances_power` | `energy_wh`, `covered_s`, `max_w` + `appliance` | `homeid`, `roomid`, `sensorid`, `bin_start` |
| `gas` | `gas_wh`, `gas_n` | `homeid`, `bin_start` |

### Meteorología y calidad

- `weather`: una fila por zona e intervalo, con la temperatura, la humedad y el viento (media, último
  valor y número de lecturas), la dirección del viento y el estado del cielo.
- `home_weather`: la zona de cada vivienda y `own_station_from_utc`, el momento desde el que su zona
  tiene datos. Antes de ese momento se usa Edimburgo, la única estación con datos de todo el periodo.
  Lo indica la columna `fallback_location`.
- `sensor_quality`: una fila por sensor, con la duración en días, los intervalos con dato, la
  cobertura y las anomalías.
- `extraction_log`: los manifiestos unidos.

## Tablas por tarea (`data/tasks/`)

### Convenio común

- El **instante de referencia** de una fila es el final del intervalo *k*. Las entradas solo usan
  intervalos ≤ *k*.
- Los **objetivos** están en intervalos posteriores.
- Las columnas `ctrl_*` y `phys_*` usan la calefacción y la temperatura exterior **medidas en el
  horizonte**: es el escenario del planificador, con la calefacción decidida y el tiempo previsto.
  `feature_columns(df, allow_control=False)` las excluye para los predictores que no deban conocer
  el futuro.
- Las pruebas `tests/test_datasets.py` lo comprueban con series trampa: la temperatura vale el número
  de intervalo, así que cualquier fuga aparece en la aritmética.

### `thermal`: temperatura de cada estancia

Una fila por estancia, instante de referencia (cada hora en punto: `ref_every_bins = 4`) y horizonte
`horizon_steps` ∈ {1, 2, 4} (15, 30 y 60 min).

|            Grupo            |                                                  Columnas                                                       |
|-----------------------------|-----------------------------------------------------------------------------------------------------------------|
| Estado                      | `temp_t0`, `temp_mean_t0`, `temp_lag1/2/4`, `hum_t0`                                                            |
| Exterior                    | `text_t0`, `text_lag4`                                                                                          |
| Calefacción (pasado)        | `heat_t0`, `heat_last_1h`, `heat_last_6h` (fracción en marcha según la regla de la caldera)                     |
| Calendario                  | `hour_local`, `dow`, `month`                                                                                    |
| Escenario (futuro conocido) | `ctrl_text_mean`, `ctrl_heat_mean`                                                                              |
| Referencias                 | `persistence`, `phys_prior` (física con los valores por defecto de la app), `phys_cal` (física con τ calibrada) |
| Objetivo                    | `target_temp`                                                                                                   |
| Control                     | `homeid`, `roomid`, `ref_utc`, `in_calibration_window`, `tau_cal_h`, `n_cooldowns`                              |

Reglas:

- **Calefacción en marcha**: temperatura de ida ≥ `flow_on_c` (40 °C, fijado con el histograma de
  entrenamiento y validación del EDA). Sin dato de caldera, el estado es desconocido (NaN) y la física
  no se calcula; nunca se supone apagada.
- Las estancias sin radiador tienen calefacción 0.
- Temperaturas fuera de los rangos válidos (`config/preparacion.json`) → NaN.

### `electricity` y `gas`: consumo de la vivienda

Una fila por vivienda y hora en punto.

|     Grupo      |                             Columnas (prefijo `elec_` o `gas_`)                                 |
|----------------|-------------------------------------------------------------------------------------------------|
| Consumo pasado | `*_t0_wh`, `*_last_1h_wh`, `*_last_24h_wh`, `*_same_15m_yesterday_wh`, `*_same_1h_yesterday_wh` |
| Contexto       | `text_t0`, `heat_last_1h`, `hour_local`, `dow`, `month`                                         |
| Objetivos      | `target_*_next_15m_wh`, `target_*_next_1h_wh`                                                   |

Reglas:

- **Electricidad**: un intervalo solo cuenta si `mains_covered_s` ≥ 90 % de 900 s. Con menos
  cobertura, la energía sería un mínimo, no el consumo real.
- **Gas**: no recibir pulsos puede significar consumo cero o un corte del registro. Se toma como 0
  solo cuando las estancias de esa vivienda enviaron lecturas en ese intervalo, es decir, cuando el
  sistema funcionaba. En los demás casos es NaN.
- Referencias triviales (no son aprendizaje automático): el mismo intervalo del día anterior y la
  persistencia.

## Formato y lectura

Parquet con compresión zstd, un archivo por vivienda. Para leer una tarea completa:
`pd.read_parquet("data/tasks/thermal")`. Para leer solo algunas columnas u horizontes, usar
`columns=` y `filters=`.