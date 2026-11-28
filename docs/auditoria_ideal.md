# Auditoría de IDEAL: qué hay y qué no

Revisado el 21/10/2026 sobre los metadatos (`IDEAL_Dataset/metadata`), la documentación
(`IDEALdata.pdf`, `IDEALoverview.pdf`) y el listado completo de los tres ZIP de sensores, recorridos
en streaming sin extraerlos. Las cifras de series (cobertura, huecos, valores) están en
`calidad.md`, generado con los datos ya procesados.

## Contenido de los ZIP (listado completo)

|            ZIP interno           | Entradas | Tamaño .csv.gz | Lo que se usa |
|----------------------------------|----------|----------------|---------------|
| `household_sensors.zip`          | 1595     | 20,3 GB        | Electricidad general a 1 s (254), circuitos a 5 s (79, ampliadas), gas por pulsos (255), sondas de caldera a 12 s (≈ 250 × 4) y un archivo de meteorología |
| `room_and_appliance_sensors.zip` | 4825     | 18,1 GB        | Temperatura y humedad de estancia a 12 s (1958 cada una); radiadores (259 × 2), aparatos (≈ 220) y otras sondas en las ampliadas |
| `auxiliarydata.zip`              | 26097    | 9,3 GB         | Luz sin calibrar (8,6 GB, no se usa), batería, propagación horaria (útil para distinguir huecos de gas), lecturas anómalas y resúmenes horarios |

## Disponibilidad por variable

Naturaleza: **medido** (sensor), **declarado** (encuesta o técnico), **derivado** (calculado aquí),
**estimado** (supuesto con un valor de referencia), **desconocido** (debería existir pero falta en
algunas viviendas) y **no disponible** (IDEAL no lo tiene).

| Variable pedida | En IDEAL | Naturaleza | Dónde | Comentario |
|-----------------|----------|------------|-------|------------|
| Tipo de vivienda | Sí | declarado | home.hometype | Piso o casa |
| Superficie | Por estancia | declarado | room.floorarea (0,1 m²) | 106 estancias con 0 (sin dato); la vivienda completa solo en 155 de 255 |
| Volumen / dimensiones | Altura por estancia | declarado + derivado | room.height (cm) | Volumen = superficie × altura (derivado). **No hay largo ni ancho, ni posición** |
| Habitaciones y plantas | Sí | declarado | room.type, room.storey | Sin adyacencias: no se sabe qué estancia linda con cuál |
| Antigüedad | En bandas | declarado | home.build_era, new_build_year | Bandas de 10–50 años |
| Construcción (materiales, U) | **No** | no disponible | — | Solo la época (indirecta) |
| Paredes y ventanas | Número y existencia | declarado | room.externalwalls, externalwindows | Sin superficie de huecos ni tipo de vidrio |
| Ocupación | Declarada; presencia no | declarado | home.occupied_days/nights, residents | Sin sensor de presencia. La luz no calibrada o el uso de aparatos podrían dar una pista (derivado, no fiable) |
| Temperatura interior | Sí, cada estancia | medido | room temperature, 12 s, 0,1 °C | Algunas cajas marcadas como «temperatura imprecisa» por su posición (sensorbox) |
| Temperatura exterior | Sí, por zona | medido (estación) | weatherreading, 15 min | Cinco estaciones; Edimburgo cubre todo el periodo y las otras cuatro desde finales de 2017. Feeds 6–15 sin metadatos: excluidos |
| Humedad y meteorología | Sí | medido | humedad 12 s; viento, dirección, «conditions» | **Sin radiación solar** |
| Calefacción (sistema) | Sí, por diseño del estudio | declarado | criterio de selección | Gas con caldera combi y radiadores en todas. Además, chimeneas de gas (48), estufas eléctricas o de leña declaradas (calor no medido) |
| Calefacción (funcionamiento) | Indirecto | medido | sondas de ida y retorno de calefacción (12 s) | La caldera está en marcha para calefacción cuando sube la ida. Sin potencia térmica medida |
| Radiadores | Existencia por estancia; temperatura en ampliadas | declarado / medido | room.radiators, trvs; sondas de radiador (259 pares) | Sin potencia nominal del radiador |
| Equipos domésticos | Inventario | declarado | appliance, other_appliance | Tipo y cantidad, no potencia |
| Electricidad | Sí | medido | mains 1 s (potencia aparente, W) | Vivienda 223 sin datos de red (documentado) |
| Gas | Sí | medido | pulsos (Wh) | Una lectura tras un hueco acumula horas; la propagación horaria ayuda a distinguirlo |
| Consumo por aparato | Solo ampliadas | medido | enchufes medidores y circuitos | Lectura al cambiar o cada hora |
| Periodos de uso | Derivable | derivado | de los aparatos medidos y del agua caliente | No hay diario de actividades |
| Bomba de calor, aerotermia, suelo radiante, A/A | **No** | no disponible | excluidos por el criterio del estudio | Diferencia importante con la aplicación |

## Consecuencias para el modelo físico de la aplicación

- **Modelo multizona:** necesita adyacencias y superficies de muro. IDEAL no las da, así que no se
  puede construir la red de la vivienda sin inventarlas.
- **Modelo de una estancia (Newton) sí es aplicable por estancia:**
  - el volumen y la superficie vienen de los metadatos;
  - la capacidad sale de los presets ISO 13790 por superficie, como en la app (supuesto);
  - las pérdidas, de muros y ventanas exteriores con coeficientes orientativos (supuesto);
  - la calefacción se activa cuando la caldera calienta (sonda de ida) y la estancia tiene radiador.
- **La potencia de calefacción por estancia es desconocida:** la app supone 100 W/m² por defecto, y
  eso es un supuesto, no un dato.
- **Calibración** con el método de la app (tramos de enfriamiento libre con la calefacción apagada):
  se puede hacer con datos medidos y sin ML.