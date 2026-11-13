# Fuente de datos: IDEAL Household Energy Dataset

Revisado el 21/10/2026 sobre los archivos descargados (`DS_10283_3647.zip`, 32,3 GB comprimidos, y
la carpeta `IDEAL_Dataset` con la documentación y los metadatos).

## Qué es

Datos de 255 viviendas de Edimburgo, los Lothians y el sur de Fife (Escocia, Reino Unido), recogidos
entre agosto de 2016 y el 30 de junio de 2018 (de 55 a 673 días por vivienda, 286 de media).

- **Todas las viviendas:**
  - electricidad general cada segundo (potencia aparente);
  - gas por pulsos;
  - temperatura, humedad y luz de cada estancia cada 12 segundos;
  - temperaturas de las tuberías de la caldera cada 12 segundos.
- **39 viviendas «ampliadas»:** además, aparatos con enchufe medidor, circuitos eléctricos (potencia
  real) y temperatura de entrada y salida de los radiadores.
- **Metadatos y encuestas:**
  - vivienda: tipo, época de construcción, residentes;
  - estancias: superficie, altura, muros y ventanas exteriores, radiadores;
  - aparatos y tarifas.
- **Meteorología** de cinco estaciones de la zona cada 15 minutos (Weather Underground).

**Criterio de selección del estudio:** calefacción de gas con caldera combi en la mayoría de las
estancias. El estudio excluyó las bombas de calor, el aire acondicionado, los acumuladores, la
ventilación con recuperación, la microgeneración y la recarga de vehículos eléctricos.

## Licencia (verificada en `00LICENSE.txt`)

**Creative Commons Attribution 4.0 (CC BY 4.0).** La sección 2 concede «reproduce and Share the
Licensed Material, in whole or in part» y «produce, reproduce, and Share Adapted Material». La
sección 3 obliga, al compartir, a:
- identificar a los autores;
- indicar si se modificó;
- enlazar la licencia.

| Uso | ¿Permitido? | Condición o comentario |
|---|---|---|
| Investigación académica (asignatura, artículo) | Sí | Citar las dos referencias de abajo |
| Compartir datos o derivados con una compañera | Sí | Con atribución e indicando que están procesados |
| Incluir datos en Git | Permitido por la licencia, **no recomendado** | Tamaño (decenas de GB) y repositorio en OneDrive: en Git van el código, los manifiestos y ejemplos sintéticos; los derivados se regeneran |
| Publicar un repositorio con derivados | Sí, con atribución | Mejor publicar el código de regeneración y enlazar el DOI |
| Producto comercial | La CC BY 4.0 no lo prohíbe | Con atribución. **Riesgo por revisar:** la meteorología procede de Weather Underground y puede tener condiciones propias de terceros (la licencia avisa de que otros derechos pueden limitar el uso) |

## Cómo citarlo (texto del propio dataset)

1. Pullinger, M., Kilgour, J., Goddard, N., Berliner, N., Webb, L., Dzikovska, M., Lovell, H.,
   Mann, J., Sutton, C., Webb, J., Zhong, M. (2021). *The IDEAL household energy dataset, electricity,
   gas, contextual sensor data and survey data for 255 UK homes.* Scientific Data, 8, 146.
   https://doi.org/10.1038/s41597-021-00921-y
2. Goddard, N., Kilgour, J., Pullinger, M., et al. (2021). *IDEAL Household Energy Dataset*
   [dataset]. University of Edinburgh, School of Informatics. https://doi.org/10.7488/ds/2836

El DOI del artículo se comprobó el 21/10/2026 en la ficha del dataset en Edinburgh DataShare
(handle 10283/3647), que lo enlaza como publicación relacionada.

## Privacidad y riesgos éticos

- **Datos anonimizados por el estudio:** sin nombres ni ubicación exacta; la zona se reduce a cinco
  áreas y una clase urbano-rural.
- **Datos personales que este trabajo no usa:** la tabla de personas (edad, sexo, empleo, estudios) y
  las bandas de ingresos. No hacen falta para predecir temperatura ni consumo, y reducen el riesgo de
  reidentificación al combinar variables.
- **Aviso:** los metadatos meteorológicos (`weatherfeed.csv`) contienen URL con una clave de API de
  Weather Underground. No se copian a ningún archivo del proyecto.
- **Sesgo de la muestra:** viviendas escocesas, con caldera de gas, ocupantes voluntarios con buena
  alfabetización digital e invierno oceánico. Las conclusiones no se extrapolan sin más a viviendas
  españolas ni a otros sistemas de calefacción (como los de la aplicación: bomba de calor o
  radiadores eléctricos). Hay que decirlo en el trabajo.