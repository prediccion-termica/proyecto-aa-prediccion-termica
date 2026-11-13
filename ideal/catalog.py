"""
Catálogo del dataset maestro: metadatos de IDEAL normalizados (viviendas, estancias, sensores, aparatos)
con unidades del SI, ausentes explícitos y la procedencia de cada campo.

Fuente: carpeta `metadata/` de `metadata_and_surveys.zip` (IDEAL, CC BY 4.0). Solo lectura.

Decisiones (justificadas en docs/dataset_maestro.md):
- Sin datos personales: no se usan `person.csv` ni las bandas de ingresos; no hacen falta para predecir
  temperatura o consumo y el propio estudio los anonimizó.
- Las URL de `weatherfeed.csv` llevan una clave de API de Weather Underground: no se copian.
- Un 0 en `floorarea` o `residents` es «sin dato» según la documentación o por imposibilidad física:
  pasa a NA. Nada se rellena.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Naturaleza de cada variable (requisito del autor: distinguir medido, declarado, derivado…).
MEDIDO = "medido"  # sensor
DECLARADO = "declarado"  # encuesta o visita de instalación (lo dice el participante o el técnico)
DERIVADO = "derivado"  # calculado aquí a partir de otros campos
IDENTIFICADOR = "identificador"


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str
    unit: str
    nature: str
    source: str
    description: str


# Diccionario de las tablas estáticas. Es la única fuente: la documentación se genera desde aquí.
FIELDS: dict[str, list[Field]] = {
    "homes": [
        Field("homeid", "int32", "", IDENTIFICADOR, "home.csv", "Identificador de la vivienda"),
        Field("install_type", "category", "", DECLARADO, "home.csv", "standard o enhanced (instalación ampliada: radiadores, circuitos, aparatos)"),
        Field("location", "category", "", DECLARADO, "home.csv", "Zona (5 valores); enlaza con la estación meteorológica"),
        Field("hometype", "category", "", DECLARADO, "home.csv", "house_or_bungalow o flat"),
        Field("build_era", "category", "", DECLARADO, "home.csv", "Época de construcción (bandas)"),
        Field("new_build_year", "Int16", "año", DECLARADO, "home.csv", "Año de construcción si es 2002 o posterior"),
        Field("residents", "Int8", "personas", DECLARADO, "home.csv", "Residentes al instalar (0 en origen = sin dato → NA)"),
        Field("occupied_days", "Int8", "días/semana", DECLARADO, "home.csv", "Días por semana con la vivienda ocupada de día"),
        Field("occupied_nights", "Int8", "noches/semana", DECLARADO, "home.csv", "Noches por semana con la vivienda ocupada"),
        Field("entry_floor", "category", "", DECLARADO, "home.csv", "Planta de la puerta de entrada (numeración británica)"),
        Field("urban_rural_class", "Int8", "1–8", DECLARADO, "home.csv", "Clasificación urbano-rural escocesa 2016"),
        Field("n_rooms", "Int16", "estancias", DERIVADO, "room.csv", "Número de estancias descritas"),
        Field("floor_area_m2", "float64", "m²", DERIVADO, "room.csv", "Suma de superficies conocidas (NA si alguna falta)"),
        Field("volume_m3", "float64", "m³", DERIVADO, "room.csv", "Suma de superficie × altura (NA si alguna falta)"),
        Field("n_storeys", "Int8", "plantas", DERIVADO, "room.csv", "Plantas distintas con estancias"),
        Field("n_radiator_rooms", "Int16", "estancias", DERIVADO, "room.csv", "Estancias con al menos un radiador"),
        Field("has_gasfire", "boolean", "", DECLARADO, "appliance.csv", "Tiene chimenea de gas (calor no medido por la caldera)"),
        Field("has_electric_heater", "boolean", "", DECLARADO, "appliance.csv + other_appliance.csv", "Tiene estufa eléctrica"),
        Field("has_woodburning_stove", "boolean", "", DECLARADO, "appliance.csv", "Tiene estufa de leña"),
    ],
    "rooms": [
        Field("roomid", "int32", "", IDENTIFICADOR, "room.csv", "Identificador de la estancia"),
        Field("homeid", "int32", "", IDENTIFICADOR, "room.csv", "Vivienda"),
        Field("room_type", "category", "", DECLARADO, "room.csv", "Tipo (bedroom, livingroom, kitchen…)"),
        Field("storey", "Int8", "planta", DECLARADO, "room.csv", "Planta (0 = baja)"),
        Field("floor_area_m2", "float64", "m²", DECLARADO, "room.csv", "Superficie (décimas de m² en origen; 0 = sin dato → NA)"),
        Field("height_m", "float64", "m", DECLARADO, "room.csv", "Altura media (cm en origen)"),
        Field("volume_m3", "float64", "m³", DERIVADO, "room.csv", "Superficie × altura"),
        Field("external_walls", "Int8", "muros", DECLARADO, "room.csv", "Número de muros exteriores"),
        Field("external_windows", "boolean", "", DECLARADO, "room.csv", "Tiene ventanas al exterior"),
        Field("external_doors", "boolean", "", DECLARADO, "room.csv", "Tiene puertas al exterior"),
        Field("has_radiators", "boolean", "", DECLARADO, "room.csv", "Tiene uno o más radiadores"),
        Field("trvs", "category", "", DECLARADO, "room.csv", "Válvulas termostáticas: All, Some, None o NA"),
        Field("has_main_thermostat", "boolean", "", DECLARADO, "room.csv", "Contiene el termostato principal"),
        Field("windows_openable", "boolean", "", DECLARADO, "room.csv", "Ventanas que se pueden abrir"),
        Field("clothes_drying", "category", "", DECLARADO, "room.csv", "Se seca ropa: never, sometimes, often, unknown"),
    ],
    "sensors": [
        Field("sensorid", "int64", "", IDENTIFICADOR, "sensor.csv", "Identificador del sensor"),
        Field("sensorboxid", "int64", "", IDENTIFICADOR, "sensor.csv", "Caja de sensores"),
        Field("homeid", "Int32", "", IDENTIFICADOR, "room.csv", "Vivienda (por la estancia)"),
        Field("roomid", "Int32", "", IDENTIFICADOR, "sensor.csv", "Estancia"),
        Field("sensor_type", "category", "", IDENTIFICADOR, "sensor.csv", "temperature, humidity, clamp_temperature, electric, gas, power…"),
        Field("unit", "category", "", IDENTIFICADOR, "sensor.csv", "Unidad en origen (0.1C, 1W, 1Wh…)"),
        Field("sensorbox_type", "category", "", IDENTIFICADOR, "sensorbox.csv", "room, clamp, electric, gas, plug_monitor, subcircuit_monitor…"),
        Field("function", "category", "", IDENTIFICADOR, "sensorbox.csv", "Función (instalación ampliada): Radiator, PipeClamp, Heater…"),
        Field("clamp1_pipe", "category", "", DECLARADO, "sensorbox.csv", "Tubería de la sonda 1 (CH Flow, CH Return, Hot, Cold, RadiatorInput…)"),
        Field("clamp2_pipe", "category", "", DECLARADO, "sensorbox.csv", "Tubería de la sonda 2"),
        Field("subcircuit_type", "category", "", DECLARADO, "sensor.csv", "Circuito eléctrico medido (mains, shower, cooker…)"),
        Field("applianceid", "Int64", "", IDENTIFICADOR, "sensorbox.csv", "Aparato monitorizado (0 en origen → NA)"),
        Field("status", "category", "", DECLARADO, "sensor.csv", "active, offline, faulty"),
        Field("temperature_inaccurate", "boolean", "", DECLARADO, "sensorbox.csv", "El técnico avisó de que la temperatura puede ser imprecisa por su posición"),
        Field("on_main_thermostat", "boolean", "", DECLARADO, "sensorbox.csv", "Caja junto al termostato principal"),
        Field("height_from_floor_cm", "Int16", "cm", DECLARADO, "sensorbox.csv", "Altura de la caja"),
        Field("has_trv", "boolean", "", DECLARADO, "sensorbox.csv", "El radiador tiene válvula termostática (sondas de radiador)"),
    ],
    "appliances": [
        Field("applianceid", "int64", "", IDENTIFICADOR, "appliance.csv", "Identificador"),
        Field("homeid", "int32", "", IDENTIFICADOR, "appliance.csv", "Vivienda"),
        Field("roomid", "Int32", "", IDENTIFICADOR, "appliance.csv", "Estancia"),
        Field("appliance_class", "category", "", DECLARADO, "appliance.csv", "heating, water, food, other"),
        Field("power_type", "category", "", DECLARADO, "appliance.csv", "gas, electric, other_fuel"),
        Field("appliance_type", "category", "", DECLARADO, "appliance.csv", "kettle, fridgefreezer, gasfire…"),
        Field("number", "Int16", "unidades", DECLARADO, "appliance.csv", "Cantidad"),
    ],
}


def _bool(series: pd.Series) -> pd.Series:
    return series.map({1: True, 0: False, True: True, False: False}).astype("boolean")


def _nonneg(series: pd.Series, zero_is_missing: bool) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return s.mask(s < 0).mask((s == 0) if zero_is_missing else False)


def build_catalog(metadata_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Lee los CSV de metadatos y devuelve las tablas estáticas del dataset maestro."""
    m = Path(metadata_dir)
    home = pd.read_csv(m / "home.csv")
    room = pd.read_csv(m / "room.csv")
    sensor = pd.read_csv(m / "sensor.csv")
    box = pd.read_csv(m / "sensorbox.csv")
    appliance = pd.read_csv(m / "appliance.csv")
    other = pd.read_csv(m / "other_appliance.csv")

    rooms = pd.DataFrame(
        {
            "roomid": room.roomid.astype("int32"),
            "homeid": room.homeid.astype("int32"),
            "room_type": room.type.astype("category"),
            "storey": pd.to_numeric(room.storey, errors="coerce").astype("Int8"),
            "floor_area_m2": _nonneg(room.floorarea, zero_is_missing=True) / 10.0,
            "height_m": _nonneg(room.height, zero_is_missing=True) / 100.0,
            "external_walls": pd.to_numeric(room.externalwalls, errors="coerce").astype("Int8"),
            "external_windows": _bool(room.externalwindows),
            "external_doors": _bool(room.externaldoors),
            "has_radiators": _bool(room.radiators),
            "trvs": room.trvs.astype("category"),
            "has_main_thermostat": _bool(room.thermostat),
            "windows_openable": _bool(room.windowsopen),
            "clothes_drying": room.clothesdrying.astype("category"),
        }
    )
    rooms.insert(rooms.columns.get_loc("height_m") + 1, "volume_m3", rooms.floor_area_m2 * rooms.height_m)

    # Agregados por vivienda: si falta la superficie de alguna estancia, el total es NA (no se inventa).
    g = rooms.groupby("homeid")
    per_home = pd.DataFrame(
        {
            "n_rooms": g.size().astype("Int16"),
            "floor_area_m2": g.floor_area_m2.sum(min_count=1).where(g.floor_area_m2.count() == g.size()),
            "volume_m3": g.volume_m3.sum(min_count=1).where(g.volume_m3.count() == g.size()),
            "n_storeys": g.storey.nunique().astype("Int8"),
            "n_radiator_rooms": g.has_radiators.sum().astype("Int16"),
        }
    )
    types = appliance.groupby("homeid").appliancetype.agg(set)
    other_names = other.groupby("homeid").appliance_name.agg(set)
    homes = pd.DataFrame(
        {
            "homeid": home.homeid.astype("int32"),
            "install_type": home.install_type.astype("category"),
            "location": home.location.astype("category"),
            "hometype": home.hometype.astype("category"),
            "build_era": home.build_era.astype("category"),
            "new_build_year": pd.to_numeric(home.new_build_year, errors="coerce").astype("Int16"),
            "residents": _nonneg(home.residents, zero_is_missing=True).astype("Int8"),
            "occupied_days": pd.to_numeric(home.occupied_days, errors="coerce").astype("Int8"),
            "occupied_nights": pd.to_numeric(home.occupied_nights, errors="coerce").astype("Int8"),
            "entry_floor": home.entry_floor.astype("category"),
            "urban_rural_class": pd.to_numeric(home.urban_rural_class, errors="coerce").astype("Int8"),
        }
    ).merge(per_home, left_on="homeid", right_index=True, how="left")
    has = lambda kinds, table: homes.homeid.map(lambda h: bool(table.get(h, set()) & kinds)).astype("boolean")  # noqa: E731
    homes["has_gasfire"] = has({"gasfire"}, types)
    homes["has_electric_heater"] = (has({"electricheater"}, types) | has({"electric_heater"}, other_names)).astype("boolean")
    homes["has_woodburning_stove"] = has({"woodburningstove"}, types)

    b = box.set_index("sensorboxid")
    sensors = pd.DataFrame(
        {
            "sensorid": sensor.sensorid.astype("int64"),
            "sensorboxid": sensor.sensorboxid.astype("int64"),
            "roomid": pd.to_numeric(sensor.roomid, errors="coerce").astype("Int32"),
            "sensor_type": sensor.type.astype("category"),
            "unit": sensor.unit.astype("category"),
            "subcircuit_type": sensor.subcircuit_type.astype("category"),
            "status": sensor.status.astype("category"),
        }
    )
    joined = sensors.sensorboxid.map
    sensors["homeid"] = sensors.roomid.map(rooms.set_index("roomid").homeid).astype("Int32")
    sensors["sensorbox_type"] = joined(b.sensorbox_type).astype("category")
    sensors["function"] = joined(b.function).astype("category")
    sensors["clamp1_pipe"] = joined(b.clamp1pipe).astype("category")
    sensors["clamp2_pipe"] = joined(b.clamp2pipe).astype("category")
    sensors["applianceid"] = pd.to_numeric(joined(b.applianceid), errors="coerce").mask(lambda s: s == 0).astype("Int64")
    sensors["temperature_inaccurate"] = _bool(joined(b.temperatureInaccuracy))
    sensors["on_main_thermostat"] = _bool(joined(b.onMainThermostat))
    sensors["height_from_floor_cm"] = pd.to_numeric(joined(b.heightfromfloor), errors="coerce").astype("Int16")
    sensors["has_trv"] = _bool(joined(b.hasTRV))
    sensors = sensors[[f.name for f in FIELDS["sensors"]]]

    appliances = pd.DataFrame(
        {
            "applianceid": appliance.applianceid.astype("int64"),
            "homeid": appliance.homeid.astype("int32"),
            "roomid": pd.to_numeric(appliance.roomid, errors="coerce").astype("Int32"),
            "appliance_class": appliance.applianceclass.astype("category"),
            "power_type": appliance.powertype.astype("category"),
            "appliance_type": appliance.appliancetype.astype("category"),
            "number": pd.to_numeric(appliance.number, errors="coerce").astype("Int16"),
        }
    )
    return {"homes": homes[[f.name for f in FIELDS["homes"]]], "rooms": rooms[[f.name for f in FIELDS["rooms"]]], "sensors": sensors, "appliances": appliances}


def dictionary_markdown() -> str:
    """Diccionario de variables de las tablas estáticas, en Markdown (se genera, no se escribe a mano)."""
    out = ["# Diccionario de variables: tablas estáticas", "", "Generado por `ideal/catalog.py`. Naturaleza: medido, declarado, derivado o identificador.", ""]
    for table, fields in FIELDS.items():
        out += [f"## {table}", "", "| Variable | Tipo | Unidad | Naturaleza | Fuente | Descripción |", "|---|---|---|---|---|---|"]
        out += [f"| `{f.name}` | {f.dtype} | {f.unit} | {f.nature} | {f.source} | {f.description} |" for f in fields]
        out.append("")
    return "\n".join(out)