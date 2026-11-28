"""
Transferencia a Madrid: ¿sirven en viviendas españolas los modelos entrenados en Escocia?

Datos: Pérez González et al. (2026), 20 viviendas plurifamiliares de Madrid, Zenodo doi:10.5281/zenodo.20367908,
CC BY 4.0. Temperatura y humedad del salón cada 15 min (hora local), de mayo de 2019 a junio de 2020 en casi
todas. No hay temperatura exterior, estado de la calefacción ni geometría, así que:
- solo se puede aplicar el grupo «comun» (sin calefacción ni física): el modelo híbrido no es transferible;
- la temperatura exterior se toma de la reanálisis ERA5 servida por Open-Meteo (dominio público / CC BY 4.0),
  en un único punto de Madrid para las 20 viviendas.

Construcción de las filas (la misma definición que en IDEAL, `ideal/datasets.py`):
- instante de referencia t (en punto, cada hora, en UTC); entradas medidas hasta t; objetivo T(t + 1 h);
- T(t), T(t − 15 min), T(t − 30 min), T(t − 1 h); la «media del intervalo» no existe con una lectura cada 15 min
  y se aproxima por (T(t) + T(t − 15 min)) / 2 (media de una evolución lineal dentro del intervalo);
- hora y mes locales (Europe/Madrid), en codificación cíclica;
- se descartan las lecturas fuera de rango (0–40 °C, 0–100 %) y la hora repetida del cambio de hora de octubre
  (no se sabe a qué hora UTC pertenece cada lectura). Nada se imputa.

Ningún parámetro se ajusta con Madrid: es un conjunto de prueba externo.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experimentos import configuracion as C
from experimentos import evaluacion
from experimentos.ejecutar import predicciones

BIN = pd.Timedelta(minutes=15)


def segundos(t: pd.DatetimeIndex) -> np.ndarray:
    """Segundos UTC desde 1970, sea cual sea la resolución interna del índice (ns, us…)."""
    return np.asarray((t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1), dtype=np.int64)


# --------------------------------------------------------------------------------------------- descarga
def _bajar(url: str, destino: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "proyecto-aa-ufv"})
    with urllib.request.urlopen(req, timeout=120) as r:
        destino.write_bytes(r.read())


def descargar_zenodo(carpeta: Path | None = None) -> list[Path]:
    """ZIP de Madrid que haya en `carpeta`. Si no hay ninguno, intenta descargarlos del registro de Zenodo.

    Si la descarga automática falla, basta con descargar a mano los archivos del registro
    (https://zenodo.org/records/20367908) y dejarlos en `data/external/madrid/` con el nombre que tengan.
    """
    carpeta = carpeta or C.DATOS_MADRID
    carpeta.mkdir(parents=True, exist_ok=True)
    zips = sorted(carpeta.glob("*.zip"))
    if zips:
        print(f"  ZIP de Madrid encontrados: {', '.join(z.name for z in zips)}", flush=True)
        return zips
    api = f"https://zenodo.org/api/records/{C.ZENODO_REGISTRO}"
    try:
        with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "proyecto-aa-ufv"}), timeout=60) as r:
            ficha = json.load(r)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"No se pudo consultar Zenodo ({e}). Descarga a mano los ZIP de "
                         f"https://zenodo.org/records/{C.ZENODO_REGISTRO} y déjalos en {carpeta}") from e
    archivos = ficha.get("files", [])
    archivos = archivos.get("entries", {}).values() if isinstance(archivos, dict) else archivos
    for f in archivos:
        nombre = f.get("key") or f.get("filename") or ""
        if not nombre.lower().endswith(".zip"):
            continue
        links = f.get("links", {})
        url = links.get("content") or links.get("self") or links.get("download")
        print(f"  descargando {nombre} de Zenodo…", flush=True)
        _bajar(url, carpeta / nombre)
        md5 = (f.get("checksum") or "").removeprefix("md5:")
        if md5 and hashlib.md5((carpeta / nombre).read_bytes()).hexdigest() != md5:
            (carpeta / nombre).unlink()
            raise RuntimeError(f"{nombre}: el MD5 no coincide con el de Zenodo")
    zips = sorted(carpeta.glob("*.zip"))
    if not zips:
        raise SystemExit(f"Zenodo no ha devuelto ningún ZIP. Descárgalos a mano de "
                         f"https://zenodo.org/records/{C.ZENODO_REGISTRO} y déjalos en {carpeta}")
    return zips


def exterior_openmeteo(carpeta: Path | None = None, archivo: Path | None = None) -> pd.Series:
    """Temperatura exterior horaria (°C, UTC) de Madrid. Se descarga una vez de la API histórica de Open-Meteo."""
    carpeta = carpeta or C.DATOS_MADRID
    ruta = archivo or carpeta / "exterior_openmeteo.csv"
    if not ruta.exists():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={C.MADRID_LAT}&longitude={C.MADRID_LON}"
               f"&start_date={C.MADRID_INICIO}&end_date={C.MADRID_FIN}&hourly=temperature_2m&timezone=GMT")
        print("  descargando la temperatura exterior (Open-Meteo, ERA5)…", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "proyecto-aa-ufv"}), timeout=120) as r:
            h = json.load(r)["hourly"]
        carpeta.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"time": h["time"], "temperature_2m": h["temperature_2m"]}).to_csv(ruta, index=False)
    e = pd.read_csv(ruta)
    s = pd.Series(e.temperature_2m.to_numpy(float), index=pd.to_datetime(e.time, utc=True)).sort_index()
    return s[~s.index.duplicated()].dropna()


# --------------------------------------------------------------------------------------------- lectura
def variable_de(nombre: str) -> str | None:
    n = nombre.upper()
    return "temperatura" if "TEMPERATURE" in n else "humedad" if "HUMIDITY" in n else None


def vivienda_de(ruta: str) -> str:
    m = re.search(r"(?<![A-Z0-9])D(?:WELLING)?[_ -]?(\d{1,2})(?!\d)", ruta.upper())
    if not m:
        raise SystemExit(f"No se reconoce la vivienda en la ruta «{ruta}». Mándame esta línea.")
    return f"D{int(m.group(1)):02d}"


def leer_csv(raw: bytes) -> pd.DataFrame:
    """CSV de Madrid: cabecera de resúmenes y después `Date,Time,valor` (fecha dd/mm/aaaa, hora local)."""
    texto = raw.decode("utf-8-sig", errors="replace").splitlines()
    inicio = next(i for i, linea in enumerate(texto) if linea.startswith("Date,"))
    cuerpo = pd.read_csv(io.StringIO("\n".join(texto[inicio:])), dtype=str).iloc[:, :3]
    cuerpo.columns = ["fecha", "hora", "valor"]
    local = pd.to_datetime(cuerpo.fecha + " " + cuerpo.hora, format="%d/%m/%Y %H:%M", errors="coerce")
    valor = pd.to_numeric(cuerpo.valor.str.replace(",", "", regex=False), errors="coerce")
    return pd.DataFrame({"local": local, "valor": valor}).dropna()


def zona_de(texto: str) -> str | None:
    t = texto.upper()
    return "UHI" if "UHI" in t else "UP" if re.search(r"(?<![A-Z])UP(?![A-Z])", t) else None


def leer_zip(ruta: Path) -> pd.DataFrame:
    """Lecturas de temperatura y humedad de todas las viviendas del ZIP (hora local, sin limpiar)."""
    partes, vistos = [], []
    with zipfile.ZipFile(ruta) as z:
        for info in z.infolist():
            vistos.append(info.filename)
            var = variable_de(info.filename)
            if not info.filename.lower().endswith(".csv") or var is None:
                continue
            zona = zona_de(info.filename) or zona_de(ruta.name) or ruta.stem
            d = leer_csv(z.read(info))
            partes.append(d.assign(vivienda=vivienda_de(info.filename), zona=zona, variable=var))
    if not partes:
        raise SystemExit(f"{ruta.name}: no hay CSV de temperatura ni de humedad. Primeros archivos:\n  "
                         + "\n  ".join(vistos[:15]))
    return pd.concat(partes, ignore_index=True)


def serie_utc(local: pd.Series, valor: pd.Series, rango: tuple[float, float]) -> pd.Series:
    """Serie regular de 15 min en UTC: hora local → UTC (la hora repetida de octubre se descarta), lecturas
    fuera de rango descartadas y, si dos lecturas caen en el mismo instante, su media."""
    t = pd.DatetimeIndex(local).floor("15min").tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="NaT")
    s = pd.Series(np.asarray(valor, float), index=t)
    s = s[s.index.notna() & s.between(*rango)]
    s.index = s.index.tz_convert("UTC")
    return s.groupby(level=0).mean().sort_index()


# --------------------------------------------------------------------------------------------- filas
def filas_vivienda(temp: pd.Series, hum: pd.Series, ext: pd.Series) -> pd.DataFrame:
    """Filas del grupo «comun» de una vivienda con la misma definición que en IDEAL (horizonte 1 h)."""
    if temp.empty:
        return pd.DataFrame()
    rejilla = pd.date_range(temp.index.min().floor("h"), temp.index.max().ceil("h"), freq="15min", tz="UTC")
    T = temp.reindex(rejilla)
    t = rejilla[rejilla.minute == 0]  # una referencia por hora, como en IDEAL
    en = lambda s, dt: s.reindex(t + dt).to_numpy(float)  # noqa: E731
    # Exterior horaria → valor en cada instante por interpolación lineal en el tiempo (sin extrapolar).
    ext_int = lambda instantes: np.interp(segundos(instantes), segundos(ext.index), ext.to_numpy(float),  # noqa: E731
                                          left=np.nan, right=np.nan)
    local = t.tz_convert("Europe/Madrid")
    hora = (local.hour + local.minute / 60).to_numpy(float)
    mes = local.month.to_numpy()
    d = pd.DataFrame({
        "id_ref_utc": segundos(t),
        "y_temp_c": en(T, pd.Timedelta(hours=1)),
        "tin_t0_c": en(T, pd.Timedelta(0)),
        "tin_lag1_c": en(T, -BIN), "tin_lag2_c": en(T, -2 * BIN), "tin_lag4_c": en(T, -4 * BIN),
        "hum_t0_pct": hum.reindex(t).to_numpy(float),
        "ext_t0_c": ext_int(t), "ext_lag4_c": ext_int(t - pd.Timedelta(hours=1)),
        "t_hour_sin": np.sin(2 * np.pi * hora / 24), "t_hour_cos": np.cos(2 * np.pi * hora / 24),
        "t_month": mes,
        "t_month_sin": np.sin(2 * np.pi * (mes - 1) / 12), "t_month_cos": np.cos(2 * np.pi * (mes - 1) / 12),
    })
    d["tin_mean_t0_c"] = (d.tin_t0_c + d.tin_lag1_c) / 2
    d["base_persist_c"] = d.tin_t0_c
    req = C.POBLACIONES["comun"]["requeridas"]
    return d[np.isfinite(d[req].to_numpy(float)).all(axis=1)].reset_index(drop=True)


def subconjunto(d: pd.DataFrame) -> np.ndarray:
    """«confinamiento» (estado de alarma), «calefaccion» (nov.–mar. fuera del confinamiento) o «resto»."""
    t = pd.to_datetime(d.id_ref_utc, unit="s", utc=True)
    conf = (t >= pd.Timestamp(C.MADRID_CONFINAMIENTO[0], tz="Europe/Madrid")) & \
           (t < pd.Timestamp(C.MADRID_CONFINAMIENTO[1], tz="Europe/Madrid") + pd.Timedelta(days=1))
    cal = d.t_month.isin(C.MADRID_TEMPORADA_CALEFACCION).to_numpy()
    return np.select([conf.to_numpy(), cal], ["confinamiento", "calefaccion"], "resto")


def construir_filas(exterior: Path | None = None) -> pd.DataFrame:
    lect = pd.concat([leer_zip(r) for r in descargar_zenodo()], ignore_index=True)
    ext = exterior_openmeteo(archivo=exterior)
    partes, n_id = [], {}
    for (zona, viv), x in lect.groupby(["zona", "vivienda"]):
        tt, hh = x[x.variable == "temperatura"], x[x.variable == "humedad"]
        d = filas_vivienda(serie_utc(tt.local, tt.valor, C.RANGO_T_INTERIOR),
                           serie_utc(hh.local, hh.valor, C.RANGO_HUMEDAD), ext)
        if len(d):
            n_id[(zona, viv)] = 1000 + len(n_id)  # identificador numérico propio (no coincide con IDEAL)
            partes.append(d.assign(id_home=n_id[(zona, viv)], vivienda=f"{zona}-{viv}", zona=zona))
    print(f"  {len(partes)} viviendas con filas válidas", flush=True)
    filas = pd.concat(partes, ignore_index=True)
    filas["subconjunto"] = subconjunto(filas)
    filas.to_csv(C.RESULTADOS / "madrid_filas_resumen.csv", index=False,
                 columns=["vivienda", "zona", "id_ref_utc", "subconjunto"])
    return filas


def evaluar(ajustados: dict, exterior: Path | None = None) -> pd.DataFrame:
    """Métricas por vivienda de los modelos del grupo «comun» (sin reajustar nada), en total y por periodo."""
    filas = construir_filas(exterior)
    pv = []
    for (h, viv), d in filas.groupby(["id_home", "vivienda"]):
        for sub in ("todo", "calefaccion", "confinamiento", "resto"):
            x = d if sub == "todo" else d[d.subconjunto == sub]
            if len(x) < 24:  # menos de un día de filas: no se informa
                continue
            y = x[C.OBJETIVO].to_numpy(float)
            for nombre, s, pred in predicciones(ajustados, "comun", x):
                pv.append({"conjunto": "madrid", "subconjunto": sub, "grupo": "comun", "id_home": h, "vivienda": viv,
                           "zona": x.zona.iloc[0], "modelo": nombre, "semilla": s, **evaluacion.metricas(y, pred)})
    return pd.DataFrame(pv)
