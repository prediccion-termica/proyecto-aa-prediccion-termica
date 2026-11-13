"""Agregación descriptiva en intervalos UTC [b, b + 900 segundos).

No interpola huecos. En gas, cada pulso se asigna al instante de lectura:
una lectura tardía puede acumular energía de horas anteriores; n permite
identificar cuántas lecturas contribuyeron, pero no fecha esa energía anterior.
"""

import csv
from dataclasses import dataclass
import io
import math
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv

INTERVAL = 900
KINDS = {"instant", "power", "pulse", "weather_num", "weather_text"}
_NAME = re.compile(
    r"home(?P<homeid>\d+)_(?P<roomtype>[A-Za-z-]+)(?P<roomid>\d+)_"
    r"sensor(?P<sensorid>\d+(?:c\d+)*)_(?P<boxtype>[^_]+)_"
    r"(?P<sensortype>[^/]+)\.csv(?:\.gz)?$"
)


@dataclass(frozen=True)
class SensorFile:
    homeid: int
    roomtype: str
    roomid: int
    sensorid: str
    boxtype: str
    sensortype: str


def parse_name(name) -> SensorFile | None:
    match = _NAME.fullmatch(name.rsplit("/", 1)[-1])
    if match is None:
        return None
    fields = match.groupdict()
    for key in ("homeid", "roomid"):
        fields[key] = int(fields[key])
    return SensorFile(**fields)


class _CleanCSV(io.TextIOBase):
    """Recuperación excepcional de CSV entrecomillado o líneas patológicas.

    El camino habitual lee y convierte bloques binarios completos con Arrow.
    IDEAL tiene una observación por línea física, incluso ante comillas rotas.
    """

    def __init__(self, source, summary):
        self.source, self.summary = source, summary

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            raise ValueError("La lectura CSV debe estar acotada")
        lines, length = [], 0
        while length < size:
            line = self.source.readline(1024 * 1024 + 1)
            if not line:
                break
            self.summary["rows_read"] += 1
            if len(line) > 1024 * 1024:
                # Una línea patológica tampoco debe llenar la memoria.
                while not line.endswith("\n"):
                    line = self.source.readline(1024 * 1024)
                    if not line:
                        break
                self.summary["discarded"]["malformed"] += 1
                continue
            valid = line.count(",") == 1
            if '"' in line:
                try:
                    valid = len(next(csv.reader([line], strict=True))) == 2
                except csv.Error:
                    valid = False
            if not valid:
                self.summary["discarded"]["malformed"] += 1
                continue
            lines.append(line if line.endswith("\n") else line + "\n")
            length += len(lines[-1])
        return "".join(lines)


def _canonical_dates(data):
    """Arrow/strptime normaliza fechas imposibles: comprobarlas sin filas Python.

    Solo se inspeccionan prefijos de líneas suficientemente largas; las otras
    líneas las clasifican el lector CSV y la recuperación de conversiones.
    """
    raw = np.frombuffer(data + b"\0" * 20, dtype=np.uint8)
    ends = np.flatnonzero(raw[:len(data)] == 10)
    starts = np.r_[0, ends + 1]
    lengths = np.diff(np.r_[starts, len(data)])
    if (lengths > 1024 * 1024).any():
        return False
    starts = starts[lengths >= 20]
    if not len(starts):
        return True
    valid = np.ones(len(starts), dtype=bool)
    for offset, char in ((4, 45), (7, 45), (10, 32), (13, 58), (16, 58), (19, 44)):
        valid &= raw[starts + offset] == char
    for offset in (0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18):
        valid &= raw[starts + offset] - np.uint8(48) <= 9
    # Comprobar lo que strptime normaliza: mes cero, días inexistentes y
    # segundo intercalar. Su tratamiento histórico se conserva en recuperación.
    month = (raw[starts + 5].astype(np.int16) - 48) * 10 + raw[starts + 6] - 48
    day = (raw[starts + 8].astype(np.int16) - 48) * 10 + raw[starts + 9] - 48
    days = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    leap_rows = (month == 2) & (day == 29)
    year_starts = starts[leap_rows]
    year = np.zeros(len(year_starts), dtype=np.int32)
    for digit in range(4):
        year = year * 10 + raw[year_starts + digit] - 48
    leap = np.zeros(len(starts), dtype=bool)
    leap[leap_rows] = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    valid &= (month >= 1) & (month <= 12)
    valid &= (day >= 1) & (day <= days[np.clip(month, 0, 12)] + leap)
    valid &= raw[starts + 17] < 54
    return bool(valid.all())


def _read_blocks(stream, kind, scale, chunksize, summary):
    """Bloques acotados y repetibles: un error de conversión no pierde el flujo.

    invalid_row_handler solo trata el número de columnas, no los errores de
    conversión. Un bloque con estos errores se relee como texto, manteniendo
    la prioridad de descartes anterior (fecha antes que valor). Nunca se busca
    hacia atrás en gzip ni se carga el archivo entero.
    """
    # 1 MiB mantiene los temporales en caché; chunksize limita además las filas
    # entregadas a cada reducción, también cuando se solicita una sola fila.
    block_size = min(chunksize * 32, 1024 * 1024)
    while True:
        data = stream.read(block_size)
        if not data:
            break
        newline = "\n" if isinstance(data, str) else b"\n"
        if not data.endswith(newline):
            # Una sola lectura de cola por bloque, nunca una por observación.
            data += stream.readline(1024 * 1024 + 1)
            while data and not data.endswith(newline) and len(data) > block_size + 1024 * 1024:
                # Recuperar una línea patológica con memoria acotada.
                tail = stream.readline(1024 * 1024)
                if not tail or tail.endswith(newline):
                    break
            # El formato permite una última línea sin salto final.
        if isinstance(data, str):
            data = data.encode("utf-8")
        yield from _parse_block(data, kind, scale, chunksize, summary)


def _parse_block(data, kind, scale, chunksize, summary):
    malformed = 0

    def invalid_row(row):
        nonlocal malformed
        malformed += 1
        return "skip"

    options = arrow_csv.ReadOptions(column_names=["ts", "value"],
                                   block_size=max(len(data) + 1, 32), use_threads=False)
    parse = arrow_csv.ParseOptions(ignore_empty_lines=False, invalid_row_handler=invalid_row)
    convert = arrow_csv.ConvertOptions(
        column_types={"ts": pa.timestamp("s"),
                      "value": pa.string() if kind == "weather_text" else pa.float64()},
        # ISO8601 es el parser nativo rápido de Arrow y acepta el espacio.
        # La máscara anterior impone exactamente %Y-%m-%d %H:%M:%S.
        timestamp_parsers=[arrow_csv.ISO8601, "%Y-%m-%d %H:%M:%S"], null_values=[])
    # Las comillas y los prefijos no canónicos requieren la validación
    # estricta anterior; el camino numérico normal no limpia líneas Python.
    try:
        if b'"' in data or not _canonical_dates(data):
            raise pa.ArrowInvalid("CSV que requiere validación estricta")
        with arrow_csv.open_csv(pa.BufferReader(data), read_options=options,
                                parse_options=parse, convert_options=convert) as reader:
            batches = list(reader)
    except pa.ArrowInvalid:
        if len(data) > 8192:
            split = data.find(b"\n", len(data) // 2) + 1
            if 0 < split < len(data):
                yield from _parse_block(data[:split], kind, scale, chunksize, summary)
                yield from _parse_block(data[split:], kind, scale, chunksize, summary)
                return
        # Solo este bloque: las líneas rotas no contaminan el siguiente.
        local = {"rows_read": 0, "discarded": {"malformed": 0}}
        cleaned = _CleanCSV(io.StringIO(data.decode("utf-8")), local)
        clean = cleaned.read(len(data) + 1)
        malformed = local["discarded"]["malformed"]
        if not clean:
            summary["rows_read"] += local["rows_read"]
            summary["discarded"]["malformed"] += malformed
            return
        convert = arrow_csv.ConvertOptions(column_types={"ts": pa.string(), "value": pa.string()},
                                           null_values=[])
        with arrow_csv.open_csv(pa.BufferReader(clean.encode("utf-8")), read_options=options,
                                parse_options=parse, convert_options=convert) as reader:
            batches = list(reader)
    summary["discarded"]["malformed"] += malformed
    summary["rows_read"] += malformed + sum(batch.num_rows for batch in batches)
    for batch in batches:
        for offset in range(0, batch.num_rows, chunksize):
            chunk = batch.slice(offset, chunksize)
            if pa.types.is_timestamp(chunk.column(0).type):
                ts = chunk.column(0).cast(pa.int64()).to_numpy()
                values = chunk.column(1).to_numpy(zero_copy_only=False)
            else:
                dates = chunk.column(0).to_pandas()
                parsed = pd.to_datetime(dates, format="%Y-%m-%d %H:%M:%S", utc=True,
                                        errors="coerce", exact=True)
                valid = (parsed.notna() & dates.str.fullmatch(
                    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")).to_numpy()
                summary["discarded"]["invalid_timestamp"] += int((~valid).sum())
                ts = parsed[valid].astype("datetime64[s, UTC]").astype("int64").to_numpy()
                values = chunk.column(1).to_numpy(zero_copy_only=False)[valid]
                if kind != "weather_text":
                    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
            if kind != "weather_text":
                with np.errstate(over="ignore", invalid="ignore"):
                    values = values * scale
                valid = np.isfinite(values)
                summary["discarded"]["non_numeric"] += int((~valid).sum())
                ts, values = ts[valid], values[valid]
            yield ts, values


def _groups(bins):
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    groups = np.empty(len(bins), dtype=np.intp)
    groups.fill(0)
    groups[starts[1:]] = 1
    np.cumsum(groups, out=groups)
    return starts, groups


def aggregate(stream, kind, *, scale=None, max_hold_s=None, chunksize=1_000_000):
    """Agrega un flujo binario o de texto con Arrow y reducciones NumPy.

    Solo sobreviven estadísticas parciales por intervalo y una muestra pendiente
    para resolver duplicados/retención entre bloques. No hay bucles Python por
    observación ni por intervalo. power reparte tramos vectorizados por cruce.
    """
    if kind not in KINDS:
        raise ValueError(f"Tipo de agregación desconocido: {kind}")
    scale = (0.1 if kind == "instant" else 1.0) if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale debe ser finita")
    if not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize debe ser un entero positivo")
    if kind == "power":
        if max_hold_s is None or not math.isfinite(max_hold_s) or max_hold_s <= 0:
            raise ValueError("power exige max_hold_s positivo y finito")
    summary = {
        "rows_read": 0, "rows_kept": 0, "anomalies": 0,
        "discarded": dict.fromkeys(
            ("malformed", "invalid_timestamp", "non_numeric", "backward", "duplicate"), 0
        ),
        "first_ts": None, "last_ts": None,
    }
    partials = []
    pending = highwater = None

    def consume(ts, values, next_ts=None, final=False):
        if not len(ts):
            return
        summary["rows_kept"] += len(ts)
        if summary["first_ts"] is None:
            summary["first_ts"] = int(ts[0])
        summary["last_ts"] = int(ts[-1])
        bins = ts // INTERVAL
        starts, groups = _groups(bins)
        lasts = np.r_[starts[1:] - 1, len(ts) - 1]
        count = np.diff(np.r_[starts, len(ts)])
        part = {"bin_start": bins[starts] * INTERVAL, "n": count}
        if kind in ("instant", "weather_num"):
            part.update(total=np.bincount(groups, weights=values),
                        min=np.minimum.reduceat(values, starts),
                        max=np.maximum.reduceat(values, starts), last=values[lasts],
                        last_offset_s=ts[lasts] - part["bin_start"])
        elif kind == "weather_text":
            part["last"] = values[lasts]
        elif kind == "pulse":
            part["energy_wh"] = np.bincount(groups, weights=values)
        else:
            part.update(energy_wh=np.zeros(len(starts)), covered_s=np.zeros(len(starts)),
                        max_w=np.maximum.reduceat(values, starts))
        partials.append(part)
        if kind != "power":
            return
        # Duraciones relativas: evita perder fracciones de segundo al sumarlas
        # a timestamps de época grandes. La cola final termina en su intervalo.
        following = np.r_[ts[1:], (bins[-1] + 1) * INTERVAL if final else next_ts]
        duration = np.minimum(following - ts, max_hold_s)
        offset = ts % INTERVAL
        # El máximo depende de la duración real del bloque, no de un hueco vacío.
        crossings = int(np.ceil(np.max(offset + duration) / INTERVAL))
        for crossing in range(crossings):
            low = np.maximum(0, crossing * INTERVAL - offset)
            high = np.minimum(duration, (crossing + 1) * INTERVAL - offset)
            seconds = high - low
            active = seconds > 0
            if not active.any():
                continue
            piece_bins = bins[active] + crossing
            piece_starts, piece_groups = _groups(piece_bins)
            seconds, watts = seconds[active], values[active]
            partials.append({
                "bin_start": piece_bins[piece_starts] * INTERVAL,
                "n": np.zeros(len(piece_starts), dtype=np.int64),
                "energy_wh": np.bincount(piece_groups, weights=watts * seconds) / 3600,
                "covered_s": np.bincount(piece_groups, weights=seconds),
                "max_w": np.maximum.reduceat(watts, piece_starts),
            })

    for ts, values in _read_blocks(stream, kind, scale, chunksize, summary):
        if not len(ts):
            continue
        running = np.maximum.accumulate(ts)
        if highwater is not None:
            np.maximum(running, highwater, out=running)
        valid = ts >= running
        summary["discarded"]["backward"] += int((~valid).sum())
        ts, values = ts[valid], values[valid]
        if not len(ts):
            continue
        highwater = int(ts[-1])
        if pending is not None:
            ts = np.r_[pending[0], ts]
            values = np.concatenate((np.asarray([pending[1]]), values))
        keep = np.r_[ts[:-1] != ts[1:], True]
        summary["discarded"]["duplicate"] += int((~keep).sum())
        ts, values = ts[keep], values[keep]
        pending = (int(ts[-1]), values[-1])
        consume(ts[:-1], values[:-1], next_ts=pending[0])
    if pending is not None:
        consume(np.array([pending[0]], dtype="int64"), np.array([pending[1]]), final=True)
    summary["anomalies"] = sum(summary["discarded"].values())
    columns = {
        "instant": ["bin_start", "n", "mean", "min", "max", "last", "last_offset_s"],
        "weather_num": ["bin_start", "n", "mean", "min", "max", "last", "last_offset_s"],
        "power": ["bin_start", "n", "energy_wh", "covered_s", "max_w"],
        "pulse": ["bin_start", "n", "energy_wh"],
        "weather_text": ["bin_start", "n", "last"],
    }[kind]
    result = {}
    if partials:
        arrays = {key: np.concatenate([part[key] for part in partials]) for key in partials[0]}
        order = np.argsort(arrays["bin_start"], kind="stable")
        arrays = {key: value[order] for key, value in arrays.items()}
        starts, _ = _groups(arrays["bin_start"])
        lasts = np.r_[starts[1:] - 1, len(order) - 1]
        result["bin_start"] = arrays.pop("bin_start")[starts]
        for key, values in arrays.items():
            if key in ("last", "last_offset_s"):
                result[key] = values[lasts]
            elif key == "min":
                result[key] = np.minimum.reduceat(values, starts)
            elif key in ("max", "max_w"):
                result[key] = np.maximum.reduceat(values, starts)
            else:
                result[key] = np.add.reduceat(values, starts)
        if "total" in result:
            result["mean"] = result.pop("total") / result["n"]
    types = {c: "float64" for c in columns}
    types.update(bin_start="int64", n="int32")
    if "last_offset_s" in columns:
        types["last_offset_s"] = "int64"
    if kind == "weather_text":
        types["last"] = "str"
    return pd.DataFrame(result, columns=columns).astype(types), summary