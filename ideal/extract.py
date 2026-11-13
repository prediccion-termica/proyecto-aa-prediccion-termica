"""CLI reanudable de extracción IDEAL. Solo lectura, limpieza y agregación.

Ejemplo (usar un ZIP sintético para probar):
python -I machine_learning/ideal/extract.py --zip ejemplo.zip \
    --inner household_sensors.zip --out salida --select select.json
"""

import argparse
from contextlib import ExitStack
import errno
import gzip
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

# -I excluye el directorio del script: se añade su padre explícitamente.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa
import pyarrow.parquet as pq

from ideal.aggregate import KINDS, aggregate, parse_name
from ideal.zipstream import iter_entries

VERSION = "1.0.0"


class LowDiskError(Exception):
    pass


def _check_disk(path, minimum):
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free / (1024 ** 3)
    if free < minimum:
        raise LowDiskError(f"Espacio libre insuficiente: {free:.2f} GiB; mínimo {minimum:g} GiB")


def _rules(path):
    rules = json.loads(Path(path).read_text(encoding="utf-8"))
    # También vale {"_comentario": "...", "rules": [...]}, para documentar la selección en el propio archivo.
    if isinstance(rules, dict) and isinstance(rules.get("rules"), list):
        rules = rules["rules"]
    if not isinstance(rules, list):
        raise ValueError("select.json debe contener una lista de reglas")
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("kind") not in KINDS:
            raise ValueError("Cada regla debe indicar un kind válido")
        for key in ("homeids", "boxtypes", "sensortypes"):
            values = rule.get(key)
            if values != "*" and not isinstance(values, list):
                raise ValueError(f"{key} debe ser una lista o '*'")
            if isinstance(values, list):
                valid = (all(type(v) is int and v >= 0 for v in values) if key == "homeids"
                         else all(isinstance(v, str) for v in values))
                if not valid:
                    raise ValueError(f"Valores incorrectos en {key}")
        scale = rule.get("scale", 0.1 if rule["kind"] == "instant" else 1.0)
        if not isinstance(scale, (int, float)) or not math.isfinite(scale):
            raise ValueError("scale debe ser numérica y finita")
        rule["scale"] = float(scale)
        hold = rule.get("max_hold_s")
        if (rule["kind"] == "power" or hold is not None) and (
                not isinstance(hold, (int, float)) or not math.isfinite(hold) or hold <= 0):
            raise ValueError("max_hold_s debe ser positivo y finito; es obligatorio en power")
    return rules


def _select(sensor, rules):
    for rule in rules:
        fields = (("homeids", sensor.homeid), ("boxtypes", sensor.boxtype),
                  ("sensortypes", sensor.sensortype))
        if all(rule[key] == "*" or value in rule[key] for key, value in fields):
            return rule
    return None


def _resume(path):
    records = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # Un cierre abrupto puede dejar la última línea incompleta.
                    print("Aviso: se omite una línea incompleta o inválida del manifiesto",
                          file=sys.stderr)
                    continue
                if row.get("status") == "ok":
                    records[row["name"]] = row
    return records


def _manifest(path, row, minimum):
    _check_disk(path.parent, minimum)
    # Si quedó una línea incompleta, no pegarle el JSON siguiente.
    separator = ""
    if path.exists() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                separator = "\n"
    try:
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(separator + json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise LowDiskError("Disco lleno al escribir el manifiesto") from exc
        raise


def _write_parquet(frame, target, metadata, minimum):
    _check_disk(target.parent, minimum)
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata.update({key.encode(): json.dumps(value, ensure_ascii=False).encode("utf-8")
                            for key, value in metadata.items()})
    table = table.replace_schema_metadata(schema_metadata)
    # Temporal en el mismo directorio: os.replace no cruza unidades.
    temporary = None
    try:
        _check_disk(target.parent, minimum)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            pq.write_table(table, stream, compression="zstd")
            stream.flush()
            os.fsync(stream.fileno())
        _check_disk(target.parent, minimum)
        os.replace(temporary, target)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise LowDiskError("Disco lleno al escribir el Parquet") from exc
        raise
    finally:
        # Solo se elimina nuestro temporal regenerable; nunca datos originales.
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--inner", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--select", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-entries", type=int)
    parser.add_argument("--min-free-gb", type=float, default=3.0,
                        help="Reserva mínima de disco, en GiB (por defecto: 3)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 0:
        parser.error("--min-free-gb debe ser finito y no negativo")
    if args.max_entries is not None and args.max_entries < 0:
        parser.error("--max-entries no puede ser negativo")
    seen = processed = byte_count = 0
    started = last_report = time.monotonic()

    def progress(count):
        nonlocal byte_count, last_report
        byte_count = count
        now = time.monotonic()
        if now - last_report >= 60:
            elapsed = max(now - started, 0.001)
            print(f"Vistas: {seen}; procesadas: {processed}; "
                  f"flujo: {count / 1024**2:.1f} MiB; "
                  f"velocidad: {count / 1024**2 / elapsed:.2f} MiB/s", file=sys.stderr)
            last_report = now

    try:
        rules = _rules(args.select)
        manifest = args.out / "manifest.jsonl"
        previous = _resume(manifest) if args.resume else {}
        _check_disk(args.out, args.min_free_gb)
        args.out.mkdir(parents=True, exist_ok=True)
        failures = 0
        targets = {}
        entries = iter_entries(args.zip, args.inner, on_read=progress)
        with ExitStack() as stack:
            stack.callback(entries.close)
            while args.max_entries is None or seen < args.max_entries:
                entry = next(entries, None)
                if entry is None:
                    break
                seen += 1
                sensor = parse_name(entry.name)
                rule = _select(sensor, rules) if sensor else None
                if rule is None:
                    entry.skip()
                    continue
                kind = rule["kind"]
                target = args.out / kind / f"home{sensor.homeid}_sensor{sensor.sensorid}.parquet"
                old = previous.get(entry.name, {})
                if (old.get("kind") == kind and old.get("scale") == rule["scale"]
                        and old.get("max_hold_s") == rule.get("max_hold_s")
                        and old.get("extractor_version") == VERSION and target.exists()
                        and (entry.flag & 8 or old.get("crc") == entry.crc)):
                    entry.skip()
                    continue
                row = {"name": entry.name, "sensorid": sensor.sensorid,
                       "homeid": sensor.homeid, "kind": kind, "crc": entry.crc,
                       "scale": rule["scale"], "max_hold_s": rule.get("max_hold_s"),
                       "extractor_version": VERSION, "rows_read": 0, "rows_out": 0,
                       "discarded": {}, "anomalies": 0, "first_ts": None, "last_ts": None}
                begin = time.monotonic()
                recoverable = True
                try:
                    if target in targets and targets[target] != entry.name:
                        raise ValueError(f"Dos entradas producirían el mismo archivo: {target.name}")
                    targets[target] = entry.name
                    with ExitStack() as streams:
                        raw = streams.enter_context(io.BufferedReader(entry.open()))
                        binary = streams.enter_context(gzip.GzipFile(fileobj=raw)) if (
                            entry.name.endswith(".gz")) else raw
                        frame, summary = aggregate(binary, kind, scale=rule["scale"],
                                                   max_hold_s=rule.get("max_hold_s"))
                        row.update(summary, rows_out=len(frame))
                    row.update(summary, rows_out=len(frame), crc=entry.crc)
                    metadata = {key: row[key] for key in
                                ("kind", "crc", "scale", "max_hold_s", "extractor_version")}
                    metadata["entry_name"] = entry.name
                    _write_parquet(frame, target, metadata, args.min_free_gb)
                    row["status"] = "ok"
                except LowDiskError:
                    raise
                except Exception as exc:
                    failures += 1
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}", crc=entry.crc)
                    print(f"Error en {entry.name}: {exc}", file=sys.stderr)
                    # Solo continuar si se logra alcanzar la frontera siguiente.
                    try:
                        entry.skip()
                    except Exception as drain_error:
                        row["error"] += f"; no se pudo drenar: {drain_error}"
                    recoverable = entry.done
                row["duration_s"] = time.monotonic() - begin
                _manifest(manifest, row, args.min_free_gb)
                processed += 1
                if not recoverable:
                    raise ValueError("No se puede recuperar la frontera de la entrada; error registrado")
        print(f"Vistas: {seen}; procesadas: {processed}; flujo: {byte_count / 1024**2:.1f} MiB",
              file=sys.stderr)
        return 1 if failures else 0
    except LowDiskError as exc:
        print(f"Extracción detenida limpiamente: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"Extracción detenida: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())