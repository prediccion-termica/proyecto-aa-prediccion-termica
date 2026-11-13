"""Oráculo por filas independiente para las reducciones y sus descartes."""

import csv
from datetime import datetime, timedelta, timezone
import gzip
import io
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.aggregate import aggregate


def reference(text, kind, *, scale, max_hold_s=None):
    """Lectura, depuración y retención escalar, sin usar el agregador real."""
    summary = {"rows_read": 0, "rows_kept": 0, "anomalies": 0,
               "discarded": dict.fromkeys(("malformed", "invalid_timestamp", "non_numeric",
                                            "backward", "duplicate"), 0),
               "first_ts": None, "last_ts": None}
    samples = []
    for line in text.splitlines():
        summary["rows_read"] += 1
        try:
            row = next(csv.reader([line], strict=True))
            if len(row) != 2 or len(line) + 1 > 1024 * 1024:
                raise csv.Error("número de columnas o tamaño")
        except csv.Error:
            summary["discarded"]["malformed"] += 1
            continue
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", row[0]):
                raise ValueError("formato")
            # El lector anterior (pandas/strptime) normaliza segundos 60/61
            # y admite el año cero del calendario gregoriano proléptico.
            date = row[0]
            extra_s = max(0, int(date[-2:]) - 59)
            if extra_s > 2:
                raise ValueError("segundo fuera de rango")
            if extra_s:
                date = date[:-2] + "59"
            year_zero = date.startswith("0000-")
            if year_zero:
                date = "0004" + date[4:]
            ts = int(datetime.strptime(date, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc).timestamp()) + extra_s
            if year_zero:
                ts -= 1461 * 86400
        except ValueError:
            summary["discarded"]["invalid_timestamp"] += 1
            continue
        if kind == "weather_text":
            value = row[1]
        else:
            try:
                value = float(row[1]) * scale
                if not math.isfinite(value):
                    raise ValueError("no finito")
            except ValueError:
                summary["discarded"]["non_numeric"] += 1
                continue
        if samples and ts < samples[-1][0]:
            summary["discarded"]["backward"] += 1
        elif samples and ts == samples[-1][0]:
            samples[-1] = (ts, value)
            summary["discarded"]["duplicate"] += 1
        else:
            samples.append((ts, value))
    summary["rows_kept"] = len(samples)
    if samples:
        summary.update(first_ts=samples[0][0], last_ts=samples[-1][0])
    summary["anomalies"] = sum(summary["discarded"].values())
    bins = {}

    def record(b):
        if b not in bins:
            bins[b] = {"bin_start": b, "n": 0}
            if kind == "power":
                bins[b].update(energy_wh=0., covered_s=0., max_w=-math.inf)
        return bins[b]

    for i, (ts, value) in enumerate(samples):
        b = ts // 900 * 900
        r = record(b)
        r["n"] += 1
        if kind in ("instant", "weather_num"):
            r["total"] = r.get("total", 0.) + value
            r["min"] = min(r.get("min", math.inf), value)
            r["max"] = max(r.get("max", -math.inf), value)
            r.update(last=value, last_offset_s=ts - b)
        elif kind == "weather_text":
            r["last"] = value
        elif kind == "pulse":
            r["energy_wh"] = r.get("energy_wh", 0.) + value
        else:
            r["max_w"] = max(r["max_w"], value)
            remaining = min((samples[i + 1][0] if i + 1 < len(samples) else b + 900) - ts,
                            max_hold_s)
            offset = ts - b
            while remaining > 0:
                seconds = min(remaining, 900 - offset)
                r = record(b)
                r["energy_wh"] += value * seconds / 3600
                r["covered_s"] += seconds
                r["max_w"] = max(r["max_w"], value)
                remaining -= seconds
                b += 900
                offset = 0
    columns = {
        "instant": ["bin_start", "n", "mean", "min", "max", "last", "last_offset_s"],
        "weather_num": ["bin_start", "n", "mean", "min", "max", "last", "last_offset_s"],
        "power": ["bin_start", "n", "energy_wh", "covered_s", "max_w"],
        "pulse": ["bin_start", "n", "energy_wh"],
        "weather_text": ["bin_start", "n", "last"],
    }[kind]
    rows = []
    for b in sorted(bins):
        r = bins[b]
        if "total" in r:
            r["mean"] = r.pop("total") / r["n"]
        rows.append(r)
    types = {key: "float64" for key in columns}
    types.update(bin_start="int64", n="int32")
    if "last_offset_s" in columns:
        types["last_offset_s"] = "int64"
    if kind == "weather_text":
        types["last"] = "str"
    return pd.DataFrame(rows, columns=columns).astype(types), summary


def random_csv(seed):
    rng = np.random.default_rng(seed)
    origin = datetime(2020, 1, 1)
    rows = []
    t = -101

    def emit(ts, value):
        rows.append(f"{origin + timedelta(seconds=int(ts)):%Y-%m-%d %H:%M:%S},{value}\n")

    # Cruces exactos, varios intervalos de retención y datos anteriores a época.
    for t in (-101, 0, 899, 900, 901, 8500):
        emit(t, rng.uniform(-200, 4000))
    for i in range(1200):
        t += int(rng.choice([0, 1, 12, 61, 899, 900, 4500]))
        emit(t, format(rng.uniform(-200, 4000), ".12g"))
        if i % 19 == 0:
            emit(t, rng.uniform(-200, 4000))
        if i % 23 == 0:
            emit(t - int(rng.integers(1, 10000)), 9999)
            # El retroceso no rebaja el máximo acumulado.
            emit(t - 1, 8888)
        if i % 47 == 0:
            rows.extend(["rota\n", "\n", "fecha,1\n", "fecha,abc\n",
                         "2020-01-01 00:00:00,1,extra\n"])
            for value in ("abc", "nan", "inf", "-inf", "", "1e309"):
                emit(t + 1, value)
    emit(t, 42)
    # El archivo también puede terminar sin salto de línea.
    return "".join(rows).rstrip("\n")


class EquivalenceTests(unittest.TestCase):
    def test_random_scalar_equivalence(self):
        for seed in (20, 731):
            text = random_csv(seed)
            for kind, hold in (("instant", None), ("power", 10), ("power", 3720),
                               ("pulse", None), ("weather_num", None), ("weather_text", None)):
                expected, es = reference(text, kind, scale=0.1, max_hold_s=hold)
                for chunksize in (1, 7, 1_000_000):
                    with self.subTest(seed=seed, kind=kind, hold=hold, chunksize=chunksize):
                        actual, summary = aggregate(io.BytesIO(text.encode()), kind, scale=0.1,
                                                    max_hold_s=hold, chunksize=chunksize)
                        assert_frame_equal(actual, expected, atol=1e-9, rtol=0)
                        self.assertEqual(summary, es)

    def test_strict_dates_quoted_and_overflow(self):
        text = ('2020-01-01 00:00:00,10\n2020-1-01 00:00:00,20\n'
                '+020-01-01 00:00:00,20\n-020-01-01 00:00:00,20\n'
                '2020-01-01  0:00:00,20\n'
                '2020-02-30 00:00:00,20\n2020-00-01 00:00:00,20\n'
                '2020-01-01 23:59:60,20\n0000-01-01 00:00:00,20\n'
                '2020-02-29 00:00:00,"30"\n2021-02-29 00:00:00,20\n'
                '2020-03-01 00:00:00,"rota\n2020-03-01 00:00:01,40\n'
                '2020-03-01 00:00:02,1e308\n2020-03-01 00:00:02,50\n')
        expected, es = reference(text, "instant", scale=10.)
        for size in (1, 7, 1_000_000):
            with self.subTest(chunksize=size):
                actual, summary = aggregate(io.StringIO(text), "instant", scale=10., chunksize=size)
                assert_frame_equal(actual, expected, atol=1e-9, rtol=0)
                self.assertEqual(summary, es)

    def test_binary_gzip_stream_and_fractional_holds(self):
        text = random_csv(88)
        for hold in (0.01, 900.25, 3720.125):
            expected, es = reference(text, "power", scale=1., max_hold_s=hold)
            with gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(text.encode()))) as stream:
                actual, summary = aggregate(stream, "power", max_hold_s=hold, chunksize=53)
            assert_frame_equal(actual, expected, atol=1e-9, rtol=0)
            self.assertEqual(summary, es)

    def test_pathological_line_does_not_swallow_following_rows(self):
        text = ("2020-01-01 00:00:00," + "1" * (3 * 1024 * 1024) + "\n"
                "2020-01-01 00:00:01,20\n2020-01-01 00:00:02,30\n")
        expected, es = reference(text, "instant", scale=.1)
        actual, summary = aggregate(io.BytesIO(text.encode()), "instant")
        assert_frame_equal(actual, expected, atol=1e-9, rtol=0)
        self.assertEqual(summary, es)


if __name__ == "__main__":
    unittest.main()