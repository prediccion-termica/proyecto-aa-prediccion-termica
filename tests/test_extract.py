"""Pruebas de CLI, manifiesto y publicación atómica con datos sintéticos."""

from contextlib import redirect_stderr
import gzip
import errno
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ideal import extract
from conftest import inner_zip, local_entry, nested_zip

SENSOR = "sensordata/home105_kitchen1110_sensor5283_electric-appliance_kettle.csv.gz"
SECOND = "sensordata/home106_kitchen1110_sensor5284_electric-appliance_kettle.csv.gz"


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        payload = gzip.compress(b"2020-01-01 00:00:00,100\n2020-01-01 00:00:10,200\n")
        self.archive = nested_zip(self.root, inner_zip([
            local_entry("license.txt", "licencia sintética".encode()),
            local_entry(SENSOR, payload), local_entry(SECOND, payload)]))
        self.selection = self.root / "select.json"
        self.selection.write_text(json.dumps([
            {"homeids": [105], "boxtypes": ["electric-appliance"], "sensortypes": ["kettle"],
             "kind": "power", "scale": 1, "max_hold_s": 10},
            {"homeids": "*", "boxtypes": "*", "sensortypes": "*", "kind": "instant"}
        ]), encoding="utf-8")
        self.output = self.root / "out"
        self.args = ["--zip", str(self.archive), "--inner", "household_sensors.zip",
                     "--out", str(self.output), "--select", str(self.selection), "--min-free-gb", "0"]

    def run_cli(self, *extra):
        with redirect_stderr(io.StringIO()):
            return extract.main(self.args + list(extra))

    def rows(self):
        return [json.loads(line) for line in
                (self.output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_selection_manifest_and_metadata(self):
        self.assertEqual(self.run_cli(), 0)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["kind"] for r in rows], ["power", "instant"])
        self.assertEqual([r["status"] for r in rows], ["ok", "ok"])
        self.assertEqual(rows[0]["rows_read"], 2)
        self.assertEqual(rows[0]["rows_out"], 1)
        self.assertEqual(rows[0]["anomalies"], 0)
        self.assertEqual(rows[0]["sensorid"], "5283")
        self.assertEqual(rows[0]["first_ts"], 1577836800)
        target = self.output / "power/home105_sensor5283.parquet"
        table = pq.read_table(target)
        metadata = {k.decode(): json.loads(v) for k, v in table.schema.metadata.items()
                    if k != b"pandas"}
        self.assertEqual(metadata, {"entry_name": SENSOR, "crc": rows[0]["crc"],
                                   "kind": "power", "scale": 1.0, "max_hold_s": 10,
                                   "extractor_version": extract.VERSION})
        self.assertAlmostEqual(table.column("energy_wh")[0].as_py(), 3000 / 3600)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_resume_does_not_aggregate_or_write_again(self):
        self.assertEqual(self.run_cli(), 0)
        original = (self.output / "manifest.jsonl").read_bytes()
        with patch.object(extract, "aggregate", side_effect=AssertionError("No debe agregar")):
            self.assertEqual(self.run_cli("--resume"), 0)
        self.assertEqual((self.output / "manifest.jsonl").read_bytes(), original)

    def test_max_entries_counts_all_seen_entries(self):
        self.assertEqual(self.run_cli("--max-entries", "2"), 0)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.run_cli("--resume"), 0)
        self.assertEqual(len(self.rows()), 2)

    def test_low_disk_exits_three_without_partial_files(self):
        self.assertEqual(self.run_cli("--min-free-gb", "1000000000"), 3)
        self.assertFalse(self.output.exists())

    def test_atomic_replace_occurs_only_after_parquet_complete(self):
        replace = extract.os.replace
        inspected = []

        def checked_replace(source, target):
            self.assertTrue(str(source).endswith(".tmp"))
            self.assertFalse(Path(target).exists())
            inspected.append(pq.read_table(source).num_rows)
            return replace(source, target)

        with patch.object(extract.os, "replace", side_effect=checked_replace):
            self.assertEqual(self.run_cli(), 0)
        self.assertEqual(inspected, [1, 1])

    def test_write_error_cleans_temporary_and_records_error(self):
        with patch.object(extract.pq, "write_table", side_effect=OSError("Fallo sintético")):
            self.assertEqual(self.run_cli(), 1)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])
        self.assertEqual(list(self.output.rglob("*.parquet")), [])
        self.assertEqual([r["status"] for r in self.rows()], ["error", "error"])

    def test_actual_disk_full_also_exits_three(self):
        with patch.object(extract.pq, "write_table", side_effect=OSError(errno.ENOSPC, "Lleno")):
            self.assertEqual(self.run_cli(), 3)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])
        self.assertEqual(list(self.output.rglob("*.parquet")), [])

    def test_unrecoverable_entry_error_is_recorded_before_stopping(self):
        self.archive = nested_zip(self.root, inner_zip([
            local_entry(SENSOR, b"unknown", method=0, descriptor=True)]))
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.rows()[0]["status"], "error")
        self.assertIn("no se puede delimitar", self.rows()[0]["error"])

    def test_progress_includes_counts_bytes_and_speed(self):
        ticks = iter(range(0, 100000, 61))
        output = io.StringIO()
        with patch.object(extract.time, "monotonic", side_effect=lambda: next(ticks)), \
                redirect_stderr(output):
            self.assertEqual(extract.main(self.args), 0)
        for field in ("Vistas:", "procesadas:", "flujo:", "velocidad:", "MiB/s"):
            self.assertIn(field, output.getvalue())

    def test_disk_drop_during_write_preserves_previous_output(self):
        self.assertEqual(self.run_cli(), 0)
        target = self.output / "power/home105_sensor5283.parquet"
        original = target.read_bytes()
        real_check = extract._check_disk
        written = False
        write = extract.pq.write_table

        def write_then_drop(*args, **kwargs):
            nonlocal written
            write(*args, **kwargs)
            written = True

        def check(path, minimum):
            if written:
                raise extract.LowDiskError("Disco lleno simulado")
            return real_check(path, minimum)

        with patch.object(extract.pq, "write_table", side_effect=write_then_drop), \
                patch.object(extract, "_check_disk", side_effect=check):
            self.assertEqual(self.run_cli(), 3)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_unselected_entries_are_only_drained(self):
        self.selection.write_text("[]", encoding="utf-8")
        with patch.object(extract, "aggregate", side_effect=AssertionError("No debe agregar")):
            self.assertEqual(self.run_cli(), 0)
        self.assertFalse((self.output / "manifest.jsonl").exists())

    def test_crc_error_does_not_publish_and_next_entry_is_processed(self):
        payload = gzip.compress(b"2020-01-01 00:00:00,100\n")
        self.archive = nested_zip(self.root, inner_zip([
            local_entry(SENSOR, payload, corrupt_crc=True), local_entry(SECOND, payload)]))
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual([r["status"] for r in self.rows()], ["error", "ok"])
        self.assertFalse((self.output / "power/home105_sensor5283.parquet").exists())

    def test_resume_after_partial_manifest_and_missing_output(self):
        self.assertEqual(self.run_cli("--max-entries", "2"), 0)
        with (self.output / "manifest.jsonl").open("a", encoding="utf-8") as stream:
            stream.write('{"name":')
        self.assertEqual(self.run_cli("--resume"), 0)
        self.assertEqual(self.run_cli("--resume"), 0)
        target = self.output / "power/home105_sensor5283.parquet"
        target.rename(target.with_suffix(".backup"))
        self.assertEqual(self.run_cli("--resume"), 0)
        self.assertTrue(target.exists())

    def test_cli_runs_with_isolation_and_different_working_directory(self):
        result = subprocess.run([sys.executable, "-I", str(Path(extract.__file__).resolve()),
                                 *self.args], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.rows()), 2)

    def test_invalid_selection_and_missing_zip_fail_cleanly(self):
        self.selection.write_text('[{"kind": "predict"}]', encoding="utf-8")
        self.assertEqual(self.run_cli(), 1)
        self.selection.write_text("[]", encoding="utf-8")
        self.assertEqual(self.run_cli("--zip", str(self.root / "missing.zip")), 1)


if __name__ == "__main__":
    unittest.main()