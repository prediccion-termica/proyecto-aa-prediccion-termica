"""Pruebas del ZIP secuencial; no se abre ningún dataset real."""

import gzip
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ideal.zipstream import BLOCK, iter_entries
from conftest import inner_zip, local_entry, nested_zip


class ZipStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def archive(self, entries):
        return nested_zip(self.temp.name, inner_zip(entries))

    def test_outer_descriptor_and_sequential_skip(self):
        payload = gzip.compress(b"2020-01-01 00:00:00,100\n")
        path = self.archive([local_entry("sensordata/", b"", method=0),
                             local_entry("omitido", b"x" * (BLOCK + 21)),
                             local_entry("sensor.csv.gz", payload)])
        with zipfile.ZipFile(path) as outer:
            self.assertEqual(outer.infolist()[0].flag_bits, 0x808)
        before = list(Path(self.temp.name).iterdir())
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        self.assertEqual(next(entries).name, "sensordata/")
        entry = next(entries)
        self.assertEqual(entry.name, "omitido")
        entry.skip()
        entry = next(entries)
        with io.BufferedReader(entry.open()) as stream:
            self.assertEqual(gzip.GzipFile(fileobj=stream).read(), gzip.decompress(payload))
        self.assertIsNone(next(entries, None))
        self.assertEqual(list(Path(self.temp.name).iterdir()), before)

    def test_crc_error(self):
        path = self.archive([local_entry("bad", b"abc", corrupt_crc=True),
                             local_entry("good", b"def")])
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        with self.assertRaisesRegex(zipfile.BadZipFile, "CRC32"):
            with next(entries).open() as stream:
                stream.read()
        with next(entries).open() as stream:
            self.assertEqual(stream.read(), b"def")

    def test_zip64_local_sizes(self):
        path = self.archive([local_entry("large", b"abc" * 1000, zip64=True)])
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        entry = next(entries)
        self.assertEqual(entry.usize, 3000)
        with entry.open() as stream:
            self.assertEqual(stream.read(), b"abc" * 1000)

    def test_zip64_when_only_one_size_uses_extra(self):
        for offset in (18, 22):
            with self.subTest(offset=offset):
                data = bytearray(local_entry("x", b"hello", zip64=True))
                # Extra ZIP64 empieza tras los 30 bytes fijos y el nombre.
                actual = 5 if offset == 22 else 7
                struct.pack_into("<I", data, offset, actual)
                struct.pack_into("<H", data, 33, 8)
                if offset == 22:
                    # Solo csize es centinela: su tamaño va primero en el extra.
                    struct.pack_into("<Q", data, 35, 7)
                del data[43:51]
                struct.pack_into("<H", data, 28, 40)
                path = nested_zip(self.temp.name, data)
                entries = iter_entries(path, "household_sensors.zip")
                try:
                    with next(entries).open() as stream:
                        self.assertEqual(stream.read(), b"hello")
                finally:
                    entries.close()

    def test_standard_library_inner_zip_and_empty_stream(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as inner:
            inner.writestr("a.csv.gz", gzip.compress(b"synthetic\n"))
            inner.writestr("b", b"")
        path = nested_zip(self.temp.name, buffer.getvalue())
        names = []
        for entry in iter_entries(path, "household_sensors.zip"):
            names.append(entry.name)
            with entry.open() as stream:
                content = stream.read()
            if entry.name == "a.csv.gz":
                self.assertEqual(gzip.decompress(content), b"synthetic\n")
            else:
                self.assertEqual(content, b"")
        self.assertEqual(names, ["a.csv.gz", "b"])
        path = nested_zip(self.temp.name, b"")
        self.assertEqual(list(iter_entries(path, "household_sensors.zip")), [])

    def test_descriptors_all_variants_and_next_boundary(self):
        for zip64 in (False, True):
            for signature in (False, True):
                with self.subTest(zip64=zip64, signature=signature):
                    payload = b"z" * (3 * BLOCK + 17)
                    path = self.archive([
                        local_entry("first", payload, descriptor=True,
                                    zip64=zip64, signature=signature),
                        local_entry("second", b"next", method=0)])
                    entries = iter_entries(path, "household_sensors.zip")
                    try:
                        first = next(entries)
                        total = 0
                        with first.open() as stream:
                            while data := stream.read(BLOCK):
                                self.assertLessEqual(len(data), BLOCK)
                                total += len(data)
                        self.assertEqual(total, len(payload))
                        self.assertEqual(first.usize, len(payload))
                        with next(entries).open() as stream:
                            self.assertEqual(stream.read(), b"next")
                        self.assertIsNone(next(entries, None))
                    finally:
                        entries.close()

    def test_descriptor_skip_and_crc_error(self):
        path = self.archive([local_entry("skip", b"abc", descriptor=True),
                             local_entry("bad", b"def", descriptor=True, corrupt_crc=True)])
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        next(entries).skip()
        with self.assertRaisesRegex(zipfile.BadZipFile, "CRC32"):
            next(entries).skip()

    def test_empty_64_bit_descriptor_without_local_sentinels(self):
        for signature in (False, True):
            with self.subTest(signature=signature):
                first = bytearray(local_entry("empty", b"", descriptor=True,
                                              zip64=True, signature=signature))
                struct.pack_into("<II", first, 18, 0, 0)
                path = self.archive([first, local_entry("next", b"end")])
                entries = iter_entries(path, "household_sensors.zip")
                try:
                    with next(entries).open() as stream:
                        self.assertEqual(stream.read(), b"")
                    with next(entries).open() as stream:
                        self.assertEqual(stream.read(), b"end")
                finally:
                    entries.close()

    def test_stored_descriptor_fails_clearly(self):
        path = self.archive([local_entry("bad", b"abc", method=0, descriptor=True)])
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        with self.assertRaisesRegex(zipfile.BadZipFile, "no se puede delimitar"):
            next(entries).skip()

    def test_closing_early_drains_and_verifies(self):
        path = self.archive([local_entry("first", b"x" * (BLOCK + 1)),
                             local_entry("second", b"last")])
        entries = iter_entries(path, "household_sensors.zip")
        self.addCleanup(entries.close)
        with next(entries).open() as stream:
            self.assertEqual(stream.read(1), b"x")
        self.assertEqual(next(entries).name, "second")

    def test_truncation_and_missing_zip64(self):
        for content in (b"PK\x03\x04abc", local_entry("x", b"abc")[:-2]):
            with self.subTest(content=content[:10]):
                path = nested_zip(self.temp.name, content)
                with self.assertRaises(zipfile.BadZipFile):
                    for entry in iter_entries(path, "household_sensors.zip"):
                        entry.skip()
        data = bytearray(local_entry("x", b"abc"))
        struct.pack_into("<I", data, 18, 0xFFFFFFFF)
        path = nested_zip(self.temp.name, data)
        with self.assertRaisesRegex(zipfile.BadZipFile, "ZIP64"):
            list(iter_entries(path, "household_sensors.zip"))


if __name__ == "__main__":
    unittest.main()