"""Fixtures exclusivamente sintéticas, compartidas por pruebas unittest."""

import io
from pathlib import Path
import struct
import zipfile
import zlib


class NonSeekable(io.BytesIO):
    def seekable(self):
        return False

    def seek(self, *args):
        raise io.UnsupportedOperation("Flujo secuencial sintético")


class UTF8ZipInfo(zipfile.ZipInfo):
    def _encodeFilenameFlags(self):
        return self.filename.encode("utf-8"), self.flag_bits | 0x800


def nested_zip(directory, inner_data, filename="synthetic.zip"):
    """El externo usa deflate y flags 0x808, como el archivo real."""
    buffer = NonSeekable()
    with zipfile.ZipFile(buffer, "w") as outer:
        info = UTF8ZipInfo("household_sensors.zip")
        info.compress_type = zipfile.ZIP_DEFLATED
        outer.writestr(info, inner_data)
    target = Path(directory) / filename
    target.write_bytes(buffer.getvalue())
    return target


def local_entry(name, data, *, method=8, descriptor=False, signature=True,
                zip64=False, corrupt_crc=False):
    """Cabecera manual para probar variantes sin depender del escritor ZIP."""
    if method == 8:
        compressor = zlib.compressobj(wbits=-15)
        compressed = compressor.compress(data) + compressor.flush()
    else:
        compressed = data
    crc = zlib.crc32(data) ^ int(corrupt_crc)
    cs, us = len(compressed), len(data)
    extra = struct.pack("<HH24s", 0xCAFE, 24, b"x" * 24)
    if zip64:
        extra = struct.pack("<HHQQ", 1, 16, us, cs) + extra
    header_cs, header_us = ((0xFFFFFFFF, 0xFFFFFFFF) if zip64 else
                            ((0, 0) if descriptor else (cs, us)))
    encoded = name.encode("utf-8")
    header = struct.pack("<4s5H3I2H", b"PK\x03\x04", 45 if zip64 else 20,
                         8 if descriptor else 0, method, 0, 0,
                         0 if descriptor else crc, header_cs, header_us,
                         len(encoded), len(extra))
    tail = b""
    if descriptor:
        tail = (b"PK\x07\x08" if signature else b"") + struct.pack(
            "<IQQ" if zip64 else "<III", crc, cs, us)
    return header + encoded + extra + compressed + tail


def inner_zip(entries):
    return b"".join(entries) + b"PK\x01\x02" + "directorio central sintético".encode()