"""Lector secuencial de ZIP anidados: nunca busca ni extrae archivos a disco."""

import io
import struct
import zipfile
import zlib

BLOCK = 1024 * 1024


class _Source:
    """Admite devolver el pequeño adelanto que deja el descompresor."""

    def __init__(self, stream, on_read=None):
        self.stream = stream
        self.pending = b""
        self.bytes_read = 0
        self.on_read = on_read

    def read(self, size):
        result = self.pending[:size]
        self.pending = self.pending[len(result):]
        while len(result) < size:
            data = self.stream.read(size - len(result))
            if not data:
                break
            self.bytes_read += len(data)
            result += data
            if self.on_read:
                self.on_read(self.bytes_read)
        return result

    def exact(self, size):
        data = self.read(size)
        if len(data) != size:
            raise zipfile.BadZipFile("ZIP interno truncado")
        return data

    def unread(self, data):
        self.pending = data + self.pending


class Entry:
    """Una entrada de un flujo compartido; consumirla antes de pedir la siguiente.

    skip() omite bytes comprimidos sin verificar CRC. open() comprueba CRC y
    tamaños al llegar al final; cerrar el flujo también drena y comprueba.
    """

    def __init__(self, source, name, method, flag, crc, csize, usize, zip64=False):
        self.name, self.method, self.flag = name, method, flag
        self.crc, self.csize, self.usize = crc, csize, usize
        self._source, self._zip64 = source, zip64
        self._stream = None
        self.done = False

    @property
    def bytes_read(self):
        return self._source.bytes_read

    def skip(self):
        if self.done:
            return
        if self._stream is not None:
            while self._stream.read(BLOCK):
                pass
        elif self.flag & 8:
            with self.open() as stream:
                while stream.read(BLOCK):
                    pass
        else:
            left = self.csize
            while left:
                size = min(left, BLOCK)
                self._source.exact(size)
                left -= size
            self.done = True

    def open(self):
        if self._stream is not None or self.done:
            raise ValueError("La entrada ya se ha abierto o consumido")
        if self.flag & 1:
            raise zipfile.BadZipFile("No se admiten entradas cifradas")
        if self.method not in (0, 8):
            raise zipfile.BadZipFile(f"Método ZIP no admitido: {self.method}")
        if self.method == 0 and self.flag & 8:
            raise zipfile.BadZipFile("Método 0 con descriptor: no se puede delimitar")
        self._stream = _EntryStream(self)
        return self._stream

    def _descriptor(self, csize, usize):
        # El descriptor puede llevar firma o no, y tamaños de 32 o 64 bits.
        data = self._source.read(24)
        offsets = (4, 0) if data.startswith(b"PK\x07\x08") else (0,)
        # Probar primero 64 bits resuelve el caso vacío sin centinelas ZIP64:
        # sus primeros 12 bytes también podrían parecer un descriptor de 32.
        widths = (8, 4)
        for offset in offsets:
            for width in widths:
                end = offset + 4 + 2 * width
                if len(data) < end:
                    continue
                fmt = "<IQQ" if width == 8 else "<III"
                crc, cs, us = struct.unpack(fmt, data[offset:end])
                if (cs, us) == (csize, usize):
                    self._source.unread(data[end:])
                    self.crc, self.csize, self.usize = crc, cs, us
                    return
        raise zipfile.BadZipFile("Descriptor de datos truncado o tamaños incorrectos")

    def _blocks(self):
        decoder = zlib.decompressobj(-15) if self.method == 8 else None
        crc = csize = usize = 0
        left = self.csize
        descriptor = bool(self.flag & 8)
        while descriptor or left:
            data = self._source.read(BLOCK if descriptor else min(left, BLOCK))
            if not data:
                raise zipfile.BadZipFile("Datos de entrada truncados")
            left -= len(data)
            if decoder is None:
                csize += len(data)
                usize += len(data)
                crc = zlib.crc32(data, crc)
                yield data
                continue
            while data:
                try:
                    output = decoder.decompress(data, BLOCK)
                except zlib.error as exc:
                    raise zipfile.BadZipFile(f"Deflate inválido: {self.name}") from exc
                tail = decoder.unused_data if decoder.eof else decoder.unconsumed_tail
                csize += len(data) - len(tail)
                if output:
                    usize += len(output)
                    crc = zlib.crc32(output, crc)
                    yield output
                if decoder.eof:
                    if descriptor:
                        self._source.unread(tail)
                    elif tail or left:
                        raise zipfile.BadZipFile("Tamaño comprimido incorrecto")
                    break
                data = tail
            if decoder.eof:
                break
        if decoder is not None and not decoder.eof:
            raise zipfile.BadZipFile("Deflate incompleto")
        if descriptor:
            self._descriptor(csize, usize)
        self.done = True  # Ya estamos en la frontera siguiente, incluso si falla CRC.
        if (csize, usize) != (self.csize, self.usize):
            raise zipfile.BadZipFile(f"Tamaños incorrectos: {self.name}")
        if crc != self.crc:
            raise zipfile.BadZipFile(f"CRC32 incorrecto: {self.name}")


class _EntryStream(io.RawIOBase):
    def __init__(self, entry):
        super().__init__()
        self.entry = entry
        self.blocks = entry._blocks()
        self.pending = b""

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError("Flujo cerrado")
        if not buffer:
            return 0
        if not self.pending:
            self.pending = next(self.blocks, b"")
        size = min(len(buffer), len(self.pending))
        buffer[:size] = self.pending[:size]
        self.pending = self.pending[size:]
        return size

    def close(self):
        if not self.closed:
            try:
                while self.read(BLOCK):
                    pass
            finally:
                super().close()


def iter_entries(outer_zip: str, inner_name: str, *, on_read=None):
    """Recorre cabeceras locales; on_read recibe bytes leídos del ZIP interno.

    El ZIP externo sí tiene directorio accesible mediante zipfile. El interno
    se consume exclusivamente hacia delante, incluidos los saltos de entradas.
    """
    with zipfile.ZipFile(outer_zip) as outer, outer.open(inner_name) as inner:
        source = _Source(inner, on_read)
        while True:
            signature = source.read(4)
            if signature != b"PK\x03\x04":
                if signature and len(signature) < 4:
                    raise zipfile.BadZipFile("Cabecera local truncada")
                return
            header = struct.unpack("<5H3I2H", source.exact(26))
            _, flag, method, _, _, crc, csize, usize, nlen, xlen = header
            name = source.exact(nlen).decode("utf-8" if flag & 0x800 else "cp437")
            extra = source.exact(xlen)
            zip64 = csize == 0xFFFFFFFF or usize == 0xFFFFFFFF
            if zip64:
                position = 0
                found = False
                while position + 4 <= len(extra):
                    tag, length = struct.unpack_from("<HH", extra, position)
                    position += 4
                    field = extra[position:position + length]
                    position += length
                    if tag != 1:
                        continue
                    required = 8 * ((usize == 0xFFFFFFFF) + (csize == 0xFFFFFFFF))
                    if len(field) < required:
                        raise zipfile.BadZipFile("Campo ZIP64 incompleto")
                    offset = 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack_from("<Q", field, offset)[0]
                        offset += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack_from("<Q", field, offset)[0]
                    found = True
                    break
                if not found:
                    raise zipfile.BadZipFile("Falta campo extra ZIP64")
            entry = Entry(source, name, method, flag, crc, csize, usize, zip64)
            yield entry
            entry.skip()