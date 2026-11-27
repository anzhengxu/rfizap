"""Edit uncompressed PSRFITS weights without re-encoding any observation data."""
import math
import re
import shutil
from pathlib import Path

import numpy as np


def is_fits(path):
    with open(path, 'rb') as stream:
        return stream.read(9) == b'SIMPLE  ='


def _headers(stream):
    size = stream.seek(0, 2)
    stream.seek(0)
    while stream.tell() < size:
        start, header, cards = stream.tell(), {}, {}
        ended = False
        while not ended:
            block = stream.read(2880)
            if len(block) != 2880:
                raise ValueError('truncated FITS header')
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode('ascii')
                key = card[:8].strip()
                if key == 'END':
                    ended = True
                    break
                if card[8:10] != '= ':
                    continue
                raw = card[10:].strip()
                if raw.startswith("'"):
                    match = re.match(r"'((?:''|[^'])*)'", raw)
                    if match is None:
                        raise ValueError(f'invalid FITS string: {key}')
                    value = match[1].replace("''", "'").rstrip()
                else:
                    raw = raw.split('/')[0].strip()
                    if raw in ('T', 'F'):
                        value = raw == 'T'
                    else:
                        try:
                            value = int(raw)
                        except ValueError:
                            value = float(raw.replace('D', 'E'))
                header[key] = value
                cards[key] = stream.tell() - 2880 + i
        data = stream.tell()
        naxis = header.get('NAXIS', 0)
        count = math.prod(header[f'NAXIS{i}'] for i in range(1, naxis + 1)) if naxis else 0
        length = (count + header.get('PCOUNT', 0)) * header.get('GCOUNT', 1) * abs(header['BITPIX']) // 8
        end = data + (length + 2879) // 2880 * 2880
        if end > size:
            raise ValueError('truncated FITS data')
        yield header, cards, start, data, end
        stream.seek(end)


def _column_size(form):
    match = re.fullmatch(r'(\d*)([LXBIJKAEDCMPQ])(?:[LXBIJKAEDCM])?(?:\(\d+\))?', form)
    if match is None:
        raise ValueError(f'unsupported FITS column format: {form}')
    count, kind = int(match[1] or 1), match[2]
    return ((count + 7) // 8 if kind == 'X' else
            count * dict(L=1, B=1, I=2, J=4, K=8, A=1, E=4, D=8, C=8, M=16, P=8, Q=16)[kind])


def _checksum(stream, start, end):
    """FITS 32-bit one's-complement sum of a padded header/data region."""
    stream.seek(start)
    total = 0
    while stream.tell() < end:
        block = stream.read(min(4 * 1024 * 1024, end - stream.tell()))
        if not block or len(block) % 4:
            raise ValueError('invalid FITS checksum region')
        total += int(np.frombuffer(block, dtype='>u4').sum(dtype=np.uint64))
        total = (total & 0xffffffff) + (total >> 32)
    while total >> 32:
        total = (total & 0xffffffff) + (total >> 32)
    return total


def _encode_checksum(total):
    value = (~total) & 0xffffffff
    encoded = [0] * 16
    for i in range(4):
        quotient, remainder = divmod((value >> (24 - 8 * i)) & 255, 4)
        chars = [quotient + 48 + remainder, quotient + 48, quotient + 48, quotient + 48]
        for j in (0, 2):
            while any(58 <= c <= 64 or 91 <= c <= 96 for c in chars[j:j + 2]):
                chars[j] += 1
                chars[j + 1] -= 1
        for j in range(4):
            encoded[4 * j + i] = chars[j]
    encoded = encoded[-1:] + encoded[:-1]
    return bytes(encoded).decode('ascii')


def _write_card(stream, position, key, value):
    stream.seek(position)
    original = stream.read(80)
    # Retain the existing card's comment and trailing padding.
    card = f'{key:8}= {value:20}'.encode('ascii') + original[30:]
    stream.seek(position)
    stream.write(card)


def _verify_unchanged(src, dst, allowed):
    """Compare every byte outside the explicitly permitted weight/checksum fields."""
    if Path(src).stat().st_size != Path(dst).stat().st_size:
        raise RuntimeError('FITS file size changed')
    cursor = 0
    with open(src, 'rb') as original, open(dst, 'rb') as result:
        for start, end in sorted(allowed) + [(Path(src).stat().st_size,) * 2]:
            original.seek(cursor)
            result.seek(cursor)
            remaining = start - cursor
            while remaining > 0:
                count = min(4 * 1024 * 1024, remaining)
                if original.read(count) != result.read(count):
                    raise RuntimeError('FITS bytes outside DAT_WTS/checksums changed')
                remaining -= count
            cursor = end


def write_weights(src, dst, zap, shape, reset=None):
    """Copy a PSRFITS file and change only SUBINT/DAT_WTS plus existing checksums."""
    with open(src, 'rb') as stream:
        matches = [entry for entry in _headers(stream) if entry[0].get('EXTNAME') == 'SUBINT']
    if len(matches) != 1:
        raise ValueError('expected one PSRFITS SUBINT table')
    header, cards, start, data, end = matches[0]
    nt, npol, nc, nb = shape
    # Older PSRFITS files can omit dimension keywords that PSRCHIVE can
    # recover from other metadata. Use its loaded dimensions for missing
    # keywords, but still reject any explicit mismatch. DAT_WTS below
    # independently checks the channel count; write_archive also reloads
    # the output with PSRCHIVE to verify all dimensions and weights.
    actual = (header['NAXIS2'], header.get('NPOL', npol),
              header.get('NCHAN', nc), header.get('NBIN', nb))
    if actual != shape or zap.shape != (nt, nc):
        raise ValueError(f'PSRFITS shape mismatch: {actual} != {shape}')
    offset = 0
    for column in range(1, header['TFIELDS'] + 1):
        form = header[f'TFORM{column}']
        if header[f'TTYPE{column}'] == 'DAT_WTS':
            break
        offset += _column_size(form)
    else:
        raise ValueError('PSRFITS SUBINT has no DAT_WTS column')
    match = re.fullmatch(r'(\d*)([ED])', form)
    if match is None or int(match[1] or 1) != nc:
        raise ValueError(f'unsupported DAT_WTS format: {form}')
    dtype = np.dtype('>f4' if match[2] == 'E' else '>f8')
    width, row_size = nc * dtype.itemsize, header['NAXIS1']
    if offset + width > row_size:
        raise ValueError('DAT_WTS exceeds FITS row size')
    scale, zero = float(header.get(f'TSCAL{column}', 1)), float(header.get(f'TZERO{column}', 0))
    if not np.isfinite(scale) or scale == 0 or not np.isfinite(zero):
        raise ValueError('invalid DAT_WTS scaling')
    shutil.copyfile(src, dst)
    allowed = []
    with open(dst, 'r+b') as stream:
        rows = range(nt) if reset is not None else np.flatnonzero(zap.any(1))
        for t in rows:
            position = data + int(t) * row_size + offset
            stream.seek(position)
            raw = np.frombuffer(stream.read(width), dtype=dtype).copy()
            if reset is not None:
                raw[:] = (reset - zero) / scale
            raw[zap[t]] = (0.0 - zero) / scale
            stream.seek(position)
            stream.write(raw.tobytes())
            allowed.append((position, position + width))
        if 'DATASUM' in cards:
            total = _checksum(stream, data, end)
            _write_card(stream, cards['DATASUM'], 'DATASUM', f"'{total}'".ljust(20))
            allowed.append((cards['DATASUM'], cards['DATASUM'] + 80))
        if 'CHECKSUM' in cards:
            _write_card(stream, cards['CHECKSUM'], 'CHECKSUM', "'0000000000000000'".ljust(20))
            checksum = _encode_checksum(_checksum(stream, start, end))
            _write_card(stream, cards['CHECKSUM'], 'CHECKSUM', f"'{checksum}'".ljust(20))
            if _checksum(stream, start, end) != 0xffffffff:
                raise RuntimeError('FITS CHECKSUM verification failed')
            allowed.append((cards['CHECKSUM'], cards['CHECKSUM'] + 80))
    _verify_unchanged(src, dst, allowed)
