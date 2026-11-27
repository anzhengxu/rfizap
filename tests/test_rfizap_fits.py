"""Regression coverage for legacy PSRFITS headers and byte-preserving writes."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rfizap_fits as fits

SHAPE = (2, 2, 3, 16)
ZAP = np.array([[True, False, False], [False, False, True]])
WEIGHTS = np.array([[1.0, 0.5, 0.0], [0.25, 1.0, 2.0]])


def header_bytes(items):
    cards = []
    for key, value in items:
        if isinstance(value, str):
            value = "'" + value + "'"
        elif isinstance(value, bool):
            value = 'T' if value else 'F'
        cards.append(f'{key:8}= {str(value):20}'.ljust(80).encode('ascii'))
    raw = b''.join(cards) + b'END'.ljust(80)
    return raw.ljust((len(raw) + 2879) // 2880 * 2880, b' ')


def fixture(path, missing=(), dimensions=None, form='3E', scale=1, zero=0, checksums=True):
    dims = dict(NPOL=2, NCHAN=3, NBIN=16)
    dims.update(dimensions or {})
    primary = header_bytes([('SIMPLE', True), ('BITPIX', 8), ('NAXIS', 0), ('EXTEND', True)])
    items = [('XTENSION', 'BINTABLE'), ('BITPIX', 8), ('NAXIS', 2),
             ('NAXIS1', 212), ('NAXIS2', 2), ('PCOUNT', 0), ('GCOUNT', 1),
             ('TFIELDS', 3), ('EXTNAME', 'SUBINT'),
             ('TTYPE1', 'TSUBINT'), ('TFORM1', '1D'),
             ('TTYPE2', 'DAT_WTS'), ('TFORM2', form),
             ('TSCAL2', scale), ('TZERO2', zero),
             ('TTYPE3', 'DATA'), ('TFORM3', '96I'), ('TDIM3', '(16,3,2)')]
    items += [(key, value) for key, value in dims.items() if key not in missing]
    if checksums:
        items += [('DATASUM', '0'), ('CHECKSUM', '0000000000000000')]
    table_header = header_bytes(items)
    rows = []
    for row in range(2):
        rows.append(np.array([20.0 + row], dtype='>f8').tobytes())
        rows.append(np.array((WEIGHTS[row] - zero) / scale, dtype='>f4').tobytes())
        rows.append(np.arange(row * 96, (row + 1) * 96, dtype='>i2').tobytes())
    data = b''.join(rows).ljust(2880, b'\0')
    path.write_bytes(primary + table_header + data)


class LegacyDimensions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.src = Path(self.temp.name) / 'in.rf'
        self.dst = Path(self.temp.name) / 'out.ar'

    def verify_write(self, missing=(), reset=None, scale=1, zero=0, checksums=True, zap=ZAP):
        fixture(self.src, missing, scale=scale, zero=zero, checksums=checksums)
        before = self.src.read_bytes()
        fits.write_weights(self.src, self.dst, zap, SHAPE, reset)
        self.assertEqual(self.src.read_bytes(), before)
        with self.dst.open('rb') as stream:
            header, cards, start, data, end = list(fits._headers(stream))[1]
            out = self.dst.read_bytes()
            allowed = set()
            for row in range(2):
                pos = data + row * 212 + 8
                actual = np.frombuffer(out[pos:pos + 12], dtype='>f4') * scale + zero
                expected = WEIGHTS[row].copy() if reset is None else np.full(3, reset)
                expected[zap[row]] = 0
                np.testing.assert_allclose(actual, expected)
                if reset is not None or zap[row].any():
                    allowed.update(range(pos, pos + 12))
            for key in ('DATASUM', 'CHECKSUM'):
                if key in cards:
                    allowed.update(range(cards[key], cards[key] + 80))
            self.assertTrue(all(a == b or i in allowed for i, (a, b) in enumerate(zip(before, out))))
            self.assertEqual(len(before), len(out))
            if checksums:
                self.assertEqual(fits._checksum(stream, start, end), 0xffffffff)
                self.assertEqual(int(header['DATASUM']), fits._checksum(stream, data, end))
            for key in missing:
                self.assertNotIn(key, header)

    def test_all_missing_dimension_combinations(self):
        keys = ('NPOL', 'NCHAN', 'NBIN')
        for n in range(4):
            for missing in itertools.combinations(keys, n):
                with self.subTest(missing=missing):
                    self.verify_write(missing)

    def test_reset_and_scaled_weights(self):
        self.verify_write(('NPOL', 'NCHAN'), reset=1.5, scale=0.5, zero=0.25)

    def test_no_checksum_cards(self):
        self.verify_write(('NCHAN',), checksums=False)

    def test_no_zapped_cells(self):
        self.verify_write(('NPOL',), zap=np.zeros((2, 3), dtype=bool))

    def test_explicit_dimension_conflicts(self):
        for key in ('NPOL', 'NCHAN', 'NBIN'):
            with self.subTest(key=key):
                fixture(self.src, dimensions={key: 999})
                with self.assertRaisesRegex(ValueError, 'shape mismatch'):
                    fits.write_weights(self.src, self.dst, ZAP, SHAPE)
                self.assertFalse(self.dst.exists())

    def test_missing_nchan_still_checks_weight_count(self):
        fixture(self.src, missing=('NCHAN',), form='2E')
        with self.assertRaisesRegex(ValueError, 'unsupported DAT_WTS format'):
            fits.write_weights(self.src, self.dst, ZAP, SHAPE)
        self.assertFalse(self.dst.exists())

    def test_mask_shape_conflict(self):
        fixture(self.src, missing=('NPOL', 'NCHAN', 'NBIN'))
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            fits.write_weights(self.src, self.dst, ZAP[:, :2], SHAPE)
        self.assertFalse(self.dst.exists())



if __name__ == '__main__':
    unittest.main(verbosity=2)
