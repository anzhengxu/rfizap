"""EPS publication, plot labels, and output/review directory integration."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import check_dependencies
import rficheck
import rfizap


class DiagnosticOutput(unittest.TestCase):
    def test_eps_diagnostics_render_and_display_requested_labels(self):
        code = np.zeros((2, 4), dtype=int)
        profile = np.exp(-.5 * ((np.arange(32) - 10) / 2) ** 2)
        off = np.arange(32) > 16
        diag = dict(R0=1, rad_map=np.zeros((2, 4)), rad_ok=True, off=off)
        tp = np.tile(profile, (2, 1))
        ft = np.tile(profile, (4, 1))
        save = rfizap.save_eps
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {'MPLCONFIGDIR': directory}):
            for verdict, label, colour in (('pass', 'passed', '#18733c'),
                                            ('need_recheck', 'recheck', '#b58900'),
                                            ('fail', 'failed', '#b52229')):
                with self.subTest(verdict=verdict):
                    destination = Path(directory) / f'{label}.eps'
                    def inspect_and_save(fig, path):
                        self.assertEqual(fig.texts[0].get_text(), label)
                        self.assertEqual(fig.texts[0].get_color(), colour)
                        save(fig, path)
                    with patch.object(rfizap, 'save_eps', side_effect=inspect_and_save):
                        rfizap.plot(destination, 'Test observation', {}, code, diag,
                                    (profile, profile), (10, 10), ft, tp, 1,
                                    (ft, tp), None, verdict)
                    content = destination.read_bytes()
                    self.assertTrue(content.startswith(b'%!PS-Adobe-3.0 EPSF-3.0'))
                    self.assertIn(b'%%BoundingBox:', content)
                    self.assertIn(b'/FontType 42', content)
                    if shutil.which('gs'):
                        subprocess.run(['gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE',
                                        '-sDEVICE=nullpage', str(destination)],
                                       check=True, capture_output=True, timeout=30)
            self.assertFalse(list(Path(directory).glob('*.png')))
            self.assertFalse(list(Path(directory).glob('*.tmp')))

    def test_failed_eps_write_keeps_previous_figure(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'X.eps'
            target.write_bytes(b'previous EPS')
            def fail(stream, **kwargs):
                stream.write(b'partial EPS')
                raise OSError('write failed')
            fig = unittest.mock.Mock()
            fig.savefig.side_effect = fail
            with self.assertRaisesRegex(OSError, 'write failed'):
                rfizap.save_eps(fig, target)
            self.assertEqual(target.read_bytes(), b'previous EPS')
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_resume_finds_results_in_all_new_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / 'X.rf'
            options = argparse.Namespace(outdir=root, ext='ar')
            products = rfizap.output_products(src, options)
            self.assertEqual({p.parent.name for p in products}, set(rficheck.DESTINATIONS))
            self.assertIn(root / 'passed/X.zap.eps', products)
            self.assertIn(root / 'passed/X.zap.ps', products)
            self.assertFalse(any(p.suffix == '.png' for p in products))
            for category in rficheck.DESTINATIONS:
                target = root / category
                target.mkdir()
                archive = target / 'X.ar'
                archive.touch()
                report = target / 'X.zap.json'
                report.write_text(json.dumps(dict(input=str(src), output=str(archive),
                                                  verdict='pass', status='ok')))
                self.assertEqual(rfizap.completed_output(src, options), report)
                report.unlink()


class ReviewDependencies(unittest.TestCase):
    def test_headless_probe_uses_no_python_gui_libraries(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(check_dependencies.shutil, 'which', return_value='/usr/bin/tool'), \
             patch.object(check_dependencies.importlib, 'import_module') as imports, \
             patch.object(check_dependencies.subprocess, 'run') as run:
            state = check_dependencies.review_state(check_display=False)
        imports.assert_not_called()
        run.assert_not_called()
        self.assertFalse(state['missing'])
        self.assertIsNotNone(state['display'])

    def test_native_wayland_needs_xwayland_for_feh(self):
        with patch.dict(os.environ, {'WAYLAND_DISPLAY':'wayland-0'}, clear=True), \
             patch.object(check_dependencies.shutil,'which',return_value='/usr/bin/tool'):
            state = check_dependencies.review_state(check_display=False)
        self.assertIsNotNone(state['display'])

    def test_dependency_check_exercises_ghostscript_renderer(self):
        result = subprocess.CompletedProcess([], 1, '', 'device missing')
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(check_dependencies.shutil,'which',return_value='/usr/bin/tool'), \
             patch.object(check_dependencies.subprocess,'run',return_value=result) as run:
            state = check_dependencies.review_state()
        self.assertIn('gs', state['missing'])
        self.assertIn('-sDEVICE=png16m',run.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
