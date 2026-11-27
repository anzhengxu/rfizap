"""Manual-review lifecycle and file safety without requiring GUI interaction."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import rficheck


class Viewer:
    def __init__(self):
        self.shown = []
        self.pumps = 0

    def show(self, path):
        if not path.is_file():
            raise AssertionError(f'Attempted to show missing image: {path}')
        self.shown.append(path.name)

    def pump(self):
        self.pumps += 1
        return True


class ManualReview(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = rficheck.prepare(self.root / 'recheck')
        self.viewer = Viewer()
        self.output = io.StringIO()
        redirect = contextlib.redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def observation(self, name='X', category='recheck', archive=True, verdict='need_recheck', ext='ar'):
        directory = self.root / category
        source = self.root / f'{name}.rf'
        source.write_bytes(b'original')
        image_path = directory / f'{name}.zap.eps'
        image_path.touch()
        ar = directory / f'{name}.{ext}'
        if archive:
            ar.write_bytes(b'automatic')
        report = dict(input=str(source), output=str(ar) if archive else None,
                      verdict=verdict, parameters={'strictness': 1.0})
        image_path.with_suffix('.json').write_text(json.dumps(report))
        return image_path, source, ar

    def saved(self, archive, viewer, suffix='.pazi', append=True):
        saved = (archive.with_name(archive.name + suffix) if append
                 else archive.with_suffix(suffix))
        saved.write_bytes(b'manual')
        return 0

    def review(self, keys, directory=None):
        keys = iter(keys)
        rficheck.review(directory or self.directory, viewer=self.viewer,
                        read_key=lambda: next(keys))

    def test_raw_save_and_continue_to_next_image(self):
        image_path, original, automatic = self.observation('A')
        next_png, _, _ = self.observation('B')
        def save(archive, viewer):
            self.assertEqual(archive.name, original.name)
            self.assertEqual(archive.read_bytes(), b'original')
            self.assertTrue(image_path.exists())
            self.assertNotIn(next_png.name, viewer.shown)
            return self.saved(archive, viewer)
        with patch.object(rficheck, 'run_pazi', side_effect=save):
            self.review('r1f')
        self.assertEqual(original.read_bytes(), b'original')
        self.assertEqual((self.root / 'passed/A.ar').read_bytes(), b'manual')
        self.assertFalse(image_path.exists())
        self.assertFalse(image_path.with_suffix('.json').exists())
        self.assertFalse(automatic.exists())
        self.assertTrue((self.root / 'failed/B.zap.eps').exists())
        self.assertFalse(list(self.root.glob('.rficheck-*')))

    def test_archive_save_suffix_variations_and_pass_replacement(self):
        for category in ('recheck', 'passed', 'failed'):
            for suffix in ('.pazi', '.rz'):
                for append in (True, False):
                    name = f'{category}-{suffix[1:]}-{append}'
                    with self.subTest(name=name):
                        image_path, original, ar = self.observation(name, category=category)
                        def save(archive, viewer):
                            self.assertEqual(archive.read_bytes(), b'automatic')
                            return self.saved(archive, viewer, suffix, append)
                        with patch.object(rficheck, 'run_pazi', side_effect=save):
                            rficheck.manual_review(image_path, '2', self.viewer, None)
                        self.assertEqual((self.root / 'passed' / f'{name}.ar').read_bytes(), b'manual')
                        self.assertFalse(image_path.exists())
                        self.assertEqual(original.read_bytes(), b'original')

    def test_custom_archive_extension_uses_report(self):
        image_path, _, _ = self.observation(ext='clean')
        def save(archive, viewer):
            self.assertEqual(archive.suffix, '.clean')
            return self.saved(archive, viewer, '.rz')
        with patch.object(rficheck, 'run_pazi', side_effect=save):
            self.review('r2')
        self.assertEqual((self.root / 'passed/X.ar').read_bytes(), b'manual')

    def test_retry_then_save(self):
        image_path, _, _ = self.observation()
        sessions = []
        def attempt(archive, viewer):
            sessions.append(archive.parent)
            if len(sessions) == 1:
                archive.write_bytes(b'unsaved changes')
                return 0
            self.assertEqual(archive.read_bytes(), b'automatic')
            return self.saved(archive, viewer)
        with patch.object(rficheck, 'run_pazi', side_effect=attempt):
            self.review('r21')
        self.assertEqual(len(set(sessions)), 2)
        self.assertFalse(image_path.exists())

    def test_abandon_moves_bundle_and_ignores_old_save(self):
        image_path, source, _ = self.observation()
        old = self.directory / 'X.ar.pazi'
        old.write_bytes(b'old save')
        (self.directory / 'X.zap.psh').touch()
        with patch.object(rficheck, 'run_pazi', return_value=0):
            self.review('r22')
        self.assertEqual(source.read_bytes(), b'original')
        for name in ('X.ar', 'X.zap.eps', 'X.zap.json', 'X.zap.psh', 'X.ar.pazi'):
            self.assertTrue((self.root / 'failed' / name).exists(), name)
        self.assertFalse((self.root / 'passed/X.ar').exists())

    def test_regenerate_failed_archive_save_or_abandon(self):
        for save in (True, False):
            for category in ('failed', 'recheck'):
                name = f'{category}-{save}'
                image_path, original, _ = self.observation(name, category, archive=False, verdict='fail')
                def regenerate(image, workspace, *, required):
                    self.assertTrue(required)
                    self.assertTrue(image.exists())
                    path = workspace / f'{name}.ar'
                    path.write_bytes(b'regenerated')
                    return path
                def run(archive, viewer):
                    self.assertEqual(archive.read_bytes(), b'regenerated')
                    return self.saved(archive, viewer) if save else 0
                with patch.object(rficheck, 'regenerate_archive', side_effect=regenerate) as regen, \
                     patch.object(rficheck, 'run_pazi', side_effect=run):
                    result = rficheck.manual_review(image_path, '2', self.viewer, lambda: '2')
                self.assertEqual(regen.call_count, 1)
                self.assertEqual(result, 'passed' if save else 'failed')
                target = self.root / result / f'{name}.ar'
                self.assertEqual(target.read_bytes(), b'manual' if save else b'regenerated')
                self.assertEqual(original.read_bytes(), b'original')
        self.assertFalse(list(self.root.glob('.rficheck-*')))

    def test_regeneration_replays_saved_settings_and_keeps_failed(self):
        image_path, source, _ = self.observation(category='failed', archive=False, verdict='fail')
        workspace = self.root / 'work'
        workspace.mkdir()
        options = argparse.Namespace(std=None, keep_failed=False, no_plot=False)
        def process(src, args):
            self.assertEqual(src, source)
            self.assertTrue(args.keep_failed)
            self.assertTrue(args.no_plot)
            self.assertFalse(args.dry_run)
            self.assertFalse(args.check)
            self.assertEqual(args.ext, 'ar')
            self.assertEqual(args.strictness, 1.0)
            generated = workspace / 'failed/X.ar'
            generated.parent.mkdir()
            generated.write_bytes(b'regenerated')
            return {'output': str(generated)}
        fake = types.SimpleNamespace(
            parser=lambda: types.SimpleNamespace(parse_args=lambda args: options),
            BASELINE_REVIEW_RATIO=.1, BASELINE_FAIL_RATIO=.2,
            QUALITY_WEIGHTS={'pulse': .3}, process=process)
        with patch.dict('sys.modules', {'rfizap': fake}):
            result = rficheck.regenerate_archive(image_path, workspace, required=True)
        self.assertEqual(result, workspace / 'X.ar')
        self.assertEqual(result.read_bytes(), b'regenerated')
        self.assertTrue(image_path.exists())

    def test_postpone_keeps_original_move_behavior(self):
        image_path, _, _ = self.observation()
        with patch.object(rficheck, 'run_pazi') as pazi:
            self.review('r3')
        pazi.assert_not_called()
        self.assertFalse(image_path.exists())
        self.assertTrue((self.root / 'rezap/X.zap.eps').exists())
        self.assertTrue((self.root / 'rezap/X.ar').exists())

    def test_ps_is_reviewed_and_both_plot_formats_move_together(self):
        a, _, _ = self.observation('A')
        a.rename(a.with_suffix('.ps'))
        b, _, _ = self.observation('B')
        b.with_suffix('.ps').touch()
        self.review('pf')
        self.assertEqual(self.viewer.shown, ['A.zap.ps', 'B.zap.eps'])
        self.assertTrue((self.root / 'passed/A.zap.ps').exists())
        self.assertTrue((self.root / 'failed/B.zap.eps').exists())
        self.assertTrue((self.root / 'failed/B.zap.ps').exists())

    def test_ps_manual_save_uses_matching_report_and_passed_name(self):
        image_path, _, _ = self.observation()
        ps = image_path.with_suffix('.ps')
        image_path.rename(ps)
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved):
            self.review('r1')
        self.assertEqual((self.root / 'passed/X.ar').read_bytes(), b'manual')
        self.assertFalse(ps.exists())

    def test_back_skips_immediately_completed_items(self):
        self.observation('A')
        self.observation('B')
        self.observation('C')
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved):
            self.review('pr2bff')
        self.assertEqual(self.viewer.shown,
                         ['A.zap.eps', 'B.zap.eps', 'C.zap.eps', 'A.zap.eps', 'C.zap.eps'])
        self.assertTrue((self.root / 'passed/B.ar').exists())
        self.assertTrue((self.root / 'failed/A.zap.eps').exists())

    def test_interrupt_preserves_completed_items_and_cancels_pending(self):
        a, _, _ = self.observation('A')
        b, _, _ = self.observation('B')
        c, _, _ = self.observation('C')
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved):
            with self.assertRaises(KeyboardInterrupt):
                self.review('pr2\x03')
        self.assertTrue(a.exists())
        self.assertFalse(b.exists())
        self.assertTrue(c.exists())
        self.assertEqual((self.root / 'passed/B.ar').read_bytes(), b'manual')

    def test_conflict_preserves_original_bundle_and_manual_save(self):
        image_path, _, ar = self.observation()
        target = self.root / 'passed/X.ar'
        target.write_bytes(b'existing')
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved):
            with self.assertRaises(FileExistsError):
                rficheck.manual_review(image_path, '2', self.viewer, None)
        self.assertTrue(image_path.exists())
        self.assertEqual(ar.read_bytes(), b'automatic')
        self.assertEqual(target.read_bytes(), b'existing')
        saves = list(self.root.glob('.rficheck-pazi-*/session-*/*.pazi'))
        self.assertEqual(len(saves), 1)
        self.assertEqual(saves[0].read_bytes(), b'manual')

    def test_publication_error_restores_bundle(self):
        image_path, _, ar = self.observation(category='passed')
        rename = Path.rename
        def fail_publication(source, target):
            if source.suffix == '.pazi':
                raise OSError('publication failure')
            return rename(source, target)
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved), \
             patch.object(Path, 'rename', fail_publication):
            with self.assertRaisesRegex(OSError, 'publication failure'):
                rficheck.manual_review(image_path, '2', self.viewer, None)
        self.assertTrue(image_path.exists())
        self.assertTrue(image_path.with_suffix('.json').exists())
        self.assertEqual(ar.read_bytes(), b'automatic')

    def test_pazi_launch_error_leaves_files_and_allows_reclassification(self):
        self.observation()
        with patch.object(rficheck, 'run_pazi', side_effect=FileNotFoundError('pazi')):
            self.review('r2f')
        self.assertTrue((self.root / 'failed/X.ar').exists())
        self.assertFalse(list(self.root.glob('.rficheck-*')))

    def test_interrupt_after_publication_restores_previous_products(self):
        image_path, _, ar = self.observation(category='passed')
        rename = Path.rename
        def interrupt_after_rename(source, target):
            result = rename(source, target)
            if source.suffix == '.pazi':
                raise KeyboardInterrupt
            return result
        with patch.object(rficheck, 'run_pazi', side_effect=self.saved), \
             patch.object(Path, 'rename', interrupt_after_rename):
            with self.assertRaises(KeyboardInterrupt):
                rficheck.manual_review(image_path, '2', self.viewer, None)
        self.assertTrue(image_path.exists())
        self.assertEqual(ar.read_bytes(), b'automatic')
        saves = list(self.root.glob('.rficheck-pazi-*/session-*/*.pazi'))
        self.assertEqual(saves[0].read_bytes(), b'manual')

    def test_empty_save_requires_abandonment_choice(self):
        image_path, _, _ = self.observation()
        def empty_save(archive, viewer):
            archive.with_suffix('.rz').touch()
            return 0
        with patch.object(rficheck, 'run_pazi', side_effect=empty_save):
            self.review('r22')
        self.assertFalse((self.root / 'passed/X.ar').exists())
        self.assertTrue((self.root / 'failed' / image_path.name).exists())

    def test_real_subprocess_is_waited_for_while_viewer_is_pumped(self):
        executable = self.root / 'pazi'
        executable.write_text('#!/bin/sh\nsleep 0.2\nprintf saved > "$1.pazi"\n')
        executable.chmod(0o755)
        image_path, _, _ = self.observation()
        with patch.dict(os.environ, {'PATH': str(self.root) + os.pathsep + os.environ['PATH']}):
            self.review('r2')
        self.assertGreater(self.viewer.pumps, 0)
        self.assertEqual((self.root / 'passed/X.ar').read_bytes(), b'saved')
        self.assertFalse(image_path.exists())

    def test_interrupt_terminates_child(self):
        process = unittest.mock.MagicMock()
        process.__enter__.return_value = process
        process.wait.side_effect = [KeyboardInterrupt, 0]
        process.poll.return_value = None
        with patch.object(subprocess, 'Popen', return_value=process):
            with self.assertRaises(KeyboardInterrupt):
                rficheck.run_pazi(self.root / 'X.ar', self.viewer)
        process.terminate.assert_called_once()


class PostscriptViewer(unittest.TestCase):
    def test_viewer_owns_process_and_fits_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / 'feh'
            executable.write_text("#!/bin/sh\ntrap '' USR1\nexec sleep 30\n")
            executable.chmod(0o755)
            first = root / 'A.eps'
            first.write_text('%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: -30 10 970 510\n0 0 moveto 1 1 lineto stroke showpage\n')
            second = root / 'B.ps'
            second.write_text('%!PS-Adobe-3.0\n0 0 moveto 1 1 lineto stroke showpage\n')
            which = rficheck.shutil.which
            with patch.object(rficheck.shutil, 'which', side_effect=lambda name:
                              str(executable) if name == 'feh' else which(name)), \
                 patch.object(rficheck, 'screen_size', return_value=(1920,1080)), \
                 patch.dict(os.environ, {'DISPLAY': ':test'}):
                viewer = rficheck.PSViewer()
                try:
                    viewer.show(first)
                    child = viewer.process
                    displayed = viewer.document
                    self.assertIn('--auto-zoom', child.args)
                    self.assertIn('--scale-down', child.args)
                    geometry = child.args[child.args.index('--geometry')+1]
                    width, height = map(int, geometry.split('x'))
                    self.assertLessEqual(width, 1728)
                    self.assertLessEqual(height, 864)
                    self.assertTrue(viewer.pump())
                    first.unlink()
                    self.assertTrue(displayed.exists())
                    before = displayed.read_bytes()
                    with patch.object(child, 'send_signal', wraps=child.send_signal) as reload:
                        viewer.show(second)
                    reload.assert_called_once_with(rficheck.signal.SIGUSR1)
                    self.assertIsNone(child.poll())
                    self.assertIs(viewer.process, child)
                    self.assertEqual(viewer.document, displayed)
                    self.assertNotEqual(displayed.read_bytes(), before)
                    self.assertFalse((displayed.parent / 'pending.png').exists())
                    bad = root / 'bad.eps'
                    bad.write_text('invalid PostScript')
                    before = displayed.read_bytes()
                    with self.assertRaisesRegex(RuntimeError, 'Ghostscript'):
                        viewer.show(bad)
                    self.assertEqual(displayed.read_bytes(), before)
                    self.assertTrue(viewer.pump())
                    self.assertFalse((displayed.parent / 'pending.png').exists())
                    child = viewer.process
                    workspace = Path(viewer.workspace.name)
                finally:
                    viewer.close()
                self.assertIsNotNone(child.poll())
                self.assertFalse(workspace.exists())

    def test_viewer_reports_startup_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / 'feh'
            executable.write_text('#!/bin/sh\necho cannot-open-display >&2\nexit 1\n')
            executable.chmod(0o755)
            image = root / 'A.eps'
            image.write_text('%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n')
            which = rficheck.shutil.which
            with patch.object(rficheck.shutil, 'which', side_effect=lambda name:
                              str(executable) if name == 'feh' else which(name)), \
                 patch.object(rficheck, 'screen_size', return_value=(1920,1080)), \
                 patch.dict(os.environ, {'DISPLAY': ':test'}):
                viewer = rficheck.PSViewer()
                try:
                    with self.assertRaisesRegex(RuntimeError, 'cannot-open-display'):
                        viewer.show(image)
                finally:
                    viewer.close()

    def test_geometry_preserves_landscape_portrait_and_square(self):
        for image in ((2400,1000),(1000,2400),(1000,1000)):
            width,height = map(int,rficheck.preview_geometry(*image,(1920,1080)).split('x'))
            self.assertLessEqual(width,1728)
            self.assertLessEqual(height,864)
            self.assertAlmostEqual(width/height,image[0]/image[1],delta=.01)

    def test_renderer_rejects_invalid_postscript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'bad.eps'
            source.write_text('this is invalid PostScript')
            with self.assertRaisesRegex(RuntimeError,'Ghostscript'):
                rficheck.render_preview(source, root/'preview.png', (1920,1080))

    def test_renderer_crops_eps_but_keeps_postscript_page_media(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ps = root/'plot.ps'
            ps.write_text('%!PS-Adobe-3.0\n%%BoundingBox: 0 0 100 50\n'
                          '0 0 0 setrgbcolor 1 setlinewidth 10 10 moveto 90 40 lineto stroke showpage\n')
            with patch.object(rficheck.subprocess, 'run', wraps=rficheck.subprocess.run) as run:
                width, height = rficheck.render_preview(ps, root/'preview.png', (1920,1080))
            command=run.call_args.args[0]
            self.assertNotIn('-dEPSCrop',command)
            self.assertGreater(width,0)
            self.assertGreater(height,0)


if __name__ == '__main__':
    unittest.main()
