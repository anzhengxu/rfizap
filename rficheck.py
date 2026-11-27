#!/usr/bin/env python3
"""Review EPS/PS diagnostics in OUTDIR/{passed,failed,recheck} using Ghostscript and an automatically fitted feh window."""
import argparse
import json
import os
from pathlib import Path
import select
import re
import struct
import shutil
import signal
import subprocess
import sys
import tempfile

CATEGORIES = ('passed', 'failed', 'recheck')
DESTINATIONS = CATEGORIES + ('rezap',)
IMAGE_SUFFIXES = ('.eps', '.ps')


def observation_stem(image_path):
    return image_path.stem.removesuffix('.zap')


def read_report(image_path):
    return json.loads(image_path.with_name(observation_stem(image_path) + '.zap.json').read_text())


def prepare(directory):
    directory = Path(directory).resolve()
    if directory.name not in CATEGORIES:
        raise ValueError('工作目录必须为输出根目录下的 passed、failed 或 recheck 子目录')
    for name in DESTINATIONS:
        (directory.parent / name).mkdir(parents=True, exist_ok=True)
    return directory


def bundle(image_path):
    """Include existing companion files, including optional scripts/custom archive extensions."""
    stem = observation_stem(image_path)
    paths = [image_path, image_path.with_name(stem + '.ar'), image_path.with_name(stem + '.zap'),
             image_path.with_name(stem + '.zap.json'),
             image_path.with_name(stem + '.zap.psh'), image_path.with_name(stem + '.zap.json.tmp')]
    paths.extend(image_path.with_name(stem + '.zap' + suffix) for suffix in IMAGE_SUFFIXES)
    report = image_path.with_name(stem + '.zap.json')
    if report.exists():
        output = json.loads(report.read_text()).get('output')
        if output:
            paths.append(image_path.with_name(Path(output).name))
    paths.extend(p.with_name(p.name + suffix) for p in paths.copy()
                 if p.suffix not in (*IMAGE_SUFFIXES, '.json', '.psh', '.tmp')
                 for suffix in ('.pazi', '.rz'))
    paths.extend(image_path.with_name(stem + suffix) for suffix in ('.pazi', '.rz'))
    return list(dict.fromkeys(p for p in paths if p.is_file()))


def archive_files(groups):
    """Validate the entire review, then move files; roll back on errors or Ctrl+C."""
    plan = []
    targets = set()
    for paths, destination in groups:
        for source in paths:
            target = Path(destination) / source.name
            if source == target:
                continue
            if target.exists() or target in targets:
                raise FileExistsError(f'不覆盖已有文件：{target}')
            targets.add(target)
            plan.append((source, target))
    moved = []
    try:
        for source, target in plan:
            # Record first so an interrupt immediately after rename still rolls back.
            moved.append((source, target))
            source.rename(target)
    except BaseException:
        for source, target in reversed(moved):
            if target.exists() and not source.exists():
                target.rename(source)
        raise


def move_files(paths, destination):
    archive_files([(paths, destination)])
    return [Path(destination) / p.name for p in paths]


def regenerate_archive(image_path, workspace, *, required=False):
    """Rerun rfizap with the saved settings, retaining even failed archives."""
    stem = observation_stem(image_path)
    report_path = image_path.with_name(stem + '.zap.json')
    report = json.loads(report_path.read_text())
    if report.get('verdict') != 'fail' and not required:
        return None
    existing = report.get('output')
    if image_path.with_name(stem + '.ar').is_file() or (existing and image_path.with_name(Path(existing).name).is_file()):
        return None
    source = Path(report.get('input', ''))
    if not source.is_absolute() or not source.is_file():
        raise ValueError(f'补生成 AR 需要有效的原始文件绝对路径：{source}')
    settings = report.get('parameters')
    if not settings:
        raise ValueError(f'报告缺少原始参数，无法重跑 rfizap：{report_path}')
    try:
        import rfizap
    except ImportError as exc:
        raise RuntimeError(f'补生成 AR 需要 rfizap 运行依赖：{exc}') from exc
    options = rfizap.parser().parse_args([str(source)])
    # Reports contain the final, already scaled thresholds. Do not scale twice.
    vars(options).update(settings)
    # Older reports predate policy CLI fields; recover their saved policy
    # rather than inheriting newly edited defaults while regenerating an AR.
    assessment = report.get('quality', {}).get('weighted_quality', {})
    for name, fallback in (('review', rfizap.BASELINE_REVIEW_RATIO),
                           ('fail', rfizap.BASELINE_FAIL_RATIO)):
        key = f'baseline_{name}_percent'
        if key not in settings:
            setattr(options, key, 100 * assessment.get(f'baseline_{name}_ratio', fallback))
    for name, fallback in rfizap.QUALITY_WEIGHTS.items():
        key = 'weight_' + name
        if key not in settings:
            setattr(options, key, 100 * assessment.get('weights', {}).get(name, fallback))
    options.outdir = workspace
    options.inputs = [str(source)]
    options.ext = 'ar'
    options.keep_failed = True
    options.dry_run = False
    options.no_plot = True
    options.check = False
    options.force = True
    options.jobs = 1
    if report.get('archive', {}).get('std_file'):
        options.std = report['archive']['std_file']
    if options.std and str(options.std).lower() == 'none':
        options.std = None
    print(f'rficheck: 重跑 rfizap 补生成 AR：{source.name}', flush=True)
    try:
        result = rfizap.process(source, options)
    except ImportError as exc:
        raise RuntimeError(f'补生成 AR 需要 rfizap 运行依赖（含 PSRCHIVE）：{exc}') from exc
    output = result.get('output')
    if not output or not Path(output).is_file():
        raise RuntimeError(f'rfizap 未生成 AR：{source}')
    # Keep the name paired with the reviewed EPS/PS, regardless of the source suffix.
    generated = workspace / (stem + '.ar')
    Path(output).rename(generated)
    return generated


class ReviewCancelled(Exception):
    """The review window closed or terminal input ended."""


def read_choice(viewer, read_key, choices):
    while True:
        if read_key is not None:
            key = read_key()
        else:
            if not viewer.pump():
                raise ReviewCancelled('图像窗口已关闭')
            if not select.select([sys.stdin], [], [], .05)[0]:
                continue
            key = os.read(sys.stdin.fileno(), 1).decode(errors='ignore')
        key = key.lower()
        if key == '\x03':
            raise KeyboardInterrupt
        if key in ('\x04', ''):
            raise ReviewCancelled('输入结束')
        if key in choices:
            print(key, flush=True)
            return key


def run_pazi(archive, viewer):
    """Keep both the parent process and its image window alive until pazi exits."""
    print(f'rficheck: 启动 pazi：{archive.name}；在图形窗口按 s 保存，按 q 退出。', flush=True)
    with subprocess.Popen(['pazi', str(archive)], cwd=archive.parent) as process:
        try:
            while True:
                try:
                    return process.wait(timeout=.05)
                except subprocess.TimeoutExpired:
                    viewer.pump()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def pazi_saves(workspace):
    # Each invocation has a fresh directory, so old saves cannot imply approval.
    return sorted((p for p in workspace.iterdir()
                   if p.is_file() and not p.is_symlink()
                   and p.suffix in ('.pazi', '.rz') and p.stat().st_size),
                  key=lambda p: (p.stat().st_mtime_ns, p.name))


def accept_pazi(image_path, saved, workspace):
    """Replace this observation's products, restoring them if publication fails."""
    paths = bundle(image_path)
    target = image_path.parent.parent / 'passed' / (observation_stem(image_path) + '.ar')
    if (target.exists() or target.is_symlink()) and target not in paths:
        raise FileExistsError(f'不覆盖已有文件：{target}')
    previous = workspace / 'previous'
    previous.mkdir()
    archive_files([(paths, previous)])
    try:
        saved.rename(target)
    except BaseException:
        # An interrupt can arrive just after rename has actually succeeded.
        if target.exists() and not saved.exists():
            target.rename(saved)
        archive_files([([previous / p.name for p in paths], image_path.parent)])
        raise
    print(f'rficheck: 手动结果已保存到 {target}，已删除原诊断图和报告及旧自动处理产物。', flush=True)


def manual_review(image_path, option, viewer, read_key):
    """Review a private copy; immediately commit a saved result or abandonment."""
    workspace = Path(tempfile.mkdtemp(prefix='.rficheck-pazi-', dir=image_path.parent.parent))
    preserve = False
    try:
        if option == '1':
            source = Path(read_report(image_path).get('input', ''))
            if not source.is_absolute() or not source.is_file():
                raise ValueError(f'pazi 需要有效的原始文件绝对路径：{source}')
        else:
            source = image_path.with_name(observation_stem(image_path) + '.ar')
            if not source.is_file():
                output = read_report(image_path).get('output')
                if output:
                    source = image_path.with_name(Path(output).name)
            if not source.is_file():
                source = regenerate_archive(image_path, workspace, required=True)
            if source is None or not source.is_file():
                raise RuntimeError(f'找不到自动处理后的 archive：{image_path.name}')
        attempt = 0
        while True:
            attempt += 1
            session = workspace / f'session-{attempt}'
            session.mkdir()
            archive = session / source.name
            shutil.copy2(source, archive)
            status = run_pazi(archive, viewer)
            saves = pazi_saves(session)
            if saves:
                if len(saves) > 1:
                    print(f'rficheck: 检测到多个保存文件，采用最后保存的 {saves[-1].name}。', flush=True)
                accept_pazi(image_path, saves[-1], workspace)
                return 'passed'
            if status:
                print(f'rficheck: pazi 退出码为 {status}。', flush=True)
            print('未检测到新的 .pazi/.rz 保存文件：1=重新执行 pazi，2=放弃并移入 failed：',
                  end='', flush=True)
            if read_choice(viewer, read_key, ('1', '2')) == '2':
                paths = bundle(image_path)
                # Retain an AR regenerated for this attempt when abandoning.
                if source.parent == workspace:
                    paths.append(source)
                move_files(paths, image_path.parent.parent / 'failed')
                print('rficheck: 已移入 failed。', flush=True)
                return 'failed'
    except BaseException:
        # Preserve manual work if publication fails or the user interrupts.
        previous = workspace / 'previous'
        preserve = (any(pazi_saves(p) for p in workspace.glob('session-*')) or
                    (previous.is_dir() and any(previous.iterdir())))
        if preserve:
            print(f'rficheck: pazi 保存文件或待恢复的配套文件保留在 {workspace}', flush=True)
        raise
    finally:
        if not preserve:
            shutil.rmtree(workspace)


def commit_review(images, decisions, root):
    """Stage missing failed archives before moving any original review files."""
    print('rficheck: 归档中……（必要时重跑 rfizap 补生成 AR）', flush=True)
    with tempfile.TemporaryDirectory(prefix='.rficheck-', dir=root) as temporary:
        groups = []
        for index, destination in sorted(decisions.items()):
            image_path = images[index]
            paths = bundle(image_path)
            if destination.name in ('passed', 'rezap'):
                stem = observation_stem(image_path)
                report_path = image_path.with_name(stem + '.zap.json')
                if report_path.is_file():
                    report = json.loads(report_path.read_text())
                    if report.get('verdict') == 'fail':
                        workspace = Path(temporary) / str(index)
                        workspace.mkdir()
                        generated = regenerate_archive(image_path, workspace)
                        if generated is not None:
                            paths.append(generated)
            groups.append((paths, destination))
        archive_files(groups)


def review(directory, viewer=None, read_key=None, validate_directory=True, selected=None):
    directory = prepare(directory) if validate_directory else Path(directory).resolve()
    for name in DESTINATIONS:
        (directory.parent / name).mkdir(parents=True, exist_ok=True)
    if selected is None:
        # Review each observation once, preferring EPS when both formats exist.
        observations = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                observations.setdefault(observation_stem(path), path)
        images = sorted(observations.values())
    else:
        images = [Path(selected).resolve()]
        if not images[0].is_file() or images[0].suffix.lower() not in IMAGE_SUFFIXES or images[0].parent != directory:
            raise ValueError('指定文件必须是当前分类目录中的 EPS/PS')
    if not images:
        print(f'rficheck: {directory} 中没有 EPS/PS。')
        return
    own_viewer = viewer is None
    if own_viewer:
        viewer = PSViewer()
    previous_terminal = None
    try:
        if read_key is None and sys.stdin.isatty():
            import termios
            import tty
            previous_terminal = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        decisions = {}
        completed = {}
        index = 0
        print('rficheck: p=passed，f=failed，r=选择手动清理方式，b=上一张重判；'
              '普通分类在检查完毕或 q 后统一归档，pazi 结果立即归档。Ctrl+C 放弃尚未归档的选择。', flush=True)
        while index < len(images):
            if read_key is None and not viewer.pump():
                raise ReviewCancelled('图像窗口已关闭')
            image_path = images[index]
            viewer.show(image_path)
            counts = {name: sum(dst.name == name for dst in decisions.values()) +
                      sum(result == name for result in completed.values())
                      for name in ('passed', 'rezap', 'failed')}
            print(f'本轮勘正：p={counts["passed"]}，r={counts["rezap"]}，f={counts["failed"]}', flush=True)
            print(f'[{index + 1}/{len(images)}] {image_path.name}  p/f/r/b/q: ', end='', flush=True)
            key = read_choice(viewer, read_key, ('p', 'f', 'r', 'b', 'q'))
            if key == 'q':
                break
            if key == 'b':
                previous = next((i for i in range(index - 1, -1, -1) if i not in completed), None)
                if previous is not None:
                    index = previous
                    decisions.pop(index, None)
                continue
            if key == 'r':
                print('手动清理：1=对原始文件执行 pazi，2=对自动处理后的 AR 执行 pazi'
                      '（缺少时先补生成），3=暂不处理，移入 ../rezap/：', end='', flush=True)
                option = read_choice(viewer, read_key, ('1', '2', '3'))
                if option != '3':
                    try:
                        result = manual_review(image_path, option, viewer, read_key)
                    except (OSError, RuntimeError, ValueError) as exc:
                        print(f'rficheck: {exc}；当前图片保留，请重新选择。', flush=True)
                        continue
                    completed[index] = result
                    decisions.pop(index, None)
                    index += 1
                    while index in completed:
                        index += 1
                    continue
            decisions[index] = directory.parent / {'p': 'passed', 'f': 'failed', 'r': 'rezap'}[key]
            index += 1
            while index in completed:
                index += 1
        commit_review(images, decisions, directory.parent)
        print(f'rficheck: 已统一归档 {len(decisions)} 张图片及配套文件；'
              f'已即时完成 {len(completed)} 项 pazi 处理。', flush=True)
    except ReviewCancelled as exc:
        print(f'\nrficheck: 未归档的选择已取消：{exc}；已完成的 pazi 处理保留。', flush=True)
    except KeyboardInterrupt:
        print('\nrficheck: 已取消，尚未归档的选择已放弃；已完成的 pazi 处理保留。', flush=True)
        raise
    finally:
        if previous_terminal is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, previous_terminal)
        if own_viewer:
            viewer.close()


def screen_size():
    """Read the forwarded display size, preferring one monitor over the full desktop."""
    for command, pattern in (
            (['xrandr', '--current'], r' connected primary (\d+)x(\d+)\+'),
            (['xdpyinfo'], r'dimensions:\s+(\d+)x(\d+) pixels')):
        if not shutil.which(command[0]):
            continue
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=5)
            match = re.search(pattern, result.stdout)
            if result.returncode == 0 and match:
                width, height = map(int, match.groups())
                if width > 0 and height > 0:
                    return width, height
        except (OSError, subprocess.TimeoutExpired):
            continue
    # feh also constrains its window to the actual X display at startup.
    return 1280, 800


def preview_geometry(width, height, screen):
    """Keep the entire image visible, preserving its aspect ratio and screen margins."""
    screen_width, screen_height = screen
    scale = min(screen_width * .9 / width, screen_height * .8 / height)
    return f'{max(1, int(width * scale))}x{max(1, int(height * scale))}'


def render_preview(source, target, screen):
    """Render PostScript explicitly; surface Ghostscript failures before opening a window."""
    dpi = min(160, max(100, int(screen[0] / 24 * 1.25)))
    command = [shutil.which('gs') or 'gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE']
    if source.suffix.lower() == '.eps':
        command.append('-dEPSCrop')
    command += ['-dFirstPage=1', '-dLastPage=1', '-sDEVICE=png16m',
               '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4', f'-r{dpi}',
               f'-sOutputFile={target}', '-f', str(source.resolve())]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'EPS/PS 预览渲染超时：{source.name}') from exc
    if result.returncode or not target.is_file():
        raise RuntimeError(f'Ghostscript 无法渲染 {source.name}：' +
                           (result.stderr or result.stdout).strip()[-2000:])
    with target.open('rb') as stream:
        header = stream.read(24)
    if len(header) != 24 or not header.startswith(b'\x89PNG\r\n\x1a\n') or header[12:16] != b'IHDR':
        raise RuntimeError(f'Ghostscript 未生成有效预览：{source.name}')
    width, height = struct.unpack('>II', header[16:24])
    if not width or not height:
        raise RuntimeError(f'预览尺寸无效：{source.name}')
    return width, height


class PSViewer:
    """Update a single feh window with atomically replaced Ghostscript previews."""
    def __init__(self):
        self.command = shutil.which('feh')
        missing = [name for name in ('feh', 'gs') if not shutil.which(name)]
        if missing:
            raise RuntimeError('缺少 EPS/PS 复核依赖：' + ', '.join(missing) +
                               '；运行 rfizap --check-deps --install-missing 补装 feh/Ghostscript')
        if not os.environ.get('DISPLAY'):
            raise RuntimeError('feh 和 pazi 需要 X11 显示连接；远程请使用 ssh -X，Wayland 桌面需 XWayland。')
        self.screen = screen_size()
        self.workspace = tempfile.TemporaryDirectory(prefix='rficheck-view-')
        self.process = None
        self.log = None
        self.document = None

    def show(self, path):
        if self.process is not None and not self.pump():
            raise ReviewCancelled('图像窗口已关闭')
        # Keep the old preview visible while rendering. Publish only a complete
        # PNG at the fixed path loaded by feh, then explicitly request a reload.
        document = Path(self.workspace.name) / 'current.png'
        pending = Path(self.workspace.name) / 'pending.png'
        try:
            width, height = render_preview(path, pending, self.screen)
            pending.replace(document)
        finally:
            pending.unlink(missing_ok=True)
        self.document = document
        if self.process is not None:
            try:
                self.process.send_signal(signal.SIGUSR1)
            except ProcessLookupError as exc:
                raise ReviewCancelled('图像窗口已关闭') from exc
            return
        geometry = preview_geometry(width, height, self.screen)
        self.log = tempfile.TemporaryFile(mode='w+b')
        command = [self.command, '--auto-zoom', '--scale-down', '--geometry', geometry,
                   '--reload', '0', '--image-bg', 'black', '--title', 'rficheck', str(document)]
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=self.log, start_new_session=True)
        try:
            status = self.process.wait(timeout=.15)
        except subprocess.TimeoutExpired:
            return
        self.log.seek(0)
        detail = self.log.read().decode(errors='replace').strip()
        self._stop()
        raise RuntimeError(f'feh 无法打开图片（退出码 {status}）：{detail}')

    def pump(self):
        return self.process is None or self.process.poll() is None

    def _stop(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.document is not None:
            self.document.unlink(missing_ok=True)
            self.document = None

    def close(self):
        self._stop()
        self.workspace.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='rficheck',
        add_help=False,
        description='逐张查看 rfizap 诊断图，在终端按键完成人工复核与分类。',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''用法示例：
  cd rfizap_out/recheck && rficheck    复核当前目录中的全部 EPS/PS
  rficheck /数据/out/failed/X.zap.eps  只复核指定图片

不指定 EPS/PS 时，须在输出根目录下的 passed、failed 或 recheck 中运行；
指定 EPS/PS 时，图片也须位于这三类目录之一，可从任意目录调用。

终端按键（无需回车）：
  p       标为 passed，下一张
  f       标为 failed，下一张
  r       选择：1=原始文件 pazi；2=自动处理 AR pazi；3=移入 rezap
  b       返回上一张并撤销该张选择，跳过已即时完成的 pazi 项
  q       归档已判定项后退出，未判定项保留原位
  Ctrl+C  放弃尚未归档的选择；关闭图像窗口也取消未归档选择

完成全部图片或按 q 后，统一移动图片及配套文件；同名文件不覆盖，
归档出错会回滚。人工分类由目录体现，不改写报告中的自动判定。
自动 fail 缺少 archive 而选择 p 或 r→3 时，按报告参数补生成 archive；
此时需要原始输入及 rfizap 运行依赖（含 PSRCHIVE）。

选择 r→1/2 时，对文件的临时副本执行 pazi，并等待图形交互退出。
r→2 缺少 archive 时，先按报告参数重跑 rfizap（保留 failed AR）。
在 pazi 中按 s 保存后再按 q 退出：新 .pazi/.rz 文件转为同名 .ar
立即归档到 ../passed/，删除当前图片、JSON 及旧自动处理产物。
若生成多个保存文件，采用最后保存的一个。不覆盖其他同名结果。
未保存便退出时：1=重新执行 pazi，2=放弃并立即将配套文件移入 failed。
完成后自动显示下一张；已即时归档的 pazi 结果不受 b 或 Ctrl+C 影响。
归档失败会保留新保存文件，并在终端显示其位置。

查看 EPS/PS 使用 Ghostscript 渲染临时屏幕预览，feh 按屏幕大小等比例显示。
整轮复核保留同一个窗口，切换图片只更新内容，保留窗口位置和手动调整的尺寸。
拖动窗口大小时自动缩放，完整保留图片内容；原 EPS/PS 文件不变。
feh 和 pazi 需 X11，远程可用 ssh -X，Wayland 桌面需 XWayland。
可运行 rfizap --check-deps --install-missing 补装 feh/Ghostscript。
查看本帮助无需图形环境。''')
    parser.add_argument('-h', '--help', action='help', help='显示此帮助并退出')
    parser.add_argument('image_path', nargs='?', type=Path,
                        help='只复核指定的 EPS/PS；必须位于 passed、failed 或 recheck 目录')
    args = parser.parse_args(argv)
    try:
        if args.image_path is None:
            review(Path.cwd())
        else:
            image_path = args.image_path.resolve()
            review(image_path.parent, selected=image_path)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'rficheck: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
