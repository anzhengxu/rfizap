#!/usr/bin/env python3
"""Preflight checks using only the Python standard library until imports pass."""
import argparse
import importlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


INSTALL_HELP = """
推荐建立独立 Conda 环境（Conda 会选择与 PSRCHIVE 兼容的 Python）：
  conda create -n pulsar -c conda-forge python psrchive numpy matplotlib
  conda activate pulsar
  rfizap --check-deps

尚未安装 Conda？Miniconda 下载和安装说明：
  https://docs.anaconda.com/miniconda/install/
PSRCHIVE 官方安装说明（包括源码构建和 Python 绑定）：
  https://psrchive.sourceforge.net/installation.shtml

请勿仅凭 pip install psrchive 代替 PSRCHIVE 官方软件及其 Python 绑定。
安装后可通过 PYTHON=/完整路径/环境/bin/python 指定解释器。
"""


def review_state(check_display=True):
    """Check the actual preview renderer and viewer, independent of Python GUI libraries."""
    missing = {name: '命令不在 PATH 中' for name in ('feh', 'gs') if not shutil.which(name)}
    display = None
    if not os.environ.get('DISPLAY'):
        display = '未设置 DISPLAY；feh 和 pazi 需要 X11 显示连接，远程可用 ssh -X；Wayland 桌面需 XWayland'
    elif check_display and shutil.which('xdpyinfo'):
        try:
            result = subprocess.run(['xdpyinfo'], capture_output=True, text=True, timeout=10)
            if result.returncode:
                display = 'X 显示连接不可用：' + (result.stderr or result.stdout).strip()
        except subprocess.TimeoutExpired:
            display = 'X 显示连接超时；请检查 DISPLAY、X Server 和 ssh -X 转发'
        except OSError as exc:
            display = f'无法检查 X 显示连接：{exc}'
    if check_display and 'gs' not in missing:
        try:
            result = subprocess.run(['gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE',
                                     '-sDEVICE=png16m', '-sOutputFile=/dev/null',
                                     '-c', '0 0 moveto 10 10 lineto stroke showpage'],
                                    capture_output=True, text=True, timeout=15)
            if result.returncode:
                missing['gs'] = 'Ghostscript 预览渲染失败：' + (result.stderr or result.stdout).strip()[-1000:]
        except (OSError, subprocess.TimeoutExpired) as exc:
            missing['gs'] = f'Ghostscript 预览检查失败：{exc}'
    return {'missing': missing, 'display': display}


def probe_review():
    return review_state()


def system_install(packages):
    """Install the external PostScript viewer and rendering tools."""
    if shutil.which('apt-get'):
        command = ['apt-get', 'install', '-y', *packages['apt']]
    elif shutil.which('dnf'):
        command = ['dnf', 'install', '-y', *packages['dnf']]
    else:
        raise RuntimeError('未找到 apt-get/dnf；请用系统包管理器安装 feh 和 Ghostscript')
    if os.geteuid() != 0:
        sudo = shutil.which('sudo')
        if not sudo:
            raise RuntimeError('安装 feh/Ghostscript 需要管理员权限：' + shlex.join(command))
        # Do not block an unattended installer waiting for a password.
        command = [sudo, '-n', *command]
    run_install(command)


def run_install(command):
    print('自动安装：' + shlex.join(command), flush=True)
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('自动安装失败（请检查网络、包源和写入/管理员权限）；可手动执行：' +
                           shlex.join(command) + f'\n  {exc}') from exc


def install_review_dependencies():
    missing = review_state(check_display=False)['missing']
    if not missing:
        return
    print('人工复核依赖缺少或不可用：' + ', '.join(missing), flush=True)
    # These are desktop executables, independent of the selected Python.
    system_install({'apt': ['feh', 'ghostscript', 'x11-utils'],
                    'dnf': ['feh', 'ghostscript', 'xorg-x11-utils']})
    remaining = review_state(check_display=False)['missing']
    if remaining:
        raise RuntimeError('安装后 EPS/PS 查看命令仍不可用：' + str(remaining))


def check(quiet=False, plot=True, review=False):
    # Set a writable location before the first matplotlib import, not afterwards.
    with tempfile.TemporaryDirectory(prefix='rfizap-deps-') as cache:
        previous = os.environ.get('MPLCONFIGDIR')
        os.environ.setdefault('MPLCONFIGDIR', cache)
        try:
            return _check(quiet=quiet, plot=plot, review=review)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)


def _check(quiet=False, plot=True, review=False):
    errors, notices = [], []
    if sys.version_info < (3, 10):
        errors.append('需要 Python >= 3.10，当前为 ' + sys.version.split()[0])
    if shutil.which('bash') is None:
        errors.append('缺少 Bash 启动器；Debian/Ubuntu 可运行 sudo apt-get install bash')
    modules = {}
    gui = None
    if review:
        try:
            gui = probe_review()
            for name, detail in gui['missing'].items():
                errors.append(f'{name} 无法使用：{detail}')
            if gui['display']:
                notices.append(gui['display'] + '；批处理仍可使用')
            if shutil.which('xauth') is None:
                notices.append('未找到 xauth；如需 ssh -X，请在 SSH 服务端及客户端安装 xauth 并启用 X11 转发')
        except RuntimeError as exc:
            errors.append(str(exc))
    for name in ('numpy', 'psrchive') + (('matplotlib',) if plot else ()):
        try:
            modules[name] = importlib.import_module(name)
        except Exception as exc:
            errors.append(f'{name} 无法导入：{type(exc).__name__}: {exc}')
    numpy = modules.get('numpy')
    if numpy is not None and not hasattr(numpy.lib.stride_tricks, 'sliding_window_view'):
        errors.append('NumPy 太旧，需要 numpy>=1.20 的 sliding_window_view')
    psrchive = modules.get('psrchive')
    if psrchive is not None and not callable(getattr(psrchive, 'Archive_load', None)):
        errors.append('导入的 psrchive 不是所需的 PSRCHIVE Python 绑定：缺少 Archive_load')
    if 'matplotlib' in modules:
        try:
            # Exercise the same layout compatibility path as the diagnostic
            # plots, including a colorbar and EPS output, without a GUI.
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from rfizap import plot_layout, save_eps
            fig = Figure(figsize=(2, 2), constrained_layout=callable(
                getattr(Figure, 'get_layout_engine', None)))
            canvas = FigureCanvasAgg(fig)
            axis = fig.subplots()
            image = axis.imshow([[0, 1], [1, 0]])
            fig.colorbar(image, ax=axis)
            plot_layout(fig, (0, 0, 1, 0.94))
            with tempfile.TemporaryDirectory(prefix='rfizap-eps-check-') as directory:
                eps = Path(directory) / 'check.eps'
                save_eps(fig, eps)
                if not eps.read_bytes().startswith(b'%!PS-Adobe-3.0 EPSF-3.0'):
                    raise RuntimeError('EPS header missing')
        except Exception as exc:
            errors.append(f'Matplotlib 无界面绘图失败：{type(exc).__name__}: {exc}')
    roots = [Path(sys.prefix), Path('/usr/local'), Path('/usr')]
    if os.environ.get('PSRCHIVE'):
        roots.insert(0, Path(os.environ['PSRCHIVE']))
    headers = [root / 'share' / 'psrheader.fits' for root in roots]
    header = next((path for path in headers if path.is_file()), None)
    if psrchive is not None and header is None:
        notices.append('未在环境前缀、PSRCHIVE 或系统路径找到 share/psrheader.fits；'
                       '写 PSRFITS 时可能失败，请激活完整环境或设置 PSRCHIVE 安装前缀')
    for name in ('pam', 'pazi', 'psrsh', 'psrstat'):
        if shutil.which(name) is None:
            notices.append(f'{name} 未在 PATH 中：自动清理不依赖它，人工处理或脚本重放时才需要')
    if not quiet or errors or notices:
        print(f'依赖检查：Python {sys.version.split()[0]} ({sys.executable})')
        for name, module in modules.items():
            print(f'  [OK] {name} {getattr(module, "__version__", "")}')
        if gui is not None:
            for name in ('feh', 'gs'):
                if name not in gui['missing']:
                    print(f'  [OK] {name}')
            if not gui['missing'] and not gui['display']:
                print('  [OK] EPS/PS 查看命令；显示连接由查看器在启动时确认')
        if header:
            print(f'  [OK] PSRFITS 模板 {header}')
        for message in notices:
            print('  [提示] ' + message)
        for message in errors:
            print('  [缺少或不可用] ' + message)
        if errors:
            print(INSTALL_HELP)
            if review:
                print('自动补齐人工复核依赖：rfizap --check-deps --install-missing')
            if 'numpy' not in modules or (plot and 'matplotlib' not in modules):
                print('已有 PSRCHIVE Python 环境、仅缺数值/绘图包时，可在该环境运行：')
                print('  ' + shlex.quote(sys.executable) + ' -m pip install "numpy>=1.20" matplotlib')
        else:
            print('依赖检查通过。')
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description='检查批处理及 EPS/PS 复核依赖；可自动安装 feh/Ghostscript')
    parser.add_argument('--quiet', action='store_true', help='成功时不打印信息')
    parser.add_argument('--no-plot', action='store_true', help='不检查可选的 EPS 绘图依赖')
    parser.add_argument('--batch-only', action='store_true', help='仅检查批处理依赖，不检查图形复核环境')
    parser.add_argument('--install-missing', action='store_true', help='自动安装缺失的 feh/Ghostscript 后重新检查')
    args = parser.parse_args()
    if args.batch_only and args.install_missing:
        parser.error('--install-missing 不可与 --batch-only 同时使用')
    if args.install_missing:
        try:
            install_review_dependencies()
        except RuntimeError as exc:
            print(f'依赖安装失败：{exc}', file=sys.stderr)
            return 1
    return check(quiet=args.quiet, plot=not args.no_plot, review=not args.batch_only)


if __name__ == '__main__':
    raise SystemExit(main())
