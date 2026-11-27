#!/usr/bin/env python3
"""Legacy launcher helpers and shared argument validation (no configuration prompts)."""
import argparse
import math
from pathlib import Path

import rfizap


LABELS = {
    'std': '参考轮廓（none=不提供，auto=逐文件自动查找）',
    'outdir': '输出目录', 'ext': '输出 archive 扩展名', 'jobs': '并行任务数（0=自动）',
    'force': '覆盖同名旧结果（试运行时也会删除旧 archive）',
    'dry_run': '仅生成报告、脚本和图，不写 archive', 'no_plot': '关闭 EPS 诊断图',
    'strictness': 'RFI 倍率档位：0.3、0.5、0.8、1、1.5、2、3、5',
    'pass_strictness': '核验倍率（默认1，独立于 RFI 倍率；0.2–5）',
    'pass_z': '基础核验阈值（留空使用程序默认）',
    'keep_failed': '同时保存低分失败 archive 到 failed/（高分复查 archive 默认保存）',
    'keep_chan': '保留通道首尾索引（从0开始，含两端；留空不限）',
    'keep_freq': '保留频率下上限 MHz（留空不限）',
    'offpulse': '固定 off-pulse 相位范围（留空自动；如 0.45:0.95）',
    'ignore_weights': '忽略已有掩码，重置全部权重后重新清理',
    'std_frac': '参考轮廓 on-pulse 峰值比例',
    'zap_single_pol': '剔除 AA/BB 只有一方有效的格点',
    'chan_sigma': '通道检测 sigma', 'sub_sigma': '子积分检测 sigma',
    'cell_sigma': '局部单元检测 sigma', 'rad_max': '辐射计比容差倍率（>1）',
    'var_ratio': '宽带相干性方差倍率（0=改用显著性检验，并非关闭）',
    'power_tol': '窄带功率超出容差（0.5=50%）',
    'sub_power_max': '子积分共模功率倍率（>1）',
    'iqrm_sigma': 'IQRM sigma（0=关闭）', 'iqrm_radius': 'IQRM 通道半径比例',
    'chan_frac': '坏格提升整通道的比例', 'sub_frac': '坏格提升整子积分的比例',
    'fwin': '频率滑动中位数窗口（通道数，至少3）',
    'twin_sec': '时间滑动中位数窗口（秒）',
    'st_levels': 'SumThreshold 层数', 'st_rho': 'SumThreshold 相邻级阈值比',
    'min_nsub': '执行子积分检测的最少子积分数',
    'template_tests': '启用脉冲轮廓一致性检测',
    'tmpl_eps': '轮廓形状失配容差（0.2约为20%）',
    'snr_select': '启用 S/N 频带选择（可能舍弃只增加噪声的频段）',
    'snr_margin': 'S/N 频带选择幅度余量 sigma',
    'snr_groups': 'S/N 频带选择目标组数', 'max_iter': '最大 RFI 迭代轮数',
    'warn_frac': 'RFI 剔除比例警告阈值',
}


def ask(prompt, default=''):
    value = input(f'{prompt} [{default}]: ').strip()
    return value if value else default


def yes_no(prompt, default=False):
    while True:
        value = ask(prompt + '（y/n）', 'y' if default else 'n').lower()
        if value in ('y', 'yes', '是'):
            return True
        if value in ('n', 'no', '否'):
            return False
        print('请输入 y 或 n。')


def validate(dest, value):
    if value is None:
        return
    values = value if isinstance(value, list) else [value]
    if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in values):
        raise ValueError('数值必须有限')
    if dest == 'strictness' and value not in rfizap.AUTO_LEVELS:
        raise ValueError('请选择档位：' + '、'.join(f'{k:g}' for k in rfizap.AUTO_LEVELS))
    if dest == 'pass_strictness' and not 0.2 <= value <= 5:
        raise ValueError('必须在 0.2–5 之间')
    if dest in ('chan_frac', 'sub_frac', 'std_frac', 'iqrm_radius') and not 0 < value <= 1:
        raise ValueError('必须大于 0 且不超过 1')
    if dest == 'warn_frac' and not 0 <= value <= 1:
        raise ValueError('必须在 0–1 之间')
    if dest in ('rad_max', 'sub_power_max', 'st_rho') and value <= 1:
        raise ValueError('必须大于 1')
    if dest == 'var_ratio' and value != 0 and value <= 1:
        raise ValueError('应为 0 或大于 1')
    if dest in ('jobs', 'iqrm_sigma', 'power_tol', 'tmpl_eps', 'snr_margin') and value < 0:
        raise ValueError('不能小于 0')
    if dest in ('max_iter', 'min_nsub', 'st_levels', 'snr_groups') and value < 1:
        raise ValueError('必须至少为 1')
    if dest == 'fwin' and value < 3:
        raise ValueError('必须至少为 3')
    if dest in ('chan_sigma', 'sub_sigma', 'cell_sigma', 'pass_z', 'twin_sec') and value <= 0:
        raise ValueError('必须大于 0')
    if dest in ('keep_chan', 'keep_freq'):
        if value[0] > value[1] or (dest == 'keep_chan' and value[0] < 0):
            raise ValueError('范围必须从小到大，通道索引不能为负')
    if dest == 'offpulse':
        for part in value.split(','):
            lo, hi = map(float, part.split(':'))
            if not (0 <= lo <= 1 and 0 <= hi <= 1) or lo == hi:
                raise ValueError('相位应在 0–1，区间两端不能相同')
    if dest == 'ext' and (not value or '/' in value or '\\' in value or value.startswith('.')):
        raise ValueError('请输入不含路径和前导点的扩展名，如 ar')


def ask_action(action, current):
    label = LABELS.get(action.dest, action.dest)
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return yes_no(label, current)
    default = '' if current is None else (' '.join(map(str, current)) if isinstance(current, list)
                                          else str(current))
    while True:
        raw = ask(label, default)
        try:
            if raw == '':
                return None
            if action.nargs == 2:
                parts = raw.split()
                if len(parts) != 2:
                    raise ValueError('请输入两个值，以空格分隔')
                value = [action.type(v) for v in parts]
            else:
                value = action.type(raw) if action.type else raw
            if action.choices and value not in action.choices:
                raise ValueError('可选值：' + ', '.join(action.choices))
            validate(action.dest, value)
            return value
        except (ValueError, TypeError) as exc:
            print(f'输入无效：{exc}；请重试。')


def pick_directory(directory):
    """Same nonrecursive selection and raw-over-clfd preference as rfizap.sh."""
    for suffix in ('rf', 'st', 'ar', 'zap', 'clfd'):
        for path in sorted(directory.glob(f'*.{suffix}')):
            if not path.is_file():
                continue
            if suffix == 'clfd':
                raw = path.with_suffix('')
                if raw.is_file():
                    continue
                alternate = directory / 'clfd' / raw.name
                if alternate.is_file():
                    yield alternate
                    continue
            yield path


def select_reference():
    print('是否使用标准轮廓辅助判断脉冲特征？提供后优先使用其脉冲宽度及多分量范围。')
    print('可使用 pam -DFTp 整合后的同源 .std，也接受 .pazi/.rz；相位 bin 数可不同。')
    print('不使用请回车或输入 n；自动找附近 .std 输入 auto；使用指定文件直接输入路径。')
    while True:
        raw = ask('是否使用参考轮廓（n / auto / 文件路径）', 'n')
        if raw.lower() in ('n', 'no', '否', 'none'):
            return 'none'
        if raw.lower() == 'auto':
            return 'auto'
        if raw.lower() in ('y', 'yes', '是'):
            raw = ask('同一脉冲星的参考文件路径')
        path = Path(raw).expanduser()
        if raw and path.is_file():
            return str(path.resolve())
        print('参考文件不存在，请重新输入；也可输入 n 不使用。')


def build_argv(parser, settings, inputs):
    argv = []
    for action in parser._actions:
        if not action.option_strings or isinstance(action, argparse._HelpAction):
            continue
        value = settings[action.dest]
        if action.dest == 'strictness' and settings.get('auto_strictness'):
            continue
        flag = next((s for s in action.option_strings if s.startswith('--')), action.option_strings[0])
        if isinstance(action, argparse._StoreTrueAction):
            if value:
                argv.append(flag)
        elif isinstance(action, argparse._StoreFalseAction):
            if not value:
                argv.append(flag)
        elif value is not None:
            argv.append(flag)
            argv.extend(map(str, value if isinstance(value, list) else [value]))
    # Absolute input paths cannot be confused with option names.
    return argv + [str(p) for p in inputs]


def configure():
    parser = rfizap.parser()
    settings = vars(parser.parse_args(['placeholder']))
    print(f'rfizap：处理当前工作目录，输出到 rfizap_out/。')
    inputs = list(dict.fromkeys(p.resolve() for p in pick_directory(Path.cwd())))
    if not inputs:
        raise ValueError('当前目录没有可处理的 archive，请在观测数据目录执行脚本')
    stems = [rfizap.out_name(p, Path('.'), settings['ext'])[1].name for p in inputs]
    if len(stems) != len(set(stems)):
        raise ValueError('多个输入生成同名输出，请分批处理到不同目录')
    print(f'脉冲核验方法：{settings["verification"]}')
    mode = 'auto（实验性自动试算）' if settings['auto_strictness'] else f'{settings["strictness"]:g}'
    print(f'开始处理 {len(inputs)} 个文件；严格程度 {mode}；'
          f'参考 {settings["std"]}；输出 rfizap_out/。')
    return build_argv(parser, settings, inputs)


def main():
    try:
        argv = configure()
    except (EOFError, KeyboardInterrupt):
        print('\n已取消，未开始处理。')
        return 0
    except ValueError as exc:
        print(f'配置失败：{exc}')
        return 2
    return 0 if argv is None else rfizap.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
