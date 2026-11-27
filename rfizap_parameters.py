"""Persistent, bilingual engineering parameters; usable with Python's standard library."""
import configparser
import math
from pathlib import Path
import sys
import tempfile
import os

PARAMETERS_PATH = Path(__file__).resolve().with_name('parameters.ini')
POLICY_PARAMETERS = ('baseline_review_percent', 'baseline_fail_percent', 'weight_prominence',
                     'weight_flatness', 'weight_cleanliness', 'weight_snr')
# default, type, lower bound, upper bound, lower inclusive, bilingual description
SPECS = {
    'strictness': ('auto', str, None, None, True, '清理倍率 / RFI strictness; 可选 / choices: auto, 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 5'),
    'pass_strictness': (1., float, .2, 5, True, '核验倍率 / Verification threshold multiplier'),
    'pass_z': (8., float, 0, 10, False, '通过评分门限 / Passing quality score threshold'),
    'baseline_review_percent': (10., float, 0, 100, False, '基线 RMS/主脉冲高度复查下限（%），含端点 / Baseline RMS/peak review minimum (%), inclusive; 必须小于 fail 门限 / must be below fail threshold'),
    'baseline_fail_percent': (20., float, 0, 100, False, '基线 RMS/主脉冲高度失败上限（%），超过才 fail / Baseline RMS/peak fail maximum (%), fail only above this value'),
    'weight_prominence': (30., float, 0, 100, True, '脉冲凸显度权重（%） / Pulse prominence weight (%); 四项合计100 / four weights must sum to 100'),
    'weight_flatness': (30., float, 0, 100, True, '基线平坦度权重（%） / Baseline flatness weight (%); 四项合计100 / four weights must sum to 100'),
    'weight_cleanliness': (30., float, 0, 100, True, '残余 RFI 洁净度权重（%） / Residual RFI cleanliness weight (%); 四项合计100 / four weights must sum to 100'),
    'weight_snr': (10., float, 0, 100, True, '信噪比权重（%） / S/N weight (%); 四项合计100 / four weights must sum to 100'),
    'jobs': (0, int, 0, None, True, '并行数，0=自动 / Parallel jobs, 0=automatic'),
    'std_frac': (.1, float, 0, 1, False, '参考脉冲峰值比例 / Template on-pulse peak fraction'),
    'chan_sigma': (5., float, 0, None, False, '通道门限 / Channel sigma threshold'),
    'sub_sigma': (5., float, 0, None, False, '子积分门限 / Subintegration sigma threshold'),
    'cell_sigma': (5., float, 0, None, False, '单元门限 / Cell sigma threshold'),
    'rad_max': (2**.5, float, 1, None, False, '噪声比容差倍率 / Radiometer ratio tolerance'),
    'var_ratio': (2., float, 1, None, False, '宽带方差倍率，0=显著性检验 / Broadband variance ratio, 0=significance test'),
    'power_tol': (.5, float, 0, None, True, '窄带功率超额容差 / Narrow-band excess power tolerance'),
    'sub_power_max': (2., float, 1, None, False, '子积分功率倍率 / Subintegration power ratio'),
    'iqrm_sigma': (4., float, 0, None, True, 'IQRM 门限，0=关闭 / IQRM threshold, 0=disabled'),
    'iqrm_radius': (.1, float, 0, 1, False, 'IQRM 通道半径比例 / IQRM channel radius fraction'),
    'chan_frac': (.5, float, 0, 1, False, '整通道剔除比例 / Channel promotion fraction'),
    'sub_frac': (.5, float, 0, 1, False, '整子积分剔除比例 / Subintegration promotion fraction'),
    'fwin': (15, int, 3, None, True, '频率中位数窗口（通道） / Frequency median window (channels)'),
    'twin_sec': (600., float, 0, None, False, '时间中位数窗口（秒） / Time median window (seconds)'),
    'st_levels': (6, int, 1, 20, True, 'SumThreshold 层数 / SumThreshold levels'),
    'st_rho': (2**.5, float, 1, None, False, 'SumThreshold 门限比 / SumThreshold threshold ratio'),
    'min_nsub': (4, int, 1, None, True, '最少子积分数 / Minimum subintegrations'),
    'tmpl_eps': (.2, float, 0, None, True, '模板失配容差 / Template mismatch tolerance'),
    'snr_margin': (2., float, 0, None, True, 'S/N 幅度余量 / S/N amplitude margin (sigma)'),
    'snr_groups': (64, int, 1, None, True, 'S/N 分组数 / S/N channel groups'),
    'max_iter': (5, int, 1, None, True, '最大清理轮数 / Maximum cleaning iterations'),
    'warn_frac': (.5, float, 0, 1, True, '剔除比例警告门限 / Removed fraction warning threshold'),
    'no_physical_rfi': (False, bool, None, None, True, '关闭物理 RFI 检测 / Disable physical RFI detection'),
    'template_tests': (True, bool, None, None, True, '启用模板检测 / Enable template tests'),
    'snr_select': (True, bool, None, None, True, '启用 S/N 频带选择 / Enable S/N band selection'),
    'zap_single_pol': (False, bool, None, None, True, '剔除单路偏振 / Zap single-polarization cells'),
}


def bounds(name):
    _, kind, lo, hi, inclusive, _ = SPECS[name]
    if kind is str:
        return '可选项见上 / choices above'
    if kind is bool:
        return '可选 / choices: true, false'
    interval = f'{"[" if inclusive else "("}{lo}, {hi if hi is not None else "+inf"}{"]" if hi is not None else ")"}'
    if name == 'var_ratio':
        interval = '0 or ' + interval
    return f'范围 / range: {interval}; ' + ('整数 / integer' if kind is int else '有限实数 / finite number')


def convert(name, raw):
    if name not in SPECS:
        raise ValueError(f'未知参数 / Unknown parameter: {name}')
    _, kind, lo, hi, inclusive, _ = SPECS[name]
    try:
        if kind is str:
            if raw.strip().lower() == 'auto':
                return 'auto'
            value = float(raw)
            if value not in (.3, .5, .8, 1, 1.5, 2, 3, 5):
                raise ValueError('invalid strictness level')
            return f'{value:g}'
        if kind is bool:
            return configparser.ConfigParser.BOOLEAN_STATES[raw.strip().lower()]
        value = kind(raw)
        if not math.isfinite(value):
            raise ValueError('non-finite value')
        if name == 'var_ratio' and value == 0:
            return value
        if (lo is not None and (value < lo if inclusive else value <= lo)) or (hi is not None and value > hi):
            raise ValueError('out of range')
        return value
    except (ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f'{name}: {bounds(name)}; {SPECS[name][-1]}') from exc


def validate_settings(values):
    if values['baseline_review_percent'] >= values['baseline_fail_percent']:
        raise ValueError('baseline_review_percent 必须小于 / must be below baseline_fail_percent')
    total = sum(values[name] for name in SPECS if name.startswith('weight_'))
    if not math.isclose(total, 100., rel_tol=0, abs_tol=1e-8):
        raise ValueError('四项评分权重必须合计100% / Four quality weights must sum to 100%')


def load(path=None):
    path = Path(path) if path is not None else PARAMETERS_PATH
    values = {name: spec[0] for name, spec in SPECS.items()}
    if not path.exists():
        return values
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#',))
    try:
        with path.open(encoding='utf-8') as stream:
            config.read_file(stream)
        if config.defaults() or config.sections() != ['parameters']:
            raise ValueError('只允许 [parameters] 节 / Only [parameters] is allowed')
        for name, raw in config['parameters'].items():
            values[name] = convert(name, raw)
        validate_settings(values)
    except (configparser.Error, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return values


def defaults():
    values = load()
    level = values.pop('strictness')
    values.update(strictness=1. if level == 'auto' else float(level), auto_strictness=level == 'auto')
    return values


def save(values, path=None):
    path = Path(path) if path is not None else PARAMETERS_PATH
    validate_settings(values)
    lines = ['# rfizap 持久默认参数 / Persistent default parameters',
             '# 命令行显式参数优先 / Explicit command-line options take precedence',
             '# 修改后使用 --force 或新输出目录重算 / Use --force or a new output directory to reprocess',
             '[parameters]']
    for name, spec in SPECS.items():
        value = values[name]
        raw = str(value).lower() if isinstance(value, bool) else str(value)
        convert(name, raw)
        lines.append(f'{name} = {raw}  # {spec[-1]}; {bounds(name)}')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write('\n'.join(lines) + '\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        values = load()
        if argv:
            for assignment in argv:
                name, sep, raw = assignment.partition('=')
                if not sep:
                    raise ValueError('用法 / Usage: rfizap --parameters name=value ...')
                name = name.strip().replace('-', '_')
                values[name] = convert(name, raw)
        else:
            print(f'配置文件 / Parameters: {PARAMETERS_PATH}')
            print('输入 name=value 修改；空行保存退出；Ctrl+C 取消 / Enter name=value; blank saves; Ctrl+C cancels')
            for name, value in values.items():
                print(f'  {name} = {value}  # {SPECS[name][-1]}; {bounds(name)}')
            while True:
                raw = input('parameters> ').strip()
                if not raw:
                    break
                name, sep, value = raw.partition('=')
                name = name.strip().replace('-', '_')
                try:
                    if not sep:
                        raise ValueError('请输入 / Enter name=value')
                    values[name] = convert(name, value.strip())
                except ValueError as exc:
                    print(exc)
        save(values)
        print(f'已保存 / Saved: {PARAMETERS_PATH}')
        return 0
    except (EOFError, KeyboardInterrupt):
        print('\n已取消，未保存 / Cancelled, no changes saved')
        return 0
    except (OSError, ValueError) as exc:
        print(f'参数错误 / Parameter error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
