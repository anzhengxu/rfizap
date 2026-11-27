#!/usr/bin/env bash
# Batch RFI excision + pulse verification with rfizap.py.  Inputs are never modified.
#
#   rfizap.sh                         # auto strictness; no configuration prompts
#   rfizap.sh -k 1.5 -j 3 DIR|FILES   # strictness 1.5, 3 files in parallel
#   rfizap.sh -k 1 -O out --keep-failed /path/to/obs/*.rf
#   python rfizap.py -h               # every option
#
# Without file arguments the archives (*.rf *.st *.ar *.clfd *.zap) of the
# current directory are used; for X.clfd the raw X is taken instead when it
# exists here or in ./clfd/ (clfd can zero the live band of NSRT data).
# Directory scans skip manual products; explicitly supplied paths are accepted.
set -euo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
    echo '需要 Bash >= 4。Debian/Ubuntu: sudo apt-get install bash；Fedora/RHEL: sudo dnf install bash' >&2
    exit 1
fi
if ! command -v readlink >/dev/null 2>&1; then
    echo '缺少 coreutils/readlink。Debian/Ubuntu: sudo apt-get install coreutils；Fedora/RHEL: sudo dnf install coreutils' >&2
    exit 1
fi
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
here="$(cd -- "$(dirname -- "$script_path")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

# Respect an explicit interpreter; otherwise prefer the active environment,
# with common Conda locations as a convenience, not as a machine requirement.
py=""
fallback=""
if [[ -n "${PYTHON:-}" ]]; then
    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        echo "指定的 PYTHON 不存在：$PYTHON；请激活可用环境或设置完整解释器路径。" >&2
        echo '安装环境：conda create -n pulsar -c conda-forge python psrchive numpy matplotlib' >&2
        echo 'Conda 下载：https://docs.anaconda.com/miniconda/install/' >&2
        exit 1
    fi
    py="$PYTHON"
else
    for c in "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" python python3 \
             "$HOME/miniconda3/envs/pulsar/bin/python" "$HOME/anaconda3/envs/pulsar/bin/python" \
             "$HOME/miniforge3/envs/pulsar/bin/python" /opt/conda/envs/pulsar/bin/python; do
        if [[ -n "$c" ]] && command -v "$c" >/dev/null 2>&1; then
            [[ -n "$fallback" ]] || fallback="$c"
            if "$c" -c 'import psrchive; assert callable(psrchive.Archive_load)' 2>/dev/null; then
                py="$c"
                break
            fi
        fi
    done
    [[ -n "$py" ]] || py="$fallback"
fi
if [[ -z "$py" ]]; then
    cat >&2 <<'EOF'
没有找到 Python >= 3.10。请先安装 Miniconda：
  https://docs.anaconda.com/miniconda/install/
安装后建立运行环境：
  conda create -n pulsar -c conda-forge python psrchive numpy matplotlib
  conda activate pulsar
EOF
    exit 1
fi
# argparse help must not depend on finding input archives or entering a menu.
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec "$py" "$here/rfizap.py" --help
    fi
done
if [[ "${1:-}" == --parameters ]]; then
    shift
    exec "$py" "$here/rfizap_parameters.py" "$@"
fi
if [[ "${1:-}" == --check-deps ]]; then
    shift
    exec "$py" "$here/check_dependencies.py" "$@"
fi
checks=(--quiet)
review_required=false
for arg in "$@"; do
    [[ "$arg" != --no-plot ]] || checks+=(--no-plot)
    [[ "$arg" != --check ]] || review_required=true
done
if [[ "$review_required" == false ]]; then checks+=(--batch-only); fi
"$py" "$here/check_dependencies.py" "${checks[@]}"
if [[ "${1:-}" == --version ]]; then
    echo 'rfizap'
    exit 0
fi

opts=() files=()
while (( $# )); do
    case "$1" in
        --auto-strictness) opts+=("$1"); shift ;;
        -k|--strictness) opts+=("$1" "$2"); shift 2 ;;
        --baseline-review-percent|--baseline-fail-percent|--weight-prominence|--weight-flatness|--weight-cleanliness|--weight-snr|--verification|-O|--outdir|-e|--ext|-j|--jobs|--pass-strictness|--pass-z|--keep-freq|--keep-chan|--offpulse|--std|--std-frac|--*-sigma|--rad-max|--var-ratio|--power-tol|--sub-power-max|--iqrm-radius|--chan-frac|--sub-frac|--fwin|--twin-sec|--st-levels|--st-rho|--min-nsub|--tmpl-eps|--snr-margin|--snr-groups|--max-iter|--warn-frac)
            if [[ "$1" == --keep-freq || "$1" == --keep-chan ]]; then opts+=("$1" "$2" "$3"); shift 3
            else opts+=("$1" "$2"); shift 2; fi ;;
        -*) opts+=("$1"); shift ;;
        *)  files+=("$1"); shift ;;
    esac
done

pick() {   # archives of one directory, raw preferred over clfd products
    local d="$1" f raw
    shopt -s nullglob
    for f in "$d"/*.rf "$d"/*.st "$d"/*.ar "$d"/*.zap "$d"/*.clfd; do
        case "$f" in *.pazi|*.rz) continue ;; esac
        if [[ "$f" == *.clfd ]]; then
            raw="${f%.clfd}"
            [[ -f "$raw" ]] && continue                               # raw is in the list already
            [[ -f "$d/clfd/$(basename "$raw")" ]] && { echo "$d/clfd/$(basename "$raw")"; continue; }
        fi
        echo "$f"
    done
}

inputs=()
if (( ${#files[@]} == 0 )); then files=("."); fi
for f in "${files[@]}"; do
    if [[ -d "$f" ]]; then mapfile -t -O "${#inputs[@]}" inputs < <(pick "$f")
    else inputs+=("$f"); fi
done
(( ${#inputs[@]} )) || { echo "no archives found" >&2; exit 1; }


echo "rfizap: ${#inputs[@]} archives, $py"
exec "$py" "$here/rfizap.py" "${opts[@]}" "${inputs[@]}"
