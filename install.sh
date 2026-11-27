#!/usr/bin/env bash
# Install relocatable commands into PREFIX/bin after dependency checks/repair.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
prefix="${HOME}/.local"
dependency_options=(--install-missing)
while (( $# )); do
    case "$1" in
        --prefix)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--prefix 需要安装路径' >&2; exit 2; }
            prefix="$2"; shift 2 ;;
        --no-install-deps) dependency_options=(); shift ;;
        *) echo "用法：bash install.sh [--prefix /安装前缀] [--no-install-deps]" >&2; exit 2 ;;
    esac
done
[[ "$prefix" == /* ]] || prefix="$PWD/$prefix"
prefix="${prefix%/}"
[[ -n "$prefix" ]] || prefix="/"
target="$prefix/lib/rfizap"
# Reject either command conflict before copying files.
for command_name in rfizap rficheck; do
    command_path="$prefix/bin/$command_name"
    if [[ -e "$command_path" || -L "$command_path" ]]; then
        if [[ ! -L "$command_path" || "$(readlink -- "$command_path")" != ../lib/rfizap/$command_name.sh ]]; then
            echo "不覆盖已有的其他命令：$command_path" >&2
            exit 1
        fi
    fi
done
# Check before copying; automatically install external feh/Ghostscript review tools.
# Graphical-session availability is reported, not fabricated.
bash "$here/rfizap.sh" --check-deps "${dependency_options[@]}"
mkdir -p -- "$prefix/bin" "$target"
for file in rficheck.py rficheck.sh rfizap.py rfizap_fits.py rfizap.sh rfizap_interactive.py rfizap_parameters.py rfizap-completion.bash check_dependencies.py README.md REFERENCES.md; do
    if [[ "$(readlink -f -- "$here/$file")" != "$(readlink -f -- "$target/$file")" ]]; then
        cp -- "$here/$file" "$target/$file"
    fi
done
# Preserve locally edited defaults during upgrades.
if [[ ! -e "$target/parameters.ini" ]]; then
    cp -- "$here/parameters.ini" "$target/parameters.ini"
fi
completion_dir="$prefix/share/bash-completion/completions"
mkdir -p -- "$completion_dir"
cp -- "$here/rfizap-completion.bash" "$completion_dir/rfizap"
for command_name in rfizap rficheck; do
    chmod +x -- "$target/$command_name.sh"
    ln -sfn -- ../lib/rfizap/$command_name.sh "$prefix/bin/$command_name"
    echo "已安装：$prefix/bin/$command_name"
done
# Remove only the previous command symlink owned by this installer.
legacy_command="$prefix/bin/rfirecheck"
if [[ -L "$legacy_command" && "$(readlink -- "$legacy_command")" == ../lib/rfizap/rfirecheck.sh ]]; then
    rm -- "$legacy_command"
fi
if [[ ":$PATH:" != *":$prefix/bin:"* ]]; then
    printf '将命令目录加入 PATH（可写入 ~/.bashrc）：\n  export PATH=%q:"$PATH"\n' "$prefix/bin"
fi
echo '在观测数据目录执行 rfizap；用 rfizap --check-deps 检查依赖。'
printf '在当前 Bash 启用 Tab 补全（也可写入 ~/.bashrc）：\n  source %q\n' "$completion_dir/rfizap"
