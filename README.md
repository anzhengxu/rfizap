# rfizap：折叠脉冲星数据的 RFI 清理与复核

作者：安政旭 西华师范大学/中国科学院新疆天文台，with gpt-6.1-sol

rfizap 用于批量清理 PSRFITS folded archive 中受射频干扰（RFI）影响的通道、子积分和局部单元，并生成诊断图与质量报告；`rficheck` 用于人工复核和分类。

**输入文件不会被修改。** 清理通过将受影响单元的权重置零实现，保留数据值、维度和偏振。PSRFITS 输出只更新 `DAT_WTS` 和相关校验和，其余数据区域保持不变；其他格式由 PSRCHIVE 写出。

兼容 SUBINT 头缺少 `NPOL`、`NCHAN` 或 `NBIN` 的旧 PSRFITS：使用 PSRCHIVE 读出的维度，并检查权重列长度及写出后重读的维度和权重；已有字段与实际维度不符时仍会报错。

## 安装

需要 Linux、Bash 4+、Python 3.10+、NumPy 1.20+、Matplotlib 和 **PSRCHIVE Python 绑定**。人工复核使用 `feh` 和 Ghostscript，需要可连接的 X11 显示端。仅安装 `pam` 等命令行工具不足以运行 rfizap。

可以使用已有环境，也可以创建 Conda 环境：

```bash
conda create -n pulsar -c conda-forge python psrchive numpy matplotlib
conda activate pulsar
```

下载 `rfizap-lite.tar.gz` 和配套的 `rfizap-lite.tar.gz.sha256`，在同一目录校验并解压：

```bash
sha256sum -c rfizap-lite.tar.gz.sha256
tar -xzf rfizap-lite.tar.gz
cd rfizap-lite
```

在解压目录（或源码目录）中安装：

```bash
bash install.sh
export PATH="$HOME/.local/bin:$PATH"
# 安装后重新检查（只检查，不自动安装）：
rfizap --check-deps
```

安装前会检查批处理依赖及 EPS/PS 预览工具 `feh`、Ghostscript。缺少查看工具时，安装器使用 apt-get（Debian/Ubuntu：`feh ghostscript x11-utils`）或 dnf（Fedora/RHEL：`feh ghostscript xorg-x11-utils`）补装并重新检查。系统包安装需要 root 或免密码 sudo，且需要可用包源。NumPy、Matplotlib、PSRCHIVE 等批处理依赖仍须预先准备，安装器不会自动创建或切换 Python 环境。

离线或只希望检查时，可用 `bash install.sh --no-install-deps`。单独补装查看工具可用 `./rfizap.sh --check-deps --install-missing`；也可自行运行 `sudo apt-get install feh ghostscript x11-utils`（Debian/Ubuntu）。

**图形显示要求：** `feh`、`pazi` 使用 X11（Wayland 桌面可通过 XWayland 提供 `DISPLAY`）。查看图片前须建立可用的图形会话。未设置 `DISPLAY` 或连接不可用时，安装器会提示，但仍可安装和运行无界面批处理。远程使用 `ssh -X 用户@服务器`，客户端需有 X Server，两端需 `xauth`，服务器需允许 X11 转发。`pazi` 同样需要图形显示；仅设置 `DISPLAY` 不会创建显示端。

程序文件默认安装到 `~/.local/lib/rfizap/`，命令位于 `~/.local/bin/`，复制程序文件不需要 root 权限。自定义安装位置：

```bash
bash install.sh --prefix /安装前缀
```

然后将该前缀下的 `bin/` 加入 `PATH`。也可以不安装，直接运行 `./rfizap.sh` 和 `./rficheck.sh`。

可用 `PYTHON=/路径/python ./rfizap.sh --check-deps` 指定 Python 解释器。PSRCHIVE 安装见[官方说明](https://psrchive.sourceforge.net/installation.shtml)。写出 PSRFITS 需要安装目录中的 `share/psrheader.fits`；如果程序找不到该文件，请将 `PSRCHIVE` 设置为安装前缀。

## 基本用法

```bash
rfizap                                  # 处理当前目录，自动选择清理倍率和并行数
rfizap -k 1.5 -j 4 -O out /数据目录     # 固定倍率、并行数和输出目录
rfizap one.rf --std reference.std --check # 使用参考轮廓并在完成后人工复核
rfizap one.rf --dry-run -O preview      # 只生成报告、脚本和图片
rfizap -h                               # 查看全部参数
rficheck -h                             # 查看人工复核帮助
```

**推荐直接使用rfizap命令，无需附带任何参数，程序扫描当前目录中的 `.rf`、`.st`、`.ar`、`.zap` 等文件，不递归进入子目录。扫描会跳过 `.pazi`、`.rz` 和指定的参考文件。确定输入文件后，会逐条依次尝试不同的rfi剔除严格程度，并综合每一档位的脉冲判据和rfi清理效果自动选择评分最高的档位并保留输出。默认不使用参考轮廓（若使用，可辅助判定脉冲宽度、形状等信息），输出目录为 `rfizap_out/`。**

### 常用参数

| 参数 | 用途 |
|---|---|
| `-k K` | 固定清理倍率：`0.3、0.5、0.8、1、1.5、2、3、5`；越大通常剔除越多 |
| `--auto-strictness` | 自动搜索倍率（默认），与 `-k` 互斥 |
| `--std PATH` | 同一脉冲星的参考轮廓；`none` 不使用，`auto` 自动查找 |
| `-j N` / `-O DIR` | 并行文件数（0 为自动）/ 输出目录 |
| `--keep-freq LO HI` | 仅保留指定 MHz 频段 |
| `--keep-failed` | 同时保存自动判为 fail 的 archive |
| `--no-plot` / `--dry-run` | 不生成 EPS / 不写出 archive |
| `--check` | 批处理后复核 `recheck/` 中的图片 |
| `--force` | 清除所选输入的旧产物并重新处理 |

参考轮廓只用于确定脉冲范围，不提供坏数据掩码，也不改变输出相位。可以使用信号清晰的 `.std`、`.pazi` 或 `.rz` 文件，即使相位 bin 数不同也可以。`--std auto` 会在输入目录及向上三级目录中查找 `.std`，同层优先选择 `0.std`；处理多源数据时建议明确指定参考文件。

## 参数配置

默认参数保存在程序目录的 `parameters.ini`；安装后通常位于 `~/.local/lib/rfizap/parameters.ini`。文件中标明了各参数的用途和范围。程序每次启动时重新读取配置，命令行选项只覆盖当前运行。

可以通过 `--parameters` 查看或修改参数：

```bash
rfizap --parameters                         # 查看参数并交互修改，空行保存，Ctrl+C 取消
rfizap --parameters strictness=1.5 chan_sigma=6 jobs=4
rfizap --parameters strictness=auto          # 恢复自动倍率
rfizap --parameters baseline_review_percent=12 baseline_fail_percent=25
rfizap --parameters weight_prominence=40 weight_flatness=25 weight_cleanliness=25 weight_snr=10
```

键名使用下划线，布尔值使用 `true/false`。基线复查门限必须小于失败门限；两个门限都用百分数表示。四项评分权重的范围是 0–100%，总和必须为 100%。也可以使用 `--baseline-review-percent`、`--weight-prominence` 等连字符选项，只覆盖当前运行。

启用 Bash 补全：

```bash
source "$HOME/.local/share/bash-completion/completions/rfizap"
```

## 输出与人工复核

以输入 `X.rf`、使用默认选项为例，输出根目录下会生成以下分类目录：

| 自动判定 | 目录 | 产物 |
|---|---|---|
| `passed` | `passed/` | `X.ar`、`X.zap.json`、`X.zap.eps`、`X.zap.psh` |
| `need_recheck` | `recheck/` | `X.ar`、`X.zap.json`、`X.zap.eps` |
| `fail` | `failed/` | JSON、EPS；加 `--keep-failed` 保存 archive |
| 人工选择进一步清理 | `rezap/` | 图片及配套文件 |

图中标题分别为绿色 `passed`、黄色 `recheck` 和红色 `failed`；JSON/CSV 中的判定值仍为 `pass`、`need_recheck` 和 `fail`（目录分别为 `passed`、`recheck`、`failed`）。

JSON 记录参数、质量分项和警告；EPS 对比清理前后的掩码、时间—相位图、频率—相位图和积分轮廓。输出根目录中的 `rfizap_summary_*.csv` 汇总每个文件的判定、剔除比例、分数和耗时。读取或写出错误会标记为 `error`，且可能没有单文件报告。

批处理直接生成 EPS，不需要桌面、Ghostscript 或查看器。人工复核先用 Ghostscript 按 EPS/PS 边界生成临时屏幕预览，再用 `feh` 显示。首次打开时，窗口根据图像比例和显示屏尺寸自动调整，最大为屏幕宽度的 90%、高度的 80%。整轮复核使用同一个窗口，切换图片只更新内容，保留窗口位置和手动调整的尺寸；图片始终等比例适配当前窗口，完整显示内容。下一张预览生成期间继续显示当前图片，生成成功后在窗口中刷新。临时预览在退出时删除，原 EPS/PS 保留论文插图质量。关闭复核窗口会取消未归档选择。`rfizap --check-deps` 检查全部依赖，`rfizap --check-deps --batch-only` 仅检查批处理依赖。普通批处理不会因缺少查看器或显示端而受阻。

EPS 保留文字、坐标轴和曲线的矢量信息，二维强度图嵌入为位图。可用 `graphicx` 插入 LaTeX：

```latex
\usepackage{graphicx}
% 在 figure 环境中：
\includegraphics[width=\linewidth]{rfizap_out/passed/X.zap.eps}
```

`latex → dvips → ps2pdf` 可直接使用 EPS；使用 pdfLaTeX 时可启用 `epstopdf` 自动转换，或先运行 `epstopdf X.zap.eps`，再插入生成的 PDF。

### 启动人工复核

```bash
cd rfizap_out/recheck   # 也可在 passed/ 或 failed/ 中运行
rficheck
# 从任意目录只复核一张：
rficheck /数据/out/failed/X.zap.eps
```

复核窗口打开后，在**终端**按键即可操作，无需回车：

| 按键 | 操作 |
|---|---|
| `p` / `f` | 暂记为通过 / 失败，下一张；分别归档到 `passed/`、`failed/` |
| `r` | 选择：`1` 对原始文件执行 `pazi`；`2` 对自动处理后的 AR 执行 `pazi`；`3` 暂不处理，暂记移入 `rezap/` |
| `b` | 返回上一张并撤销该张选择，可连续返回，跳过已即时完成的 `pazi` 项 |
| `q` | 归档已判定项后退出，未判定项保留原位 |
| `Ctrl+C` 或关闭窗口 | 放弃尚未归档的选择；已经完成的 `pazi` 处理保留 |

全部看完或按 `q` 后，程序会统一移动普通分类的图片及配套文件。同名文件不会覆盖，归档失败会回滚。自动判定为 `fail` 且没有 archive 时，如果选择 `p` 或 `r` → `3`，程序会按报告中保存的参数补生成 archive；这要求原始输入仍在原路径，且 PSRCHIVE 等依赖可用。普通人工分类由所在目录体现，JSON、EPS 和 CSV 保留原始自动判定。

选择 `r` → `1` 或 `2` 时，程序会启动 PSRCHIVE 的 `pazi` 图形窗口，保持 `rficheck` 运行并等待窗口交互结束。`1` 从 JSON 报告定位原始文件（如 `.rf`、`.st`）；`2` 使用当前目录中的自动处理 archive，缺少时按报告保存的参数重跑 `rfizap`，强制保留 failed AR。两种方式均操作临时副本，原始输入不变。需要 `pazi` 命令位于 `PATH` 中，并有可用的 X 显示环境。

在 **pazi 图形窗口**中按 `s` 保存，再按 `q` 退出后，`rficheck` 会自动识别本次新生成的非空 `.pazi` 或 `.rz` 文件，将其规范为对应的 `X.ar` 并立即放入 `../passed/`，删除当前目录中对应的 EPS、JSON 和旧自动处理产物，然后显示下一张图片。若生成多个保存文件，采用最后保存的一个；不会覆盖其他分类目录内已有的同名结果，归档失败时会保留手动保存文件并显示其位置。`passed/` 中正在复核的旧 AR 可以被该次手动结果替换。

若未保存便退出 `pazi`，终端会询问：`1` 重新执行 `pazi`，或 `2` 放弃并将该数据的全部配套文件立即移入 `../failed/`（已经位于 failed 时保留原位；本次补生成的 AR 一并保留）。处理结束后自动显示下一张。以上即时归档不受后续 `b`、`Ctrl+C` 或关闭复核窗口影响。

批处理被 `Ctrl+C` 中断后，重新执行相同命令会跳过已完成文件并重试未完成项。**续跑不会比较输入内容或参数是否变化**：修改参数后，请使用新的 `-O` 目录，或加 `--force` 重新计算。`--force` 会清除所选输入在各分类目录中的旧产物（包括 archive），即使同时使用 `--dry-run` 也会清除。

## 清理与判定原理

清理结合稳健统计、IQRM、SumThreshold、低噪声组参照，以及消色散前后的零 DM 证据，分别检测异常通道、子积分和局部单元。局部背景检测要求相关结构与异常噪声同时得到支持。程序只将受影响单元的权重置零，不对原始数据做平滑或基线扣除。自动模式会为每个文件尝试多个清理倍率，并在满足核验约束的候选中优先保留数据。

### 评分与分类

清理后，程序根据脉冲凸显度、基线平坦度、残余 RFI 洁净度和窗口积分 S/N 计算 0–10 分综合评分，默认权重为 30% / 30% / 30% / 10%(可在parameter s.ini中修改)。同时使用脉冲外背景 RMS 与主脉冲高度之比 `R` 检查基线。默认判据如下：

| 判定 | 条件 |
|---|---|
| `passed` | 总分至少 8、R < 10%，双向脉冲支持及相位一致性通过；自动模式还需满足候选约束 |
| `recheck` | R 在 10%–20%（含端点），或存在周期超过整周期 2% 的显著规律基线振荡，或其余未通过但总分至少 5 |
| `failed` | R > 20%（优先于复查条件），或基线无法可靠测量，或其余未通过且总分低于 5 |

双向核验将有效子积分交替分为 A、B：先用其中一半建立模型，在另一半固定相位测量，再交换方向。只有一个有效子积分时，改用两个不重叠频段。两个方向的支持值都必须至少为 4，并满足相位一致性。清理倍率不会改变评分权重和通过门限；自动倍率搜索与最终分类使用同一套评分配置。

评分和门限是工程默认值，尚未完成独立科学标定。使用自动分类时，仍应结合诊断图和观测背景进行人工确认；持续出现在同一相位的宽带干扰仍可能通过核验。

若有其他问题请联系anzhengxu@xao.ac.cn 
