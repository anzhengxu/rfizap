# 技术来源与参考文献

本文列出 rfizap 的方法来源、软件依赖与相关背景。安装和使用见 [README.md](README.md)。

## mvRfi 作者与相关专利

**mvRfi 作者：刘志勇，中国科学院新疆天文台。**

| 项目 | 信息 |
|---|---|
| 专利类别 | 发明专利 |
| 专利名称 | 一种消除脉冲星到达时间数据中宽频时域干扰的方法 |
| 申请号 | **CN201610669695.1** |
| 申请日期 | 2016 年 8 月 15 日 |
| 授权日期 | 2019 年 5 月 14 日 |
| 发明人 | **刘志勇；王娜；陈卯蒸；袁建平；闫文明** |

rfizap 参考了 mvRfi 源码（`mvRfi.cpp`、`mvRfi2018.cpp`）中的 RMS/均值、功率、中位数平滑残差、迭代剔除及低噪声参照思路。rfizap 的低噪声参照采用较干净一半数据的对数 RMS 中位数及选择偏差修正，避免以单个极小值决定参照；相应计算使用 NumPy 独立实现，不调用 mvRfi 程序。

上述软件作者与专利信息分别列示；专利题名所述对象为脉冲星到达时间数据，rfizap 处理的是折叠 archive。这里的引用用于说明来源，不将 mvRfi 或该专利的方法归为本项目原创。

## 主要方法与软件

| 来源 | rfizap 中的用途 |
|---|---|
| mvRfi | 噪声与功率检测、低噪声参照思路，见上节 |
| SumThreshold [1] | 局部统计残差的多尺度异常标记；NumPy 实现，不调用 AOFlagger |
| IQRM [2] | 邻域差分、IQR 稳健尺度及投票筛选；不依赖外部 iqrm 包 |
| PSRCHIVE / PSRFITS [3] | archive 读取、消色散、权重操作及 S/N 诊断 |
| FITS 与校验和规范 [4–5] | 限定 PSRFITS 权重写出范围及更新校验和 |
| 正态分位数近似 [6] | 公式 26.2.23，用于近似等效高斯分数 |
| 零 DM 方法 [7] | 区分宽带干扰与色散信号的背景；本项目在折叠数据上标记单元，不执行零 DM 时间序列相减滤波 |
| NumPy / Matplotlib [14–15] | 数值计算与诊断绘图 |

1. Offringa, A. R., de Bruyn, A. G., Biehl, M., et al. (2010). *Post-correlation radio frequency interference classification methods*. MNRAS, **405**, 155–167. [DOI: 10.1111/j.1365-2966.2010.16471.x](https://doi.org/10.1111/j.1365-2966.2010.16471.x).

2. Morello, V., Rajwade, K. M., & Stappers, B. W. (2022). *IQRM: real-time adaptive RFI masking for radio transient and pulsar searches*. MNRAS, **510**(1), 1393–1403. [DOI: 10.1093/mnras/stab3493](https://doi.org/10.1093/mnras/stab3493).

3. Hotan, A. W., van Straten, W., & Manchester, R. N. (2004). *PSRCHIVE and PSRFITS: An Open Approach to Radio Pulsar Data Storage and Analysis*. PASA, **21**(3), 302–309. [DOI: 10.1071/AS04022](https://doi.org/10.1071/AS04022)；[软件主页](https://psrchive.sourceforge.net/)。

4. Pence, W. D., Chiappetti, L., Page, C. G., Shaw, R. A., & Stobie, E. (2010). *Definition of the Flexible Image Transport System (FITS), version 3.0*. A&A, **524**, A42. [DOI: 10.1051/0004-6361/201015362](https://doi.org/10.1051/0004-6361/201015362).

5. Seaman, R., Pence, W., & Rots, A. (2012). *FITS Checksum Proposal*. 技术提案/预印本，[arXiv:1201.1345](https://arxiv.org/abs/1201.1345)。

6. Abramowitz, M., & Stegun, I. A. (eds., 1964). *Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables*. NBS Applied Mathematics Series 55，公式 26.2.23。[NIST 书目](https://dlmf.nist.gov/bib/A)。

7. Eatough, R. P., Keane, E. F., & Lyne, A. G. (2009). *An interference removal technique for radio pulsar searches*. MNRAS, **395**(1), 410–415. [DOI: 10.1111/j.1365-2966.2009.14524.x](https://doi.org/10.1111/j.1365-2966.2009.14524.x).

## 补充背景

以下文献提供稳健统计、信号处理和脉冲星观测背景，并非 rfizap 整套流程或评分门限的来源。

8. Rousseeuw, P. J., & Croux, C. (1993). *Alternatives to the Median Absolute Deviation*. JASA, **88**(424), 1273–1283. [DOI: 10.1080/01621459.1993.10476408](https://doi.org/10.1080/01621459.1993.10476408). rfizap 使用标准 MAD/IQR，未实现该文全部替代尺度。

9. Turin, G. L. (1960). *An introduction to matched filters*. IRE Transactions on Information Theory, **6**(3), 311–329. [DOI: 10.1109/TIT.1960.1057571](https://doi.org/10.1109/TIT.1960.1057571).

10. Stone, M. (1974). *Cross-Validatory Choice and Assessment of Statistical Predictions*. JRSS B, **36**(2), 111–133. [DOI: 10.1111/j.2517-6161.1974.tb00994.x](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x).

11. Lomb, N. R. (1976). *Least-squares frequency analysis of unequally spaced data*. Ap&SS, **39**(2), 447–462. [DOI: 10.1007/BF00648343](https://doi.org/10.1007/BF00648343). rfizap 在实际脉冲外坐标拟合正弦/余弦，未调用标准 Lomb–Scargle 周期图或其虚警概率公式。

12. Cooley, J. W., & Tukey, J. W. (1965). *An algorithm for the machine calculation of complex Fourier series*. Mathematics of Computation, **19**(90), 297–301. [DOI: 10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1). 实际 FFT 由 NumPy 提供。

13. Lorimer, D. R., & Kramer, M. (2005). *Handbook of Pulsar Astronomy*. Cambridge University Press, Cambridge Observing Handbooks for Research Astronomers, No. 4.

14. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). *Array programming with NumPy*. Nature, **585**, 357–362. [DOI: 10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

15. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, **9**(3), 90–95. [DOI: 10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55).

运行与交互组件的官方文档：[Python](https://docs.python.org/3/)、[Bash](https://www.gnu.org/software/bash/manual/)、[feh](https://feh.finalrewind.org/)、[Ghostscript](https://ghostscript.com/)、[X.Org](https://www.x.org/)。

## 本项目实现范围

rfizap 将上述方法组合为面向折叠 archive 的清理与复核流程，具体实现包括固定相位双向脉冲核验、折叠数据零 DM 佐证、低噪声组参照修正、局部背景相关结构检测、固定权重评分与基线强制分类，以及优先保留数据的 auto 倍率选择。权重写出、诊断报告、人工归档和断点续跑由本项目组织实现。

30%/30%/30%/10% 评分权重、10%/20% 基线比例阈值及其他检测门限均为工程设置，不是上述论文或专利提供的标定结论。清理和倍率选择重复使用同一观测，双向核验不等同于完全独立的外部验证；性能结论需以独立观测、人工标签及注入实验评估。
