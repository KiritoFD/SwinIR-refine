# 研究报告

[文档树](../README.md)　/　报告

**推荐阅读：[WaveSR 结题报告 · 12 页 PDF](WaveSR.pdf)**。这是原始《WaveSR_第一组实验报告》，与交稿时的 `main.pdf` 逐字节相同。第 7 节给出重训基线、训练预算与分层结果，附录收录效率、失败实验和跨尺度边界。

| 版本 | 用途 |
|:--|:--|
| [Markdown](WaveSR.md) | 可直接在 GitHub 阅读和引用章节；已修复插图路径，补充结题口径 |
| [Word](WaveSR.docx) | 编辑版，保留原始排版 |
| [早版 PDF · 11 页](WaveSR-brief.pdf) | 交稿前的《WaveSR_实验报告》，用于比较版本 |
| [LaTeX](tex/main.tex) | 12 页定稿的源文件；配图分为[方法](tex/methods/)和[结果](tex/results/) |

在 `docs/report/tex/` 下执行两次 `xelatex -halt-on-error main.tex` 更新交叉引用。字体使用 TeX Gyre TermesX、TeX Gyre Heros、TeX Gyre Termes Math、Fandol、JetBrains Mono 与 Microsoft YaHei。归档时已从拆分后的目录编译出 12 页。

**引用提示**：原 PDF 和制版源文件保留交稿表述。`87/100` 对应的 `p = 1.31 × 10⁻¹⁴` 来自双侧符号检验，见[统计勘误](../results/README.md)。[主表](../results/main_x2.csv)中的 DISTS `0.1162 → 0.1135` 对应单次前向；WD-DCP + TTA 对应 `0.1138`。PDF 附录的命令为当时的示意写法，实际运行参数见[源码说明](../../source/README.md)。
