"""Apply the physical inverse-problem narrative to the retained local artifacts."""
from pathlib import Path
import re
import shutil
from pptx import Presentation
from pptx.util import Pt
from docx import Document
from docx.shared import Pt as DocPt
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
BACK = ROOT / '.tmp_diag' / 'before_narrative'
BACK.mkdir(parents=True, exist_ok=True)
for name in ['RealSR_真实超分_论文汇报.pptx', 'RealSR_实验报告.docx', 'RealSR_实验报告.md', 'RealSR_汇报讲稿.md']:
    if not (BACK / name).exists():
        shutil.copy2(ROOT / name, BACK / name)

replacements = {
 '真实世界图像超分：\n硬件感知 U-Net 与\n小波分频回归': '二维物理逆问题：\n归纳偏置回归与\n真实图像超分',
 '先拆清真实变焦退化与斑块错位根因，再以计算受限架构、全链路 Haar 分频与双战线路线排雷吃满可预测保真度。': '让算子的二维几何先验与硬件计算形态，共同对齐局部 PSF、采样与亚像素相位约束。',
 '先看清真实退化本质，再用三板斧破局': '回归物理本质：空间分级、频域解耦、二维几何',
 '不盲目跟风更大 Transformer / 状态空间模型，先定性定量定位真实瓶颈': '真实超分是受局部 PSF、采样与相位约束的二维逆问题；架构应同时对齐几何与硬件',
 '核心痛点诊断：真实双摄超分究竟卡在哪里？': '全篇主张：让二维重建的算子，尊重二维物理结构',
 '架构保相位 + 硬件算效真相': '空间分级：局部卷积 + 深层注意力',
 '质量 + 算效双战线实证关线': '二维邻域与扫描路径的匹配边界',
 '为什么选 Stride-1 残差 U-Net？保相位与均衡通道': 'Attention Is Not All You Need：空间尺度分工',
 '先双三次对齐目标高分网格再卷积 + 零初始化残差头；基于标度律推导 1:2:4:4 通道倍率': '浅层 128² / 64² 卷积保局部相位；深层 32² / 16² 注意力聚合全局信息',
 'U-Net 替代 DiT：RTX 4090 Roofline 与 MFU 真相': '几何与硬件双重对齐：实测训练吞吐提升 7.4×',
 'Haar 小波正交分频：损失端解耦，拒绝拆网络': '正交棱镜：空间交给 U-Net，频域交给 Haar',
 '2 级正交 Haar 高频子带监督 + 4 向二进循环平移集成；单路主干损失分频完胜双路拆频架构': '2 级紧支撑 Haar + 4 向循环平移；监督高频缺口，保持单路骨干的跨频交互',
 '免训练小波一致性投影（WD-DCP）：只纠低频，零改高频': '同一把正交棱镜：训练补高频，推理纠低频',
 'Mamba Out! 质量与算效双战线证伪': 'Mamba Out! 蚂蚁沿刻痕爬行：二维邻域的代价',
 '8 组受控实验矩阵 + RTX 4090 真机剖析（含 0.59M VDSR 小参锚点，彻底堵死“参数不对等”追问）': '扫描路径拉长部分二维近邻距离；质量与吞吐证据限定于本次配置、预算和实现',
 '为什么小样本下坚决否定 Mamba（三重铁证）': '本次扫描配置为何退出：质量、吞吐与扩容预算',
 '把可预测高频做满，比盲目跟风架构更重要': '面向二维物理逆问题，让归纳偏置回归',
 '核心定调：看清物理退化、尊重硬件规律，用扎实可复现的回归吃满真实超分上限。': '核心主张：几何先验 × 空间尺度 × 频率分工 × 硬件形态，共同服务真实重建。',
 '③ Mamba Out 双线证伪': '③ 扫描路线的适用边界',
 '物理不可扩至 18M': '本次单卡预算难扩容',
 '物理不可扩容': '本次预算难扩容',
 '物理不可扩': '本次预算难扩',
 '零纹理损伤': '所用 Haar 分解下高频增量为零',
 '≥3.6%': '≥3.6%（下界）',
 '算效墙导致物理不可扩': '本次实现与单卡预算限制扩容',
 '双线证伪': '双线检验',
 '双战线证伪': '双战线检验',
 '物理上根本无法在单卡预算内扩到 18M': '在本次实现与单卡预算内难以扩到 18M',
 '30 s/步不可扩容': '30 s/步，预算受限',
 '质量与算效双战线实证证伪': '质量与算效双战线实证检验',
 '真实世界单幅图像超分辨率重建实验报告': '二维物理逆问题的归纳偏置回归：真实超分实验报告',
 'RealSR V3 ×2：硬件感知 U-Net 架构、Haar 全链路分频与 Mamba Out 实证': 'RealSR V3 ×2：空间尺度分工、频域解耦与扫描路线边界',
}

notes = {
1: '各位老师、同学大家好。今天汇报的主题是面向二维物理逆问题的归纳偏置回归。别用为一维语言设计的锤子，去砸二维光学重建的钉子——这句话是一个提醒：架构选择要从任务出发。真实超分受到局部光学点扩散函数、采样与亚像素相位约束。我们的实验要回答：什么算子既尊重二维几何，又能有效使用硬件？最终模型在官方 100 对测试集达到 34.46 dB。',
2: '全篇只有一条主线：让算子几何与硬件形态同时对齐二维物理问题。第一步，空间分级：浅层卷积负责局部相位，深层低分辨率注意力聚合上下文。第二步，频域解耦：用 Haar 这把正交棱镜，训练补高频，推理纠低频。第三步，用扫描路线的失败检验边界。这里讨论的是几百对真实配对的保真重建，不是否定 Transformer 或 SSM 在其他视觉任务中的价值。',
4: 'Attention is not all you need。卷积天然具有局部连接与平移等变先验，适合在高分辨率网格处理边缘和纹理；下采样与边界会削弱整个 U-Net 的严格等变性，不能把两者混同。我们让浅层 128 平方和 64 平方用卷积保相位，深层 32 平方和 16 平方再开注意力。相比 128 平方网格，位置数减少 16 到 64 倍，但不是零代价。窗口注意力也是合理的局部性设计，并不等同卷积。本实验 Stride-1 入口单项提升 0.55 dB，四倍扩参却只提高 0.05 dB。',
5: '空间分工还要经得起硬件检验。本次 DiT-S 使用 4096 个 token，约 64% 计数算力落在二次注意力上。完整训练步每图 1604.6 对 141.6 GFLOP，相差 11.3 倍。DiT 的 MFU 达 30.8%，高于 U-Net 的 20%，吞吐却只有每秒 31.7 张，对比 233 张，差 7.4 倍。说明跑满硬件与高效完成任务是两件事。这是当前形状、算子与计数口径下的证据，不是所有 Transformer 的效率定律。',
6: '空间维交给 U-Net，频域维交给 Haar。配对相位不确定时，L2 条件均值与 L1 条件中位数可能平滑高频，这是一种解释，不是像素损失必然模糊的定理。Haar 紧支撑、正交、实现简单，适合局部频带诊断。我们把额外小波损失集中在高频，剔除其中的 LL 项；这不等于模型没有低频约束。最高倍频程能量比 0.436 指向缺口位置。单路损失分频达到 34.31 dB，双路拆网为 33.85 dB，相差 0.46 dB；跨频交互受损是可能解释。没有匹配对照，就不声称 Haar 必然胜过 FFT 或高阶小波。',
7: '训练补高频，推理反过来只纠低频。WD-DCP 用真实低清输入构造一致性反馈，并令高频反馈系数为零。零改写指所用 Haar 分解与数值单测中的高频增量，不代表全部感知细节都获保证。联合 TTA 后达到 34.46 dB，DISTS 降至 0.1138，而 MUSIQ 从 56.02 回落到 55.44。我们保留这个权衡，并继续在独立验证集复核投影步长。',
10: '想象一只蚂蚁沿墓碑刻痕爬行：局部每一步都清楚，却不易看见整个二维字形。这是扫描路径的比喻。光栅展开后，垂直相邻像素会隔开一行；多向扫描能缓解，也引入额外状态与计算。不能说 Mamba 必然逐步串行，它支持并行扫描，选择性记忆也不必然遗忘。回到实验：等 328k 样本时，本次 Mamba 落后 U-Net 2.28 dB；给到 1.54M 仍只有 33.42，低于 VDSR 的 33.68。官核 MFU 至少 3.6%，这是未计融合扫描 FLOPs 的估计下界；全分辨率配置约 30 秒一步，回退配置显存需求达 50.3 GB。10.3 小时包括环境和矩阵探索，1.6 小时是 U-Net 训练，两者不是同口径速度比。结论是本次单卡预算下停止该路线，不是证明 SSM 在视觉任务普遍无效，也不能把差距单独归因于拓扑。',
12: '回到开场：别让一维序列习惯替我们决定二维重建架构。空间上，浅层卷积与深层注意力分工；频域上，Haar 训练补高频、推理纠低频；硬件上，用完成任务的吞吐和质量判断效率。三条发现共同支持一个有范围的结论：在本次小样本真实配对重建中，尊重二维几何、尺度与频率结构的归纳偏置，比单纯追逐架构更有价值。谢谢大家。',
}

prs = Presentation(str(BACK / 'RealSR_真实超分_论文汇报.pptx'))
for idx, slide in enumerate(prs.slides, 1):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for p in shape.text_frame.paragraphs:
            old = p.text
            new = old
            for a,b in replacements.items():
                new = new.replace(a,b)
            if new != old:
                if p.runs:
                    p.runs[0].text = new
                    for r in list(p.runs)[1:]:
                        r.text = ''
                else:
                    p.text = new
        # Cover title spans several paragraphs.
        if idx == 1 and shape.text.startswith('真实世界图像超分：'):
            for p,t in zip(shape.text_frame.paragraphs,['二维物理逆问题：','归纳偏置回归与','真实图像超分']):
                p.runs[0].text=t
        if idx in (4,10) and shape.top < 900000 and shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    if r.font.size and r.font.size.pt >= 20:
                        r.font.size=Pt(20)
    if idx in notes:
        slide.notes_slide.notes_text_frame.text=notes[idx]
    if idx == 3:
        slide.notes_slide.notes_text_frame.text = '频谱诊断显示最高倍频程能量比为 0.436，提示缺口集中于高频；这不是信息不可恢复的严格证明。0.3–0.4 px 是错位模拟条件，对应 34.4–35.7 dB 敏感度参考带。真实网格配准另有约 0.47–0.48 px 局部残差测量，二者不能混同；参考带也不是模型精度的数学上界。'
    if idx == 10:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.startswith('1. 质量等样本'):
                lines = [
                    '1. 质量：328k 等样本落后 2.28 dB；1.54M 样本达 33.42 dB，低于 VDSR 33.68。容量与优化仍是混杂因素。',
                    '2. 算效：官核 MFU ≥3.6% 是漏计扫描 FLOPs 的下界；全分辨率约 30 s/步，回退配置需 50.3 GB。',
                    '3. 解释：二维近邻的序列距离被拉长；Mamba 支持并行扫描。10.3h 探索与 1.6h 训练不可作为速度比。',
                ]
                for j,p in enumerate(shape.text_frame.paragraphs):
                    for r in p.runs:
                        r.text=''
                    if j < len(lines):
                        p.runs[0].text=lines[j]
prs.save(str(ROOT / 'RealSR_真实超分_论文汇报.pptx'))
script = ['# RealSR 汇报讲稿：面向二维物理逆问题的归纳偏置回归\n', '> 12 页主线 + 3 页备查附录，约 9 分钟；括号内为建议用时。\n']
for i,s in enumerate(prs.slides,1):
    script += [f'## P{i:02d}（'+ ('备查' if i>12 else ('65 秒' if i==10 else '40 秒'))+'）\n', s.notes_slide.notes_text_frame.text+'\n']
(ROOT/'RealSR_汇报讲稿.md').write_text('\n'.join(script),encoding='utf-8')

theory = [
 ('研究立意：面向二维物理逆问题的归纳偏置回归', True),
 ('真实超分可概括为局部空间变化 PSF、采样、噪声与配准残差共同作用下的二维逆问题。架构选择应使算子的几何归纳偏置与硬件计算形态同时匹配任务。本文将三项发现组织为“空间尺度分工—频域正交解耦—扫描路线边界”的证据链，而非架构优劣的普遍排名。',False),
 ('空间分级：浅层卷积与深层注意力',True),
 ('局部卷积具有平移等变先验，适合高分辨率边缘与相位重建；整个含下采样与边界处理的 U-Net 并非严格平移等变。深层位置数降低后引入注意力，可减少全局交互开销。窗口注意力具有内容自适应权重，不能等同卷积。7.4× 是本次 U-Net 与 DiT-S 的训练吞吐比，不能外推至所有 Transformer。',False),
 ('频域解耦：Haar 作为局部正交棱镜',True),
 ('在配对相位不确定时，L2 的条件均值与 L1 的条件中位数可能平滑纹理，但像素损失并非必然模糊。Haar 的紧支撑与正交性提供简洁的局部频带分工：额外小波损失排除 LL，推理反馈令高频系数为零；这不等于取消全部低频约束，也不保证所有感知纹理不变。34.31 与 33.85 dB 支持本次单路损失分频优于双路拆网，尚不能证明唯一原因是跨频交互，或证明 Haar 普遍优于 FFT、db4、DTCWT。',False),
 ('扫描边界：二维邻域距离与实现代价',True),
 ('光栅序列使部分二维近邻相隔约一行的序列距离；多向扫描可缓解这种偏置。Mamba 原论文采用硬件感知并行扫描，因此不应将低吞吐解释为不可并行的逐步串行，也不能断言选择性状态必然指数遗忘。本次等样本差距 2.28 dB 同时受容量、优化与实现影响，不能独立识别拓扑的因果效应。官核 MFU ≥3.6% 是未计融合扫描 FLOPs 的估计下界；30 s/步与 50.3 GB 分别属于特定全分辨率及回退配置。10.3h 探索总耗时与 1.6h 训练耗时口径不同。',False),
 ('证据边界与文献依据',True),
 ('0.3–0.4 px 是错位敏感度模拟条件，不能直接写作所有真实配对的实测位移。本文结论限于数百对真实配对、所测配置与单卡预算；“二维几何—硬件双重对齐”是受实验证据支持的设计解释，尚非排除其他混杂因素的因果定理。相关依据：Liang et al., SwinIR, ICCVW 2021, https://arxiv.org/abs/2108.10257；Gu and Dao, Mamba, https://arxiv.org/abs/2312.00752。',False),
]
doc=Document(str(BACK/'RealSR_实验报告.docx'))
paras = list(doc.paragraphs) + [p for table in doc.tables for row in table.rows for cell in row.cells for p in cell.paragraphs]
for p in paras:
    for a,b in replacements.items():
        if a in p.text:
            for r in p.runs:
                r.text=r.text.replace(a,b)
anchor=next(p for p in doc.paragraphs if p.text.startswith('一、'))
for text,heading in theory:
    p=anchor.insert_paragraph_before(text)
    p.style=doc.styles['Heading 2'] if heading else doc.styles['Normal']
    for r in p.runs:
        r.font.size=DocPt(12 if heading else 10)
        r.font.name='Microsoft YaHei'
doc.save(str(ROOT/'RealSR_实验报告.docx'))
md=(BACK/'RealSR_实验报告.md').read_text(encoding='utf-8')
for a,b in replacements.items():
    md=md.replace(a,b)
pos=md.index('## 一、')
md=md[:pos]+'\n'.join(('### ' if h else '')+t+'\n' for t,h in theory)+'\n'+md[pos:]
(ROOT/'RealSR_实验报告.md').write_text(md,encoding='utf-8')
print('Updated PPTX, notes, script, DOCX and Markdown report.')
