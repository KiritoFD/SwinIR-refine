"""Annotate retained comparison figures and editable tables with publication venues."""
from pathlib import Path
import hashlib
import re
import shutil
from pptx import Presentation
from docx import Document

ROOT = Path(__file__).resolve().parents[2]
VENUES = {'EDSR': 'CVPRW 2017', 'VDSR': 'CVPR 2016', 'RCAN': 'ECCV 2018',
          'RDN': 'CVPR 2018', 'SwinIR': 'ICCVW 2021', 'HAT': 'CVPR 2023',
          'SRFormer': 'ICCV 2023'}
SOURCE = Path(r'C:\Users\xy\.t3\userdata\providers\antigravity\ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32\antigravity-acp\brain\969b315b-cb7c-438b-950c-3d0dccb9ade6\scratch\gen_figs.py')
BACK = ROOT / '.tmp_diag' / 'before_baseline_venues'
BACK.mkdir(parents=True, exist_ok=True)
for name in ['RealSR_真实超分_论文汇报.pptx','RealSR_实验报告.docx','RealSR_实验报告.md']:
    if not (BACK/name).exists():
        shutil.copy2(ROOT/name, BACK/name)

def annotate(text):
    for model,venue in VENUES.items():
        text=re.sub(r'(?<![A-Za-z])'+model+r'(-baseline|-classical|-B|-L)?(?![A-Za-z])',
                    lambda m: m.group(0)+' ['+venue+']',text)
    return text

figs=ROOT/'docs'/'figs'
names=['fig3_official_ladder.png','fig5_tradeoff_wddcp.png','fig_pd_zoom.png']
old={hashlib.sha256((figs/n).read_bytes()).hexdigest(): n for n in names}
src=SOURCE.read_text(encoding='utf-8')
# Change display strings only; numeric arrays and evaluation protocols stay intact.
for a,b in {
 'EDSR-baseline (1.37M)':'EDSR-baseline [CVPRW 2017] (1.37M)',
 'HAT-L (40.7M, 提前早停)':'HAT-L [CVPR 2023] (40.7M, 早停)',
 'VDSR (0.59M)':'VDSR [CVPR 2016] (0.59M)',
 'RCAN (15.44M)':'RCAN [ECCV 2018] (15.44M)',
 'RDN-B (22.12M)':'RDN-B [CVPR 2018] (22.12M)',
 'SRFormer (10.40M)':'SRFormer [ICCV 2023] (10.40M)',
 'SwinIR-classical† (11.75M)':'SwinIR† [ICCVW 2021] (11.75M)',
 '"SwinIR-classical", 33.97':'"SwinIR [ICCVW 2021]", 33.97',
}.items(): src=src.replace(a,b)
ns={'__name__':'baseline_figure_update','__file__':str(SOURCE)}
exec(compile(src,str(SOURCE),'exec'),ns)
ns['make_fig3_official_ladder']()
ns['make_fig5_and_pd_zoom']()

def swap_images(package):
    count=0
    for part in package.iter_parts():
        if part.content_type.startswith('image/'):
            name=old.get(hashlib.sha256(part.blob).hexdigest())
            if name:
                part._blob=(figs/name).read_bytes()
                count+=1
    return count

prs=Presentation(str(BACK/'RealSR_真实超分_论文汇报.pptx'))
for slide in prs.slides:
    for shape in slide.shapes:
        if shape.has_table:
            for row in list(shape.table.rows)[1:]:
                cell=row.cells[0]
                for p in cell.text_frame.paragraphs:
                    for run in p.runs: run.text=annotate(run.text)
    if slide == prs.slides[7]:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.startswith('主结果 ·'):
                shape.text_frame.paragraphs[0].runs[0].text='CVPRW / ICCVW 表示 Workshops；年份按正式发表版本'
n=swap_images(prs.part.package)
prs.save(str(ROOT/'RealSR_真实超分_论文汇报.pptx'))

doc=Document(str(BACK/'RealSR_实验报告.docx'))
for table in doc.tables:
    for row in table.rows:
        for p in row.cells[0].paragraphs:
            for run in p.runs: run.text=annotate(run.text)
anchor=next(p for p in doc.paragraphs if p.text.startswith('5.3'))
p=anchor.insert_paragraph_before('基线发表信息：EDSR（CVPR Workshops 2017）、VDSR（CVPR 2016）、RCAN（ECCV 2018）、RDN（CVPR 2018）、SwinIR（ICCV Workshops 2021）、HAT（CVPR 2023）、SRFormer（ICCV 2023）。表中 CVPRW / ICCVW 表示 Workshops；年份为正式发表年份，模型后缀表示本文采用的配置。')
n2=swap_images(doc.part.package)
doc.save(str(ROOT/'RealSR_实验报告.docx'))
md=(BACK/'RealSR_实验报告.md').read_text(encoding='utf-8')
md='\n'.join(annotate(line) if line.startswith('|') else line for line in md.split('\n'))
(ROOT/'RealSR_实验报告.md').write_text(md,encoding='utf-8')
print(f'Updated seven baseline venues; replaced {n} PPT images and {n2} DOCX images.')
