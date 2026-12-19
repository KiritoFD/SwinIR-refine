from pathlib import Path

from pptx import Presentation
from pptx.oxml.ns import qn
import win32com.client


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "RealSR_真实超分_论文汇报_原稿.pptx"
OUTPUT = ROOT.parent.parent / "RealSR_真实超分_论文汇报_精修版.pptx"
RENDER_DIR = ROOT / "rendered"

presentation = Presentation(SOURCE)

# Use Windows fonts with compatible Latin and Chinese glyph coverage.
for slide in presentation.slides:
    for element in slide._element.iter():
        if element.tag in (qn("a:latin"), qn("a:ea"), qn("a:cs")):
            element.set("typeface", "Microsoft YaHei" if element.tag == qn("a:ea") else "Arial")
            element.attrib.pop("charset", None)
            element.attrib.pop("pitchFamily", None)

presentation.save(OUTPUT)

RENDER_DIR.mkdir(exist_ok=True)
powerpoint = win32com.client.Dispatch("PowerPoint.Application")
deck = powerpoint.Presentations.Open(str(OUTPUT), ReadOnly=True, Untitled=False, WithWindow=False)
deck.Export(str(RENDER_DIR), "PNG", 1600, 900)
deck.Close()
print(f"Saved {OUTPUT} ({len(presentation.slides)} slides); rendered to {RENDER_DIR}")
