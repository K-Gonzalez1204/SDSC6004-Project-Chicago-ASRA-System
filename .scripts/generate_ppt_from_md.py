import re
from pptx import Presentation
from pptx.util import Pt, Inches
from pathlib import Path

md_path = Path(r"d:\personal\Lectures of Chen\CityU-DG\2025 semA\SDSC6004 Data Analytics for Smart Cities\project\Module_C_PPT_Script.md")
prs = Presentation()
# use blank slide layout for clean control
blank_slide_layout = prs.slide_layouts[6]

text_style = {
    'title_font': 'Arial',
    'title_size': Pt(36),
    'body_font': 'Arial',
    'body_size': Pt(18)
}

content = md_path.read_text(encoding='utf-8')
# find sections starting with '## Slide'
sections = re.split(r"\n## ", content)
# first chunk is header, ignore
for sec in sections[1:]:
    # get heading line
    lines = sec.strip().splitlines()
    heading = lines[0].strip()
    body = '\n'.join(lines[1:]).strip()
    title = heading
    slide = prs.slides.add_slide(blank_slide_layout)
    # Title textbox
    left = Inches(0.5)
    top = Inches(0.3)
    width = Inches(9)
    height = Inches(1)
    title_box = slide.shapes.add_textbox(left, top, width, height)
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = text_style['title_font']
    p.font.size = text_style['title_size']
    p.font.bold = True
    # Body textbox
    left = Inches(0.5)
    top = Inches(1.6)
    width = Inches(9)
    height = Inches(5)
    body_box = slide.shapes.add_textbox(left, top, width, height)
    btf = body_box.text_frame
    # split by double newlines for paragraphs
    paras = [p for p in re.split(r"\n\n+", body) if p.strip()]
    for i, para in enumerate(paras):
        if i>0:
            btf.add_paragraph()
        p = btf.paragraphs[i]
        # simplify markdown (remove images references and speaker notes)
        p.text = re.sub(r"\*\*|`|\|.*\||^>.*$","", para)
        p.font.name = text_style['body_font']
        p.font.size = text_style['body_size']

out_path = Path(r"d:\personal\Lectures of Chen\CityU-DG\2025 semA\SDSC6004 Data Analytics for Smart Cities\project\report\Module_C_from_script.pptx")
prs.save(str(out_path))
print("Saved:", out_path)
