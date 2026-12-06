"""Render the integrated manuscript JSON to editable Word, without changing data.

Requires python-docx. This script does not fit models, score blind inputs or
infer content from external services. Review the rendered document after edits.
"""
import argparse,json,re
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--content',type=Path,required=True)
p.add_argument('--docx',type=Path,required=True)
args=p.parse_args()
if args.docx.exists(): raise ValueError('Use a new output filename')
blocks=json.loads(args.content.read_text())
# Resolve group attribution from the notebook's opening roster, so names do not
# need a duplicate body cell or a hard-coded author list in this source module.
canonical=Path(__file__).resolve().parents[2]/'write_up/Milestone_7_Integrated_Defense.ipynb'
if canonical.is_file() and blocks and blocks[0].get('level')==0:
 first=''.join(json.loads(canonical.read_text())['cells'][0]['source'])
 roster=re.search(r'\*\*Group 5 members:\*\* ([^\n]+)',first)
 if roster and not (len(blocks)>1 and blocks[1].get('text','').startswith('Group 5 members')):
  blocks.insert(1,{'kind':'paragraph','text':'Group 5 members\n'+roster.group(1).replace('; ','\n')})
args.docx.parent.mkdir(parents=True,exist_ok=True)
doc=Document();sec=doc.sections[0];sec.top_margin=sec.bottom_margin=Inches(.72);sec.left_margin=sec.right_margin=Inches(.8)
for name in ['Normal','Title','Heading 1','Heading 2','Heading 3']:
 style=doc.styles[name];style.font.name='Calibri';style.font.color.rgb=RGBColor(0,0,0)
doc.styles['Normal'].font.size=Pt(10.5);doc.styles['Normal'].paragraph_format.space_after=Pt(5)
doc.styles['Normal'].paragraph_format.line_spacing=1.08
for name,size in [('Title',24),('Heading 1',15),('Heading 2',12)]:
 doc.styles[name].font.size=Pt(size);doc.styles[name].paragraph_format.keep_with_next=True
footer=sec.footer.paragraphs[0];footer.alignment=2;footer.add_run('Financial reporting risk  |  ')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
for b in blocks:
 if b['kind']=='heading':doc.add_paragraph(b['text'],'Title' if b['level']==0 else 'Heading '+str(b['level']))
 elif b['kind']=='paragraph':
  paragraph=doc.add_paragraph(b['text'])
  # Keep a reference together and use compact spacing to avoid a two-line last page.
  if b['text'].startswith(tuple('['+str(i)+'] ' for i in range(1,10))):
   paragraph.paragraph_format.keep_together=True
   paragraph.paragraph_format.space_after=Pt(3)
   for run in paragraph.runs:run.font.size=Pt(9.5)
 else:
  table=doc.add_table(rows=1,cols=len(b['headers']));table.autofit=False
  for i,v in enumerate(b['headers']):table.rows[0].cells[i].text=v
  for row in b['rows']:
   cells=table.add_row().cells
   for i,v in enumerate(row):cells[i].text=v
  repeat=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(repeat)
  for ri,row in enumerate(table.rows):
   # Keep a feature label and its explanation on the same page.
   no_split=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(no_split)
   for ci,cell in enumerate(row.cells):
    if b['widths']:cell.width=Inches(b['widths'][ci])
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    tcPr=cell._tc.get_or_add_tcPr();shd=OxmlElement('w:shd');shd.set(qn('w:fill'),'173B56' if ri==0 else ('F2F5F7' if ri%2==0 else 'FFFFFF'));tcPr.append(shd)
    borders=OxmlElement('w:tcBorders')
    for edge in ['top','left','bottom','right']:
     e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    tcPr.append(borders);marg=OxmlElement('w:tcMar')
    for side in ['top','left','bottom','right']:
     e=OxmlElement('w:'+side);e.set(qn('w:w'),'85');e.set(qn('w:type'),'dxa');marg.append(e)
    tcPr.append(marg)
    for para in cell.paragraphs:
     para.paragraph_format.space_after=Pt(3);para.paragraph_format.space_before=Pt(2)
     for run in para.runs:run.font.size=Pt(9);run.bold=ri==0;run.font.color.rgb=RGBColor(255,255,255) if ri==0 else RGBColor(0,0,0)
  # Keep the small frozen-configuration table together with its heading, so
  # the final environment row cannot become an isolated continuation page.
  if b['headers'] == ['Component', 'Primary frozen configuration']:
   for row in table.rows[:-1]:
    for cell in row.cells:
     for para in cell.paragraphs:para.paragraph_format.keep_with_next=True
  doc.add_paragraph()
doc.core_properties.title='Financial reporting risk screening';doc.core_properties.author='Group 5'
# Remove inherited decorative paragraph borders, including the default title rule.
for style in doc.styles:
 for element in list(style.element.iter(qn('w:pBdr'))):
  element.getparent().remove(element)
doc.save(args.docx)
print('Built the integrated Word manuscript from the supplied notebook-derived content.')
