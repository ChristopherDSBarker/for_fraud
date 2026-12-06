"""Merge Artifact Tool edits while preserving unrelated PowerPoint ZIP parts.

No chart, model or prediction is rebuilt. The two new slides contain only native
text/table objects, so they can reuse the original deck's layout and notes master.
"""
from pathlib import Path
import zipfile,xml.etree.ElementTree as E,json,copy,re
import nbformat
P=Path(__file__).resolve().parents[2];W=P/'work/package_refresh_20261203'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
for prefix,url in ns.items():E.register_namespace(prefix,url)
R='http://schemas.openxmlformats.org/package/2006/relationships';C='http://schemas.openxmlformats.org/package/2006/content-types'
def xml(x):return E.tostring(x,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(P/'archive/before_package_refresh_20261203/write_up/Final_Presentation.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(W/'artifact-edited.pptx') as z:edited={n:z.read(n) for n in z.namelist()}
changes=json.loads((W/'text_changes.json').read_text())
for slide in {x['slide'] for x in changes}:
 name=f'ppt/slides/slide{slide}.xml';r=E.fromstring(parts[name]);e=E.fromstring(edited[name])
 for change in (x for x in changes if x['slide']==slide):
  def find(root):return next(s for s in root.findall('.//p:sp',ns) if s.find('.//p:cNvPr',ns).get('name')==change['name'])
  target=find(r);new=find(e);old=target.find('p:txBody',ns);target.remove(old);target.append(copy.deepcopy(new.find('p:txBody',ns)))
 parts[name]=xml(r)
# Page labels are the only edits on unaffected slides.
for i in range(1,27):
 name=f'ppt/slides/slide{i}.xml';r=E.fromstring(parts[name]);changed=False
 for t in r.findall('.//a:t',ns):
  if t.text and re.fullmatch(r'\d+ / 26',t.text):t.text=f'{28 if i==26 else i} / 28';changed=True
 if changed:parts[name]=xml(r)
for i in [27,28]:
 name=f'ppt/slides/slide{i}.xml';parts[name]=edited[name]
 # Reuse an existing local layout, with a fresh notes part for this slide.
 rel=E.fromstring(parts['ppt/slides/_rels/slide24.xml.rels'])
 for x in list(rel):
  if x.get('Type','').endswith('/notesSlide'):x.set('Target',f'../notesSlides/notesSlide{i}.xml')
  elif not x.get('Type','').endswith('/slideLayout'):rel.remove(x)
 parts[f'ppt/slides/_rels/slide{i}.xml.rels']=xml(rel)
 # Copy body paragraphs from Artifact Tool notes into the original notes shell.
 notes=E.fromstring(parts['ppt/notesSlides/notesSlide26.xml']);source=E.fromstring(edited[f'ppt/notesSlides/notesSlide{i}.xml'])
 target=next(x for x in notes.findall('.//p:sp',ns) if x.find('.//p:ph',ns) is not None and x.find('.//p:ph',ns).get('type')=='body')
 origin=next(x for x in source.findall('.//p:sp',ns) if x.find('.//p:ph',ns) is not None and x.find('.//p:ph',ns).get('type')=='body')
 target.remove(target.find('p:txBody',ns));target.append(copy.deepcopy(origin.find('p:txBody',ns)))
 parts[f'ppt/notesSlides/notesSlide{i}.xml']=xml(notes)
 rel=E.fromstring(parts['ppt/notesSlides/_rels/notesSlide26.xml.rels'])
 for x in rel:
  if x.get('Type','').endswith('/slide'):x.set('Target',f'../slides/slide{i}.xml')
 parts[f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels']=xml(rel)
# Insert the December 3 exhibits before the existing defense close.
r=E.fromstring(parts['ppt/presentation.xml']);rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);ids=r.find('p:sldIdLst',ns);maxid=max(int(x.get('id')) for x in ids);used={x.get('Id') for x in rels}
for offset,i in enumerate([27,28]):
 rid=f'rIdDecember3_{i}';assert rid not in used
 E.SubElement(rels,'{'+R+'}Relationship',{'Id':rid,'Type':ns['r']+'/slide','Target':f'slides/slide{i}.xml'})
 node=E.Element('{'+ns['p']+'}sldId',{'id':str(maxid+offset+1),'{'+ns['r']+'}id':rid});ids.insert(25+offset,node)
parts['ppt/presentation.xml']=xml(r);parts['ppt/_rels/presentation.xml.rels']=xml(rels)
r=E.fromstring(parts['[Content_Types].xml'])
for i in [27,28]:
 for path,typ in [(f'/ppt/slides/slide{i}.xml','slide'),(f'/ppt/notesSlides/notesSlide{i}.xml','notesSlide')]:E.SubElement(r,'{'+C+'}Override',{'PartName':path,'ContentType':f'application/vnd.openxmlformats-officedocument.presentationml.{typ}+xml'})
E.register_namespace('',C)
parts['[Content_Types].xml']=xml(r)
r=E.fromstring(parts['docProps/app.xml']);ep='{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}'
for key in ['Slides','Notes']:r.find(ep+key).text='28'
parts['docProps/app.xml']=xml(r)
with zipfile.ZipFile(W/'merged.pptx','w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
# Keep the canonical notebook slide narrative synchronized with actual ordering.
book=nbformat.read(P/'write_up/Milestone_7_Integrated_Defense.ipynb',4)
rows=[]
for number,i in enumerate(list(range(1,26))+[27,28,26],1):
 r=E.fromstring(parts[f'ppt/slides/slide{i}.xml']);shapes=r.findall('.//p:sp',ns)
 def text(name):
  s=next((x for x in shapes if x.find('.//p:cNvPr',ns).get('name')==name),None)
  return '' if s is None else ' '.join(x.text or '' for x in s.findall('.//a:t',ns))
 rows.append(f"| {number} | {text('Title')} | {'Overview' if number==1 else 1 if number<7 else 2 if number<14 else 3 if number<22 else 4} | {text('Explanation') or text('Subtitle')} |")
for c in book.cells:
 if c.source.startswith('## Presentation narrative: all '):c.source='## Presentation narrative: all 28 slides\n\nThe four content segments retain their original sequence. Slides 24–25 report December 1, slides 26–27 report December 3 and slide 28 closes the shared defense. Editable numerical tables and native speaker notes carry the detailed evidence. Speaker roles remain unassigned.\n\n| # | Slide | Segment | Visible explanation |\n| --- | --- | --- | --- |\n'+'\n'.join(rows)+'\n'
nbformat.write(book,P/'write_up/Milestone_7_Integrated_Defense.ipynb')
print('Merged 28 slides with unchanged unrelated objects and synchronized M7 outline.')
