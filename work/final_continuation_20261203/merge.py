from pathlib import Path
import json,copy,zipfile,xml.etree.ElementTree as E
P=Path.cwd();W=P/'work/final_continuation_20261203';ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
for k,v in ns.items():E.register_namespace(k,v)
with zipfile.ZipFile(W/'before/Final_Presentation.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(W/'edited.pptx') as z:edited={n:z.read(n) for n in z.namelist()}
for path,shape_name in [('ppt/slides/slide7.xml','Explanation'),('ppt/notesSlides/notesSlide7.xml',None)]:
 r=E.fromstring(parts[path]);e=E.fromstring(edited[path])
 def find(x):
  if shape_name:return next(s for s in x.findall('.//p:sp',ns) if s.find('.//p:cNvPr',ns).get('name')==shape_name)
  return next(s for s in x.findall('.//p:sp',ns) if s.find('.//p:ph',ns) is not None and s.find('.//p:ph',ns).get('type')=='body')
 t=find(r);t.remove(t.find('p:txBody',ns));t.append(copy.deepcopy(find(e).find('p:txBody',ns)));parts[path]=E.tostring(r,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(P/'write_up/Final_Presentation.pptx','w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
r=E.fromstring(parts['ppt/slides/slide7.xml']);sp=next(s for s in r.findall('.//p:sp',ns) if s.find('.//p:cNvPr',ns).get('name')=='Explanation');text=' '.join(t.text or '' for t in sp.findall('.//a:t',ns))
p=P/'write_up/Milestone_7_Integrated_Defense.ipynb';n=json.loads(p.read_text())
for c in n['cells']:
 s=''.join(c['source'])
 if s.startswith('## Presentation narrative: all '):
  lines=s.splitlines();lines=[('| 7 | Two models share the same fitting rules | '+text+' |') if x.startswith('| 7 |') else x for x in lines];c['source']=('\n'.join(lines)+'\n').splitlines(True)
p.write_text(json.dumps(n,indent=2,ensure_ascii=False)+'\n')
