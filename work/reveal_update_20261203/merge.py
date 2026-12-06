from pathlib import Path
import zipfile,json,copy,posixpath,re,xml.etree.ElementTree as E
P=Path.cwd();W=P/'work/reveal_update_20261203';ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
for k,v in ns.items():E.register_namespace(k,v)
def xml(r):return E.tostring(r,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(P/'write_up/Final_Presentation.pptx') as z:parts={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(W/'edited.pptx') as z:edited={n:z.read(n) for n in z.namelist()}
rels={x.get('Id'):x.get('Target') for x in E.fromstring(parts['ppt/_rels/presentation.xml.rels'])};order=[posixpath.normpath(rels[x.get('{'+ns['r']+'}id')].lstrip('/') if rels[x.get('{'+ns['r']+'}id')].startswith('/') else 'ppt/'+rels[x.get('{'+ns['r']+'}id')]) for x in E.fromstring(parts['ppt/presentation.xml']).find('p:sldIdLst',ns)]
a=json.loads((W/'deck_changes.json').read_text())
for c in a['changes']:
 path=order[c['slide']-1];r=E.fromstring(parts[path]);e=E.fromstring(edited[f"ppt/slides/slide{c['slide']}.xml"])
 def find(x):return next(s for s in x.findall('.//p:sp',ns) if s.find('.//p:cNvPr',ns).get('name')==c['name'])
 t=find(r);t.remove(t.find('p:txBody',ns));t.append(copy.deepcopy(find(e).find('p:txBody',ns)));parts[path]=xml(r)
for key in json.loads((W/'table_edits.json').read_text()):
 i=int(key);path=order[i-1];r=E.fromstring(parts[path]);e=E.fromstring(edited[f'ppt/slides/slide{i}.xml']);tree=r.find('p:cSld/p:spTree',ns)
 old=tree.find('p:graphicFrame',ns);new=e.find('p:cSld/p:spTree/p:graphicFrame',ns);tree.remove(old);tree.append(copy.deepcopy(new));parts[path]=xml(r)
for key in a['notes']:

 i=int(key);path=order[i-1];rn=posixpath.dirname(path)+'/_rels/'+posixpath.basename(path)+'.rels';rel=next(x for x in E.fromstring(parts[rn]) if x.get('Type','').endswith('/notesSlide'));np=posixpath.normpath(rel.get('Target').lstrip('/') if rel.get('Target').startswith('/') else posixpath.dirname(path)+'/'+rel.get('Target'));r=E.fromstring(parts[np]);e=E.fromstring(edited[f'ppt/notesSlides/notesSlide{i}.xml'])
 def body(x):return next(s for s in x.findall('.//p:sp',ns) if s.find('.//p:ph',ns) is not None and s.find('.//p:ph',ns).get('type')=='body')
 t=body(r);t.remove(t.find('p:txBody',ns));t.append(copy.deepcopy(body(e).find('p:txBody',ns)));parts[np]=xml(r)
with zipfile.ZipFile(P/'write_up/Final_Presentation.pptx','w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
# Synchronize the native notes and visible-slide index in canonical notebook.
p=P/'write_up/Milestone_7_Integrated_Defense.ipynb';n=json.loads(p.read_text());rows=[]
for i,path in enumerate(order,1):
 r=E.fromstring(parts[path]);texts={s.find('.//p:cNvPr',ns).get('name'):' '.join(t.text or '' for t in s.findall('.//a:t',ns)) for s in r.findall('.//p:sp',ns)};rows.append(f"| {i} | {texts.get('Title','')} | {texts.get('Explanation','')} |")
for c in n['cells']:
 s=''.join(c['source'])
 if s.startswith('## Presentation narrative: all '):s='## Presentation narrative: all 28 slides\n\nThe existing deck retains its complete evidence. Use the proposed Day 23 twelve-slide route for a twelve-minute talk; the remaining slides support questions. The aggregate reveal and later diversified experiment are distinguished from frozen-pair results.\n\n| # | Slide | Visible explanation |\n| --- | --- | --- |\n'+'\n'.join(rows)
 if s.startswith('## Defense preparation: complete speaking script'):
  for key,text in a['notes'].items():
   i=int(key);title=next(x['text'] for x in a['changes'] if x['slide']==i and x['name']=='Title') if any(x['slide']==i and x['name']=='Title' for x in a['changes']) else 'Concluding judgment'
   s=re.sub(r'### Slide '+str(i)+r':.*?(?=\n### Slide |\n## |\Z)','### Slide '+str(i)+': '+title+'\n\n'+text+'\n',s,flags=re.S)
 c['source']=s.splitlines(True)
# Correct the opening blanket statement and label the unaltered status snapshot.
for c in n['cells']:
 s=''.join(c['source']).replace('so final blind evaluation is explicitly outstanding after reveal.','so the frozen-pair comparison and individual blind errors remain unverified. P5_10 has a genuine aggregate leaderboard reveal, detailed below.')
 c['source']=s.splitlines(True)
p.write_text(json.dumps(n,indent=2,ensure_ascii=False)+'\n')
print('Merged scoped text/notes while retaining unrelated native tables, charts and images')
