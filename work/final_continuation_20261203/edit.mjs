import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const dir='work/final_continuation_20261203',p=await PresentationFile.importPptx(await FileBlob.load(dir+'/before/Final_Presentation.pptx'));
const s=p.slides.items[6],x=s.shapes.items.find(x=>x.name==='Explanation');
x.text='The comparison uses an additive logistic baseline and a flexible forest. Both use the same four inputs and learn clipping, imputation, missingness flags and scaling within company-separated folds. Average precision selects among ten logistic and twelve forest settings. Out-of-fold training predictions select the original F1 cutoffs. Missing prior years and zero prior-year denominators stay missing. No raw zero filling occurs. Model imputation reuses training medians.';
s.speakerNotes.text=JSON.parse(await fs.readFile(dir+'/slide7_notes.json','utf8')).notes;
await(await PresentationFile.exportPptx(p)).save(dir+'/edited.pptx');
await fs.writeFile(dir+'/slide7.png',new Uint8Array(await(await s.export({format:'png',scale:1})).arrayBuffer()));
