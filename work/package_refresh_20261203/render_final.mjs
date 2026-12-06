import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const out='work/package_refresh_20261203/slides';await fs.mkdir(out,{recursive:true});
const p=await PresentationFile.importPptx(await FileBlob.load('work/package_refresh_20261203/final/Final_Presentation.pptx'));
for(let i=0;i<p.slides.items.length;i++){await fs.writeFile(`${out}/slide-${i+1}.png`,new Uint8Array(await(await p.slides.items[i].export({format:'png',scale:1})).arrayBuffer()));}
console.log('Rendered all',p.slides.items.length,'final slides.');
