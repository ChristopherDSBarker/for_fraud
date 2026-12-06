import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('write_up/Final_Presentation.pptx'));
await fs.writeFile('work/package_refresh_20261203/inspect.ndjson',(await p.inspect({kind:'slide,textbox,table,layout',maxChars:150000})).ndjson);
for(const n of [1,4,24,25,26]){let s=p.slides.items[n-1];await fs.writeFile(`work/package_refresh_20261203/before-${n}.png`,new Uint8Array(await(await s.export({format:'png',scale:1})).arrayBuffer()));}
console.log('slides',p.slides.items.length,p.slides.items[23].size);console.log(p.slides.items[23].shapes.items.map(x=>({id:x.id,name:x.name,text:x.text.toString(),position:x.position,style:x.text.style}))); 
