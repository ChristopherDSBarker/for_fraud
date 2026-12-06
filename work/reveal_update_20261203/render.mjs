import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('write_up/Final_Presentation.pptx'));await fs.mkdir('work/reveal_update_20261203/slides',{recursive:true});
for(let i=0;i<p.slides.items.length;i++)await fs.writeFile(`work/reveal_update_20261203/slides/slide-${i+1}.png`,new Uint8Array(await(await p.slides.items[i].export({format:'png',scale:1})).arrayBuffer()));
console.log('Rendered',p.slides.items.length,'slides');
