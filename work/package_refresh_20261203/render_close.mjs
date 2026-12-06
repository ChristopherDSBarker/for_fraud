import fs from 'node:fs/promises';import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('write_up/Final_Presentation.pptx'));await fs.writeFile('work/package_refresh_20261203/slides/slide-28.png',new Uint8Array(await(await p.slides.items[27].export({format:'png',scale:1})).arrayBuffer()));
