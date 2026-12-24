import {readFile,writeFile,readdir} from 'node:fs/promises';
import {resolve} from 'node:path';
import {filterVertexPLY} from './bund-progress/src/plyMask.js';
const dir=resolve('near-historic-clip'),r=JSON.parse(await readFile(resolve(dir,'report.json'),'utf8'));
for(const q of r.rows){const p=await readFile(resolve(dir,q.id+'.ply')),m=await readFile(resolve(dir,q.maskFile));const out=filterVertexPLY(p,m,q.points);await writeFile(resolve(dir,q.id+'-runtime-filter.ply'),out);console.log(q.id,p.length,m.length,out.length,q.points)}
