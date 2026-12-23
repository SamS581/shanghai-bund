import {chromium} from '@playwright/test';import {mkdir,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const out='test-results/mapillary-pilot-motion',width=768,height=480,dir=[.03,-.65,-1];await mkdir(out,{recursive:true});
try{const p=await b.newPage({viewport:{width,height}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error')errors.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&mapillaryPilot=1',{timeout:180000});await p.waitForFunction(()=>!!window.__bundPilot,undefined,{timeout:180000});
 const samples=[];
 for(let i=0;i<7;i++){
  const z=-37-i*1.0,x=4.6;const C=await p.evaluate(({x,z})=>{const v=window.__bundPilot;const q=v.clampWalk(x,z);return[q.x,q.y,q.z]},{x,z});samples.push({C,dir,width,height,fov:68});
  for(const mode of ['raw','coherent']){await p.evaluate(({C,dir,mode})=>{const v=window.__bundPilot;v.eye(true);v.place(...C);v.direction(...dir);v.coherent(mode==='coherent');v.diagnostic(false);v.nearest(false);v.measured(false);v.panorama(false);document.body.classList.add('reference');v.render()},{C,dir,mode});await p.screenshot({path:`${out}/${mode}-${i}.png`,timeout:120000})}console.log('motion step',i,C)
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));await writeFile(out+'/positions.json',JSON.stringify({samples,errors,externalRequests:ext},null,2));console.log('14 translated views passed');
}finally{await b.close()}
