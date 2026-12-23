import {chromium} from '@playwright/test';
import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:560}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const n of ['day','night']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&elevation=1&plaza=1&quality=low&crowd=off'+(n==='night'?'&weather=night':''));
  await p.waitForFunction(()=>window.__bund?.elevationStats()?.photographicWall,undefined,{timeout:180000});
  const s=await p.evaluate(()=>{const {camera,step,elevationStats}=window.__bund;camera.position.set(57,5.5,-148);camera.lookAt(-30,4,-170);camera.fov=60;camera.updateProjectionMatrix();document.body.classList.add('reference');step();return elevationStats()});
  if(s.copingSegments!==80||s.riverY!==-.95)throw Error(JSON.stringify(s));
  await p.screenshot({path:'test-results/seawall-'+n+'.png',timeout:120000});console.log(n,s);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Two offline seawall views passed.');
}finally{await b.close()}
