import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';import {flowerLimits} from '../src/flowerWalk.js';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:600}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const n of ['off','on']){
  await p.goto(url+'?capture=1&freeCapture=1&flowerClose=1&quality=low&crowd=off&kartaRelief='+n);
  await p.waitForFunction(()=>window.__bund?.flowerStats()?.measuredInliers===2309,undefined,{timeout:180000});
  const s=await p.evaluate(()=>window.__bund.flowerStats());if(s.reliefCells!==(n==='on'?365:0))throw Error(JSON.stringify(s));
  const z=168,x=flowerLimits(z).maxX-1.2;
  await p.evaluate(({x,z})=>{const {camera,step}=window.__bund;camera.position.set(x,1.68,z);camera.lookAt(x+4,2.4,z+3);camera.fov=68;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{x,z});
  await p.screenshot({path:'test-results/karta-relief-'+n+'.png',timeout:120000});console.log(n,s);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Two close translated relief comparisons passed without external requests.');
}finally{await b.close()}
