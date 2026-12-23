import {chromium} from '@playwright/test';
import {mkdir} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {shoreline} from '../src/geography.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:1000,height:640}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const mode of ['local','connected']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off&elevation='+(mode==='local'?'1':'connected'));
  await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.elevationStats());
  if(stats.connected!==(mode==='connected'))throw Error(JSON.stringify(stats));
  for(const [id,z] of [['central',35],['southern',171],['southend',274]]){
   const x=shoreline(z)[0]-6;
   await p.evaluate(({x,z})=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(x,1.68+elevationAt(x,z),z);camera.up.set(0,1,0);camera.lookAt(x-32,9,z-45);camera.fov=64;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{x,z});
   await p.screenshot({path:'test-results/connected-'+mode+'-'+id+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six offline connected waterfront views passed.');
}finally{await browser.close()}
