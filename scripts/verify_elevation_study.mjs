import {chromium} from '@playwright/test';
import {mkdir} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {shoreline} from '../src/geography.js';
import {waterfrontX} from '../src/waterfrontElevation.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:1000,height:640}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['flat','raised','night']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off'+(mode==='flat'?'':mode==='night'?'&elevation=1&weather=night':'&elevation=1'));
  await p.waitForFunction(()=>!!window.__bund?.realismStats(),undefined,{timeout:180000});
  const stats=await p.evaluate(()=>({study:window.__bund.elevationStats(),camera:window.__bund.camera.position.toArray()}));console.log(mode,stats);
  if(mode==='flat'?stats.study:stats.study?.peak!==3.4)throw Error(JSON.stringify(stats));
  for(const v of [{id:'west',x:shoreline(-148)[0]-7,z:-148,look:[-70,5,-150]},{id:'side',x:waterfrontX(.19,-148),z:-148,look:[shoreline(-156)[0]-2,4,-174]},{id:'river',x:shoreline(-148)[0]+42,z:-148,y:6,look:[-30,5,-170]}]){
   await p.evaluate(v=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(v.x,v.y??1.68+elevationAt(v.x,v.z),v.z);camera.up.set(0,1,0);camera.lookAt(...v.look);camera.fov=65;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},v);
   await p.screenshot({path:'test-results/elevation-'+mode+'-'+v.id+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Nine offline elevation views passed.');
}finally{await browser.close()}
