import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';import {shoreline} from '../src/geography.js';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:590}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const n of ['off','on']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&weather=night&quality=low&crowd=off&panoramaNight='+n);
  await p.waitForFunction(()=>window.__bund?.centralNightStats,undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.centralNightStats());console.log(n,stats);if(stats.count!==(n==='on'?6:3)||stats.panorama.length!==(n==='on'?3:0))throw Error(JSON.stringify(stats));
  for(const v of [{key:'south',z:45,tx:-57,tz:65,y:17},{key:'center',z:-13,tx:-65,tz:5,y:12},{key:'palace',z:-115,tx:-83,tz:-110,y:17}]){
   await p.evaluate(v=>{const {camera,step}=window.__bund;camera.position.set(v.x,1.68,v.z);camera.lookAt(v.tx,v.y,v.tz);camera.fov=49;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{...v,x:shoreline(v.z)[0]-10});
   await p.screenshot({path:'test-results/pano-night-'+n+'-'+v.key+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six offline night comparisons passed.');
}finally{await b.close()}
