import {chromium} from '@playwright/test';import {readFile,writeFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const out='test-results/captured-river';await mkdir(out,{recursive:true});const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:720,height:440}}),err=[],ext=[],records=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error')err.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith('http://127.0.0.1:'))ext.push(r.url())});
 const file=process.env.BUND_TEST_URL||pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;await p.goto(file+'?mapillaryRoute=1&extended=1&farSouth=1&nextSouth=1&capture=1',{timeout:240000});await p.waitForFunction(()=>window.__bundRoute?.nextSouth===true,undefined,{timeout:240000});
 for(const i of [8,43]){
  for(const v of [false,true]){
   await p.evaluate(async({i,v})=>{const r=window.__bundRoute;r.eye(true);r.select(i);r.direction(1,-.055,0);r.capturedRiver(v);await r.prepare();document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},{i,v});
   const f=out+'/station-'+i+'-'+(v?'captured':'old')+'.png';await p.screenshot({path:f,timeout:120000});records.push({i,captured:v,file:f});console.log(i,v);
  }
 }
 const held=JSON.parse(await readFile('data/reconstruction/mapillary-286-gaussian-split.json','utf8')).heldoutCameras.filter(q=>q.sector==='east'&&q.C[2]>103.6).slice(0,3);
 await p.setViewportSize({width:448,height:448});
 for(const q of held)for(const v of [false,true]){
  await p.evaluate(async({q,v})=>{const r=window.__bundRoute;r.eye(false);r.place(...q.C);r.direction(...q.directionWorld);r.camera.fov=88;r.camera.updateProjectionMatrix();r.capturedRiver(v);await r.prepare();r.render()},{q,v});
  const f=out+'/'+q.id+'-'+(v?'captured':'old')+'.png';await p.screenshot({path:f,timeout:120000});records.push({id:q.id,captured:v,file:f});console.log(q.id,v)
 }
 if(err.length||ext.length)throw Error(JSON.stringify({err,ext}));
 await writeFile(out+'/report.json',JSON.stringify({records,errors:err,externalRequests:ext,limits:'Observed source water appearance, approximate physical plane and nearest-source choice. Not dynamic water geometry or a measured reflection model.'},null,2)+'\n');
}finally{await browser.close()}
