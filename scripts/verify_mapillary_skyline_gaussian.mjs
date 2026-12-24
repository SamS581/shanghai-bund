import {chromium} from '@playwright/test';import {mkdir,readFile,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const split=JSON.parse(await readFile('data/reconstruction/mapillary-skyline-gaussian-split.json','utf8')),meta=JSON.parse(await readFile('data/reconstruction/mapillary-skyline-gaussian-browser.json','utf8')),out='test-results/skyline-gaussian';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:640,height:640},deviceScaleFactor:1}),err=[],ext=[],records=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error'){err.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;await p.goto(url+'?mapillaryRoute=1&capture=1',{timeout:180000});await p.waitForFunction(()=>window.__bundRoute?.skylineCount===65000,undefined,{timeout:180000});
 const ids=await p.evaluate(()=>window.__bundRoute.stats().trainIds);if(split.heldoutCameras.some(q=>ids.includes(q.id))||ids.length!==23)throw Error('Training split changed');
 for(const q of split.heldoutCameras){
  await p.evaluate(q=>{const r=window.__bundRoute;r.eye(false);r.place(...q.C);r.direction(...q.directionWorld);r.camera.fov=72;r.camera.updateProjectionMatrix();r.skylineOnly(true);document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},q);
  const file=out+'/held-'+q.id+'-optimized.png';await p.screenshot({path:file,timeout:120000});records.push({id:q.id,file});console.log('heldout',q.id)
 }
 await p.setViewportSize({width:880,height:540});
 for(const i of [0,10,22]){
  for(const on of [false,true]){
   await p.evaluate(async({i,on})=>{const r=window.__bundRoute;r.eye(true);r.select(i);const q=r.clampWalk(r.camera.position.x+1.1,r.camera.position.z-.5);r.place(q.x,q.y,q.z);r.direction(1,.055,0);r.camera.fov=68;r.camera.updateProjectionMatrix();r.skylineOnly(false);r.skyline(on);await r.prepare();r.render()},{i,on});
   const file=out+'/route-'+i+'-'+(on?'trained':'fallback')+'.png';await p.screenshot({path:file,timeout:120000});records.push({i,on,file});console.log('route',i,on)
  }
 }
 const stats=await p.evaluate(()=>window.__bundRoute.stats());if(stats.resident>6||stats.error||err.length||ext.length)throw Error(JSON.stringify({stats,err,ext}));
 await writeFile(out+'/report.json',JSON.stringify({skylineGaussians:meta.model.count,heldout:6,routeComparisons:6,records,stats,errors:err,externalRequests:ext},null,2)+'\n');console.log('Six withheld and six integrated skyline renders passed')
}finally{await b.close()}
