import {chromium} from '@playwright/test';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';import path from 'node:path';
const split=JSON.parse(await readFile('data/reconstruction/mapillary-286-gaussian-split.json','utf8')),meta=JSON.parse(await readFile('data/reconstruction/mapillary-286-gaussian-browser.json','utf8'));
const out='test-results/286-gaussian';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:meta.trainingResolution,height:meta.trainingResolution},deviceScaleFactor:1}),err=[],ext=[],records=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error'){err.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith('http://127.0.0.1:'))ext.push(r.url())});
 const url=process.env.BUND_TEST_URL||pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;await p.goto(url+'?mapillaryRoute=1&extended=1&farSouth=1&nextSouth=1&capture=1',{timeout:180000});await p.waitForFunction(count=>window.__bundRoute?.foregroundCount===count,meta.model.count,{timeout:180000});
 const ids=await p.evaluate(()=>window.__bundRoute.stats().trainIds);if(split.heldoutCameras.some(q=>ids.includes(q.photoId))||ids.length!==84)throw Error('Training split changed');
 // One entire withheld source per group, plus the 3 northern holdouts, at
 // the actual calibrated camera height; compare with training-renderer output.
 const chosen=split.heldoutCameras.filter(q=>q.sector!=='east'&&q.C[2]>103.63).slice(0,6);
 for(const q of chosen){
  await p.evaluate(q=>{const r=window.__bundRoute;r.eye(false);r.place(...q.C);r.direction(...q.directionWorld);r.camera.fov=88;r.camera.updateProjectionMatrix();r.foregroundOnly(true);document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},q);
  const file=out+'/held-'+q.id+'-optimized.png';await p.screenshot({path:file,timeout:120000});records.push({id:q.id,file});console.log('heldout',q.id);
 }
 await p.setViewportSize({width:880,height:540});
 for(const [i,dir] of [[3,[-1,-.055,.04]],[9,[0,-.055,-1]],[20,[-1,-.055,.04]]]){
  for(const on of [false,true]){
   await p.evaluate(async({i,on,dir})=>{const r=window.__bundRoute;r.eye(true);r.select(i);const q=r.clampWalk(r.camera.position.x+1.1,r.camera.position.z-.5);r.place(q.x,q.y,q.z);r.direction(...dir);r.camera.fov=68;r.camera.updateProjectionMatrix();r.foregroundOnly(false);r.foreground(on);await r.prepare();r.render()},{i,on,dir});
   const file=out+'/route-'+i+'-'+(on?'trained':'fallback')+'.png';await p.screenshot({path:file,timeout:120000});records.push({i,on,file});console.log('route',i,on);
  }
 }
 const stats=await p.evaluate(()=>window.__bundRoute.stats());if(stats.resident>6||stats.error||err.length||ext.length)throw Error(JSON.stringify({stats,err,ext}));
 await writeFile(out+'/report.json',JSON.stringify({foregroundGaussians:meta.model.count,heldout:chosen.length,routeComparisons:6,records,stats,errors:err,externalRequests:ext},null,2)+'\n');console.log('Withheld and integrated foreground renders passed');
}finally{await b.close()}
