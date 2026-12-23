import {chromium} from '@playwright/test';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const quick=process.argv.includes('--quick'),out='test-results/mapillary-pilot',w=896,h=560;
await mkdir(out,{recursive:true});const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const split=JSON.parse(await readFile('data/reconstruction/mapillary-pilot-split.json','utf8')),held=split.poses.filter(p=>p.role==='holdout'),train=split.poses.filter(p=>p.role==='train');
const errors=[],ext=[],records=[];const p=await b.newPage({viewport:{width:w,height:h},deviceScaleFactor:1});p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
try{
 await p.goto(url+'?capture=1&mapillaryPilot=1',{timeout:180000});await p.waitForFunction(()=>!!window.__bundPilot,undefined,{timeout:180000});
 const stats=await p.evaluate(()=>({trainIds:window.__bundPilot.trainIds,stats:window.__bundPilot.stats,groundStats:window.__bundPilot.groundStats,coherenceStats:window.__bundPilot.coherenceStats,anchors:window.__bundPilot.anchors.map(p=>p.toArray())}));console.log('stats',JSON.stringify(stats));
 if(stats.trainIds.length!==10||held.some(h=>stats.trainIds.includes(h.id)))throw Error('Invalid held-out split');
 if(!stats.stats.every(x=>x.observedTriangles>500))throw Error('Measured meshes missing');
 const navigation=await p.evaluate(()=>{const v=window.__bundPilot;let z=v.anchors[0].z,checks=0;for(let i=0;i<560;i++){z-=.08;const q=v.clampWalk(100,z);if(Math.abs(q.y-v.groundY(q.x,q.z)-1.68)>1e-6)throw Error('Ground height mismatch');if(q.z<v.anchors.at(-1).z-1e-6||q.z>v.anchors[0].z+1e-6)throw Error('Route boundary');checks++}return {checks,spanM:v.anchors[0].z-v.anchors.at(-1).z}});
 const dirs={east:[1,-.10,0],west:[-1,-.10,0],north:[.03,-.30,-1]};
 for(const q of quick?[held[1]]:held)for(const [name,dir] of Object.entries(dirs)){
  for(const variant of quick?['coherent','diagnostic']:['coherent','raw','nearest','panorama','diagnostic']){
   const filename=`${out}/held-${q.id}-${name}-${variant}.png`;
   await p.evaluate(({C,dir,variant})=>{const v=window.__bundPilot;document.body.classList.add('reference');v.eye(false);v.place(...C);v.direction(...dir);v.measured(false);v.coherent(variant!=='raw'&&variant!=='panorama');v.diagnostic(variant==='diagnostic');v.nearest(variant==='nearest');v.panorama(variant==='panorama');v.render()},{C:q.cameraLocalM,dir,variant});
   await p.screenshot({path:filename,timeout:120000});records.push({file:filename,id:q.id,eye:'capture',direction:dir,variant,width:w,height:h,fovDeg:68});console.log(q.id,name,variant);
  }
 }
 for(const [i,offset,dir] of quick?[[4,0,[-1,-.1,0]],[5,1,[1,-.1,0]]]:[[0,0,[0,-.1,-1]],[2,-1,[-1,-.1,0]],[4,0,[0,-.15,-1]],[5,1,[1,-.1,0]],[7,0,[-1,-.1,0]],[9,0,[0,-.1,1]]]){
  await p.evaluate(({i,offset,dir})=>{const v=window.__bundPilot,q=v.anchors[i],x=v.clampWalk(q.x+offset,q.z);v.eye(true);v.place(x.x,x.y,x.z);v.direction(...dir);v.measured(false);v.coherent(true);v.diagnostic(false);v.nearest(false);v.panorama(false);v.render()},{i,offset,dir});await p.screenshot({path:`${out}/walk-${i}-${offset}.png`,timeout:120000});console.log('eye walk',i,offset);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));
 await writeFile(out+'/browser-report.json',JSON.stringify({stats,navigation,records,errors,externalRequests:ext,pilot:'All heldout images excluded from renderer assets; provider pose prior shared. Lateral and lower eye-height views are visual stress tests, not independent photographic ground truth.'},null,2)+'\n');console.log('passed',records.length,'heldout renders, navigation',navigation);
}finally{await b.close()}
