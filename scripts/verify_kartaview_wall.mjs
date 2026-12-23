import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
import assert from 'node:assert/strict';
import {flowerLimits,walkFlower,flowerDeckHeight} from '../src/flowerWalk.js';
for(const measured of [false,true]){
 for(const start of [135,178,235]){
  const l=flowerLimits(start,measured);assert(l.maxX-l.minX>4);let p={x:(l.minX+l.maxX)/2,z:start};
  for(let i=0;i<800;i++){p=walkFlower(p,i*.02,1,1,.05,true,measured);const l=flowerLimits(p.z,measured);assert(p.x>=l.minX-.001&&p.x<=l.maxX+.001);}
 }
}
assert(Math.abs(flowerDeckHeight(168,true)-4.1)<1e-6);
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:600}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const n of ['off','on']){
  await p.goto(url+'?capture=1&freeCapture=1&flowerClose=1&quality=low&crowd=off&kartaWall='+n);
  await p.waitForFunction(()=>window.__bund?.flowerStats()?.segmentLength===100,undefined,{timeout:180000});
  const s=await p.evaluate(()=>window.__bund.flowerStats());console.log(n,s);assert(s.measuredInliers===(n==='on'?2309:0));
  for(const v of [{name:'lower',z:168,x:flowerLimits(168,n==='on').maxX-5,target:[28,2.65,169]},{name:'source',x:-15.629,z:180.031,target:[28,4,166]}]){
   await p.evaluate(v=>{const {camera,step}=window.__bund;camera.position.set(v.x,1.68,v.z);camera.lookAt(...v.target);camera.fov=65;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},v);
   await p.screenshot({path:'test-results/karta-wall-'+n+'-'+v.name+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Four measured wall views, 4,800 navigation steps and no external requests passed.');
}finally{await b.close()}
