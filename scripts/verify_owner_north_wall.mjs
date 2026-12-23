import {chromium} from '@playwright/test';
import {mkdir} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {connectedSectionX} from '../src/connectedWallProfile.js';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:675}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 for(const mode of ['before','after']){
  const url=pathToFileURL(mode==='before'?'/tmp/bund82-preview.html':path.resolve('dist/shanghai-bund-preview.html')).href;
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off&elevation=connected&weather=sunny');
  await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});const stats=await p.evaluate(()=>({terrain:window.__bund.elevationStats(),planters:window.__bund.roadsidePlanterStats()}));console.log(mode,JSON.stringify(stats));
  if(mode==='after'&&!(stats.terrain.ownerWallSections>0&&stats.planters.planters===31))throw Error('Missing owner assets');
  // Approximate owner's 2025 north-road source position; not a fully
  // calibrated comparison. Follow with a close translated pedestrian view.
  const z=-143,x=connectedSectionX(.45,z);
  for(const v of [{id:'street',x:-86,y:1.68,z:-131,look:[914,180,-26],fov:56},{id:'close',x,z,y:null,look:[connectedSectionX(.7,z),2.4,z+5],fov:65}]){
   if(mode==='before'&&v.id==='close')continue;
   await p.evaluate(v=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(v.x,v.y??1.68+elevationAt(v.x,v.z),v.z);camera.up.set(0,1,0);camera.lookAt(...v.look);camera.fov=v.fov;camera.updateProjectionMatrix();document.body.classList.add('reference');step()},v);
   await p.screenshot({path:`test-results/owner-north-wall-${mode}-${v.id}.png`,timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Three offline owner-north-wall views passed.');
}finally{await b.close()}
