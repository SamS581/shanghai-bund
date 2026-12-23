import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';import {waterfrontX,waterfrontHeight,stairCount,stairRise,stairGates} from '../src/waterfrontElevation.js';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:590}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&elevation=1&plaza=1&quality=low&crowd=off');
 await p.waitForFunction(()=>window.__bund?.elevationStats()?.stairTreads===28,undefined,{timeout:180000});
 for(const g of stairGates){
  const z=(g.start+g.end)/2,x=waterfrontX(.49,z),tx=waterfrontX(.87,z);
  await p.evaluate(v=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(v.x,1.68+elevationAt(v.x,v.z),v.z);camera.lookAt(v.tx,3.4+1.68,v.z);camera.fov=66;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{x,z,tx});
  await p.screenshot({path:'test-results/elevation-stairs-'+g.start+'.png',timeout:120000});
 }
 const z=-173,x=waterfrontX(.55+(.76-.55)*6/stairCount,z)-.045;
 const move=await p.evaluate(({x,z})=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(x,1.68+elevationAt(x,z),z);camera.rotation.set(0,-Math.PI/2,0,'YXZ');const start=camera.position.y;dispatchEvent(new KeyboardEvent('keydown',{code:'KeyW'}));step();dispatchEvent(new KeyboardEvent('keyup',{code:'KeyW'}));return {start,end:camera.position.y,x:camera.position.x};},{x,z});
 if(Math.abs(move.end-move.start-stairRise)>.002||move.x<=x)throw Error(JSON.stringify(move));
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Two staircase views and actual first-person step passed',move);
}finally{await b.close()}
