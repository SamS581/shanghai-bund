import {chromium} from '@playwright/test';
import {mkdir,readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {roadsidePlanterPositions} from '../src/roadsidePlanterLayout.js';
const d=JSON.parse(await readFile('data/reconstruction/kartaview-waterfront-alignment.json','utf8')).models[0],c=d.localAlignment.views.find(v=>v.name==='2924414-051.jpg'),k=Object.values(d.camera)[0],fov=2*Math.atan(k.height/(2*k.params[0]))*180/Math.PI;
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:900,height:675}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const mode of ['before','after']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off&elevation=connected'+(mode==='before'?'&roadsidePlanters=off':''));
  await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.roadsidePlanterStats());if(mode==='before'?!!stats:stats?.planters!==roadsidePlanterPositions.length)throw Error(JSON.stringify(stats));
  await p.evaluate(({c,fov})=>{const {camera,step}=window.__bund;camera.position.fromArray(c.camera);camera.up.fromArray(c.up);camera.lookAt(camera.position.x+c.forward[0],camera.position.y+c.forward[1],camera.position.z+c.forward[2]);camera.fov=fov;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{c,fov});
  await p.screenshot({path:'test-results/roadside-'+mode+'.png',timeout:120000});
  if(mode==='after'){
   const {x,z}=roadsidePlanterPositions[5];await p.evaluate(({x,z})=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(x-3,1.68+elevationAt(x-3,z),z-2);camera.up.set(0,1,0);camera.lookAt(x,.75,z);camera.fov=60;camera.updateProjectionMatrix();step();},{x,z});
   await p.screenshot({path:'test-results/roadside-close.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Three offline roadside planter views passed.');
}finally{await browser.close()}
