import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {walkCaptured,pathDistance,capturedPathStats} from '../src/capturedStreetWalk.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 let pos={x:-47,z:120,y:1.68};for(let i=0;i<2000;i++){pos=walkCaptured(pos,i*.007,1,1,.05,true);if(pathDistance(pos.x,pos.z)>1.251)throw Error('capture corridor escape');}
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 await p.goto(url+'?capture=1&crowd=off&correctedOverlay=1&overlay=off');await p.waitForFunction(()=>window.__bund?.videoOverlayStats&&document.querySelector('#status').textContent.includes('corrected captured street overlay'),undefined,{timeout:120000});
 for(const m of ['off','on']){
  await p.evaluate(m=>window.__bund.setCorrectedOverlay(m==='on'),m);
  const st=await p.evaluate(()=>window.__bund.videoOverlayStats());if(st.views.length!==16||st.newTriangles<200000)throw Error(JSON.stringify({views:st.views.length,triangles:st.triangles,new:st.newTriangles}));
  for(const frame of ['B49','C61','C91']){
   const v=st.views.find(x=>x.frame===frame);await p.evaluate(v=>{const s=window.__bund,c=s.camera;c.position.fromArray(v.camera);c.up.fromArray(v.up);c.lookAt(c.position.clone().add(c.position.clone().fromArray(v.forward)));c.fov=v.verticalFov;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},v);
   await p.screenshot({path:'test-results/overlay-'+frame+'-'+m+'.png',timeout:90000});
  }
  console.log(m,{views:st.views.length,triangles:st.triangles,newTriangles:st.newTriangles,path:capturedPathStats});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six corrected mapped-overlay renders and capture corridor checked offline.');
}finally{await browser.close()}
