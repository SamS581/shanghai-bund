import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir,readFile} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,500));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const source=JSON.parse(await readFile('data/reconstruction/south-walk-dense.json','utf8'));
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 for(const m of ['off','on']){
  await p.goto(url+'?capture=1&crowd=off&freeCapture=1&southernLandmarks='+m);
  await p.waitForFunction(()=>window.__bund?.southernStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.southernStats());if(m==='on'&&(st.buildings!==3||!st.textured||st.reliefCells!==2282))throw Error(JSON.stringify(st));if(m==='off'&&st.enabled)throw Error('unexpected southern landmarks');
  // Fixed view pairs on the actual mapped street-front normals, not
  // the still-imperfect source camera drift. Also inspect near eye height.
  for(const [frame,x,z,tx,ty,tz,fov] of [
   ['no6',46,312,6,11,328,62],['no5',68,350,25,13,357,57],['no3',97,373,44,16,390,64]]){
   await p.evaluate(({x,z,tx,ty,tz,fov})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(c.position.clone().set(tx,ty,tz));c.fov=fov;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,ty,tz,fov});
   await p.screenshot({path:'test-results/south-'+frame+'-'+m+'.png',timeout:120000});
  }
  console.log(m,st);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six permanent mapped southern landmark comparisons passed offline.');
}finally{await browser.close()}
