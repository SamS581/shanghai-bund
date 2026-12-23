import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1000,height:667}}),errors=[],ext=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const [mode,qs] of [['old','weather=night&realVessels=off'],['night','weather=night&skylineCapture=1'],['day','']]){
  await p.goto(url+'?capture=1&crowd=off&freeCapture=1&'+qs);
  await p.waitForFunction(()=>window.__bund?.boatStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const b=await p.evaluate(()=>window.__bund.boatStats());console.log(mode,JSON.stringify(b));if(b.realVessels!==(mode!=='old')||b.boats.length!==2||b.boats[0].length!==(mode==='old'?29:66))throw Error(JSON.stringify(b));
  const before=b.boats[0].world[2];await p.evaluate(()=>{window.__bund.step()});const after=await p.evaluate(()=>window.__bund.boatStats().boats[0].world[2]);if(Math.abs(after-before)<.01)throw Error('No vessel movement');
  for(const i of [0,1]){
   await p.evaluate(i=>{const s=window.__bund,c=s.camera,{world:[x,y,z]}=s.boatStats().boats[i];c.position.set(x-(i?45:79),i?7:10,z-10);c.up.set(0,1,0);c.lookAt(x,i?3.2:9,z);c.fov=65;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},i);
   await p.screenshot({path:'test-results/vessels-'+mode+'-'+i+'.png',timeout:120000});
  }
  if(mode==='night'){await p.evaluate(()=>{const s=window.__bund,c=s.camera,[x,y,z]=s.boatStats().boats[0].world;c.position.set(40,1.68,z-14);c.lookAt(x,12,z);c.fov=60;c.updateProjectionMatrix();s.step()});await p.screenshot({path:'test-results/vessels-promenade-night.png',timeout:120000});}
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six vessel renders, movement and all offline network checks passed.');
}finally{await browser.close()}
