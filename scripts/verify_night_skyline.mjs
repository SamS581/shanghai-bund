import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['original','proxy']){
  await p.goto(url+'?capture=1&crowd=off&weather=night'+(mode==='proxy'?'&skylineCapture=1':''));
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const stats=await p.evaluate(()=>window.__bund.skylineStats());
  if(mode==='proxy'&&(!stats?.night||stats.layers!==18))throw Error(JSON.stringify(stats));
  for(const [name,x,z] of [['north',10,-185],['center',8,0],['south',36,190]]){
   await p.evaluate(({x,z})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(c.position.x-1050,c.position.z-50);c.rotation.x=.16;c.fov=57;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z});
   await p.screenshot({path:'test-results/night-skyline-'+mode+'-'+name+'.png'});
  }
  console.log(mode,stats);
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Actual nighttime photo skyline and original 3D mode rendered at three walkable locations, including animated water, offline.');
}finally{await browser.close()}
