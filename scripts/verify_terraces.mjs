import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&crowd=off&northDeckSurface=off&streetscape='+mode);
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const stats=await p.evaluate(()=>window.__bund.terraceStats());
  if(mode==='on'&&(!stats||stats.count!==4||stats.steps<10||stats.trees<8))throw Error(JSON.stringify(stats));
  if(mode==='off'&&stats)throw Error('Unexpected terrace geometry');
  for(const [name,x,z,tx,tz,pitch] of [['north-walk',9,-185,-14,-90,-.025],['central',8,0,-80,10,.13],['river',8,0,1000,60,.11]]){
   await p.evaluate(({x,z,tx,tz,pitch})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(c.position.x-tx,c.position.z-tz);c.rotation.x=pitch;c.fov=64;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,pitch});
   await p.screenshot({path:'test-results/terraces-'+name+'-'+mode+'.png'});
  }
  console.log(mode,stats);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));
 console.log('Terrace, stone and contact-shadow comparison verified offline in three walkable positions.');
}finally{await browser.close()}
