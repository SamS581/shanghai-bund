import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:960,height:640}}),errors=[],ext=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&skylineCapture=1&plaza=1'+(mode==='off'?'&photoCrowd=off':''));
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const stats=await p.evaluate(()=>({n:window.__bund.visitorCount(),photo:window.__bund.photoVisitorCount()}));
  if(stats.n<40||mode==='on'&&stats.photo!==stats.n||mode==='off'&&stats.photo)throw Error(JSON.stringify(stats));
  for(const [name,x,z,tx,tz,pitch] of [['walk',9,-185,-14,-90,.02],['river',8,0,900,80,.1],['street',-30,-8,-82,-55,.24]]){
   await p.evaluate(({x,z,tx,tz,pitch})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(c.position.x-tx,c.position.z-tz);c.rotation.x=pitch;c.fov=64;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,pitch});
   await p.screenshot({path:'test-results/streetlife-'+name+'-'+mode+'.png',timeout:120000});
  }
  console.log(mode,stats);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));
 console.log('Streetlife visitor LOD and photographed sidewall rendered offline.');
}finally{await browser.close()}
