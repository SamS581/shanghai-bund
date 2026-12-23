import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&weather=night&skylineCapture=1&crowd=off&freeCapture=1&centralNight='+mode);
  await p.waitForFunction(()=>window.__bund?.centralNightStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const b=await p.evaluate(()=>window.__bund.centralNightStats());console.log(mode,b);if(b.count!==(mode==='on'?6:0))throw Error(JSON.stringify(b));
  for(const [name,x,z,tx,tz,y] of [['aia-chartered',9,-68,-74,-65,16],['yokohama-yangtze',5,-241,-66,-241,16],['aia-close',-21,-47,-72,-51,17]]){
   await p.evaluate(({x,z,tx,tz,y})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(tx,y,tz);c.fov=58;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,y});await p.screenshot({path:'test-results/central-night-'+name+'-'+mode+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six central night facade comparisons passed offline.');
}finally{await browser.close()}
