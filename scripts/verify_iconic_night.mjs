import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&weather=night&skylineCapture=1&crowd=off&freeCapture=1&iconicNight='+mode);
  await p.waitForFunction(()=>window.__bund?.iconicNightStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const b=await p.evaluate(()=>window.__bund.iconicNightStats());console.log(mode,b);if(b.count!==(mode==='on'?9:0))throw Error(JSON.stringify(b));
  for(const [name,x,z,tx,tz,y,fov] of [['customs-hsbc',11,154,-47,153,29,66],['clock',-5,151,-61,119,58,48],['peace',8,-113,-79,-159,27,57]]){
   await p.evaluate(({x,z,tx,tz,y,fov})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(tx,y,tz);c.fov=fov;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,y,fov});await p.screenshot({path:'test-results/iconic-night-'+name+'-'+mode+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six iconic historic night comparisons passed offline.');
}finally{await browser.close()}
