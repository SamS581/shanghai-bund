import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,1200));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&weather=night&northDeck=1&skylineCapture=1&crowd=off&freeCapture=1'+(mode==='on'?'&wet=1':''));
  await p.waitForFunction(()=>window.__bund?.wetStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.wetStats());if(mode==='off'&&st||mode==='on'&&(!st||st.renders===0))throw Error(JSON.stringify(st));console.log(mode,st);
  for(const [name,x,z,tx,tz,y] of [['west',6,-278,-56,-291,5.5],['east',6,-265,140,-245,2.6],['along',6,-285,2,-238,1.0]]){
   await p.evaluate(({x,z,tx,tz,y})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(tx,y,tz);c.fov=67;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,y});await p.screenshot({path:'test-results/wet-'+name+'-'+mode+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six wet-night reflection comparisons passed offline.');
}finally{await browser.close()}
