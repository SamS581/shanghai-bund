import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';import {northDeckContains} from '../src/northDeck.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const [mode,query] of [['old','northRail=off&weather=night'],['night','weather=night&wet=1'],['day','']]){
  await p.goto(url+'?capture=1&northDeck=1&crowd=off&freeCapture=1&'+query);
  await p.waitForFunction(()=>window.__bund?.northRailStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const b=await p.evaluate(()=>window.__bund.northRailStats());console.log(mode,b);if(mode==='old'&&b||mode!=='old'&&(!b||b.lamps!==2||b.length<34))throw Error(JSON.stringify(b));
  for(const [name,x,z,tx,tz,y] of [['anchor',-11,-220,-50,-225,4],['angled',1,-231,-19,-218,1.6]]){
   await p.evaluate(({x,z,tx,tz,y})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(tx,y,tz);c.fov=70;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,y});await p.screenshot({path:'test-results/north-rail-'+name+'-'+mode+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six local north railing views passed offline.');
}finally{await browser.close()}
