import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {northDeckContains,northDeckIntervals,walkNorthDeck} from '../src/northDeck.js';
let start={x:6,z:-278};if(!northDeckContains(start.x,start.z))throw Error('Deck spawn must be walkable');
for(let i=0;i<1400;i++){start=walkNorthDeck(start,i*.01,1,1,.05,true);if(!northDeckContains(start.x,start.z)||start.z<-317||start.z>-195)throw Error('north deck corridor escape')}
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,500));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const [mode,qs] of [['off','freeCapture=1&northDeckSurface=off'],['on','northDeck=1']]){
  await p.goto(url+'?capture=1&crowd=off&'+qs);await p.waitForFunction(()=>window.__bund?.deckStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.deckStats());if(mode==='on'&&(!st||st.planters!==4||st.bands!==5))throw Error(JSON.stringify(st));if(mode==='off'&&st)throw Error('unexpected deck');
  for(const [name,x,z,tx,tz,ty] of [['along',6,-278,2,-235,1.1],['planting',5,-246,-2,-242,1.15],['surface',6,-278,6,-271,.25]]){
   await p.evaluate(({x,z,tx,tz,ty})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(c.position.clone().set(tx,ty,tz));c.fov=66;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz,ty});
   await p.screenshot({path:'test-results/deck-'+name+'-'+mode+'.png',timeout:120000});
  }
  console.log(mode,st);
 }
 await p.locator('#north').evaluate(b=>b.click());const n=await p.evaluate(()=>window.__bund.camera.position.toArray());if(n[2]<-317||n[2]>-195)throw Error('North scenic point outside deck');await p.locator('#south').evaluate(b=>b.click());const q=await p.evaluate(()=>window.__bund.camera.position.toArray());if(q[2]<-317||q[2]>-195)throw Error('South scenic point outside deck');
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six deck comparisons and bounded north plaza movement passed offline.');
}finally{await browser.close()}
