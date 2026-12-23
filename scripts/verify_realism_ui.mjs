import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {walkLimits} from '../src/geography.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1000,height:680}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,500));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const [name,z,qs] of [['sunny',-53,'&weather=sunny&skylineJuly=1'],['night',-198,'&weather=night']]){
  await p.goto(url+'?capture=1&quality=high&realism=1&skylineCapture=1&skylineStereo=1'+qs);
  await p.waitForFunction(()=>window.__bund?.realismStats&&document.querySelector('#status').textContent.includes('Walkable 490 m'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.realismStats());if(!st.enabled||!st.photoSkyline||!st.shadows)throw Error(JSON.stringify(st));
  const b=walkLimits(z),x=(b.minX+b.maxX)/2;
  await p.evaluate(({x,z})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(c.position.clone().set(900,140,-155));c.fov=65;c.updateProjectionMatrix();s.step()},{x,z});
  if(name==='sunny'){
   if(await p.locator('#studies').evaluate(d=>d.open))throw Error('Study menu not collapsed');
   if(!await p.getByRole('button',{name:'Exit best realism preview'}).isVisible())throw Error('Missing primary control');
   await p.screenshot({path:'test-results/realism-ui.png',timeout:150000});
  }
  await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/realism-'+name+'-final.png',timeout:150000});console.log(name,st);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Final sunny/night photographic presets and compact controls passed offline.');
}finally{await browser.close()}
