import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {walkLimits} from '../src/geography.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&crowd=off&weather=overcast&aerialCanopy='+mode);
  await p.waitForFunction(()=>window.__bund?.streetStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const st=await p.evaluate(()=>window.__bund.streetStats());if(mode==='on'&&(st.observedCanopies!==13||st.greenSamples!==2909))throw Error(JSON.stringify(st));if(mode==='off'&&st.observedCanopies!==0)throw Error(JSON.stringify(st));
  for(const v of st.captured){const walk=walkLimits(v.z);if(v.x>walk.minX-.5)throw Error('Canopy trunk intrudes on default walkway');}
  for(const [name,z,tx,tz] of [['north',-177,-15,-173],['middle',-69,-20,-76],['south',103,0,101]]){
   const l=walkLimits(z),x=(l.minX+l.maxX)/2;
   await p.evaluate(({x,z,tx,tz})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.lookAt(c.position.clone().set(tx,5.2,tz));c.fov=70;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,tz});
   await p.screenshot({path:'test-results/canopy-'+name+'-'+mode+'.png',timeout:90000});
  }
  console.log(mode,st.observedCanopies,st.leafCards);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six offline vegetation renders and corridor clearance checks passed.');
}finally{await browser.close()}
