import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {shoreline,walkLimits} from '../src/geography.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1000,height:680}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,500));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const mode of ['off','on']){
  await p.goto(url+'?capture=1&quality=high&crowd=off&realism=1&skylineCapture=1&skylineStereo=1&ao='+mode);
  await p.waitForFunction(()=>window.__bund?.realismStats&&document.querySelector('#status').textContent.includes('Walkable 490 m'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.realismStats());if(!st.enabled||!st.photoSkyline||!st.stereoSkyline||!st.shadows||st.ao!==(mode==='on'))throw Error(JSON.stringify(st));
  for(const [name,z,tx,ty,tz] of [['pudong',0,950,140,-25],['historic',-72,-75,15,-110],['south',282,13,12,340]]){
   const b=walkLimits(z),x=(b.minX+b.maxX)/2;
   await p.evaluate(({x,z,tx,ty,tz})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.up.set(0,1,0);c.lookAt(c.position.clone().set(tx,ty,tz));c.fov=65;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,tx,ty,tz});
   await p.screenshot({path:'test-results/realism-'+name+'-'+mode+'.png',timeout:150000});
  }
  console.log(mode,st);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('High-quality hybrid preview and contact-occlusion comparisons passed offline.');
}finally{await browser.close()}
