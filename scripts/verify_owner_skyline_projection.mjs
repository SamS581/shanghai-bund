import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{const p=await b.newPage({viewport:{width:1000,height:700}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.log(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const mode of ['mapped','owner']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&quality=low&crowd=off&elevation=connected&plaza=1&weather=sunny&skylineCapture=0'+(mode==='owner'?'&ownerSkyline=1':''));
  await p.waitForFunction(()=>!!window.__bund&&(window.__bund.elevationStats()!=null),undefined,{timeout:180000});
  for(const [i,z,x] of [[0,-146,12],[1,116,20],[2,244,44]]){
   await p.evaluate(({z,x})=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(x,5.25,z);camera.up.set(0,1,0);camera.lookAt(1050,195,-25);camera.fov=55;camera.updateProjectionMatrix();document.body.classList.add('reference');step()},{z,x});await p.screenshot({path:'test-results/owner-skyline-'+mode+'-'+i+'.png',timeout:120000});
   if(mode==='owner'){const st=await p.evaluate(()=>window.__bund.ownerSkylineStats());console.log('stats',i,st);if(!st||st.views!==5||st.active.length!==3||st.supportedSamples<50000)throw Error('owner projection missing');}
  }
  if(mode==='owner'){await p.evaluate(()=>{window.__bund.ownerSkylineDebug(true);window.__bund.step()});await p.screenshot({path:'test-results/owner-skyline-debug.png',timeout:120000});}
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Seven offline owner skyline projection views passed');
}finally{await b.close()}
