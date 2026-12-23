import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import {mkdir} from 'node:fs/promises';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const p=await b.newPage({viewport:{width:920,height:640}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
try{
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['old','new']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&daylight=1&quality=low&crowd=off'+(mode==='old'?'&signalTower=off&photoPlanters=off':''));
  await p.waitForFunction(()=>window.__bund?.signalTowerStats,undefined,{timeout:180000});
  const st=await p.evaluate(()=>({signal:window.__bund.signalTowerStats(),planters:window.__bund.photoPlanterStats()}));console.log(mode,st);
  if(mode==='new'&&(!st.signal||st.planters?.benchSections<30)||mode==='old'&&(st.signal||st.planters))throw Error(JSON.stringify(st));
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(66,1.68,267);camera.up.set(0,1,0);camera.lookAt(15,5,130);camera.fov=63;camera.updateProjectionMatrix();step();document.body.classList.add('reference');});
  await p.screenshot({path:'test-results/2022-prom-'+mode+'.png',timeout:120000});
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(190,2.8,560);camera.lookAt(157,24,505);camera.fov=55;camera.updateProjectionMatrix();step();});
  await p.screenshot({path:'test-results/2022-tower-'+mode+'.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Four 2022 waterfront offline comparisons passed.')
}finally{await b.close()}
