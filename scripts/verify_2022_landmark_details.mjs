import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import {mkdir} from 'node:fs/promises';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const p=await b.newPage({viewport:{width:900,height:620}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
try{
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['old','new']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&weather=sunny&quality=low&crowd=off'+(mode==='old'?'&dayLandmark2022=off':''));
  await p.waitForFunction(()=>window.__bund?.dayLandmarkStats,undefined,{timeout:180000});
  const st=await p.evaluate(()=>window.__bund.dayLandmarkStats());console.log(mode,st);if(mode==='new'&&st?.maps!==6||mode==='old'&&st)throw Error(JSON.stringify(st));
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(25,1.68,205);camera.up.set(0,1,0);camera.lookAt(-67,41,153);camera.fov=47;camera.updateProjectionMatrix();step();document.body.classList.add('reference');});
  await p.screenshot({path:'test-results/2022-landmarks-'+mode+'.png',timeout:120000});
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(13,7,160);camera.lookAt(-62,60,120);camera.fov=34;camera.updateProjectionMatrix();step();});
  await p.screenshot({path:'test-results/2022-clock-'+mode+'.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Four 2022 daylight landmark offline comparisons passed.')
}finally{await b.close()}
