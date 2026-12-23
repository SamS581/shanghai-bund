import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 for(const mode of ['original','layered']){
  await p.goto(url+'?capture=1&panoramaStudy=1'+(mode==='layered'?'&panoLayered=1':''));await p.waitForFunction(()=>window.__bundlePanorama?.stats,undefined,{timeout:180000});const st=await p.evaluate(()=>window.__bundlePanorama.stats);console.log(mode,st);if(st.layered!==(mode==='layered'))throw Error(JSON.stringify(st));
  for(const [view,button] of [['east','Pudong view'],['west','Historic Bund view']]){
   await p.getByRole('button',{name:button}).click();
   for(const [name,x,z] of [['anchor',0,0],['shift1',1,0],['shift3',3,0]]){
    await p.evaluate(({x,z})=>{const s=window.__bundlePanorama;s.camera.position.set(x,0,z);document.body.classList.add('reference');s.step()},{x,z});await p.screenshot({path:'test-results/pano-'+mode+'-'+view+'-'+name+'.png',timeout:120000});await p.evaluate(()=>document.body.classList.remove('reference'));
   }
  }
 }
 await p.evaluate(()=>{const s=window.__bundlePanorama;s.camera.position.set(9,0,0);s.step()});const r=await p.evaluate(()=>window.__bundlePanorama.camera.position.length());if(Math.abs(r-3.5)>.01||errors.length||ext.length)throw Error(JSON.stringify({r,errors,ext}));console.log('Twelve offline comparison views and bounded local movement passed.');
}finally{await browser.close()}
