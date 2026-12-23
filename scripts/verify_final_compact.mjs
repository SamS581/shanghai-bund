import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1000,height:667}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const [name,qs] of [['day','realism=1&quality=low'],['night','realism=1&weather=night&northDeck=1&wet=1&quality=low']]){
  await p.goto(url+'?capture=1&crowd=off&'+qs);
  await p.waitForFunction(()=>window.__bund?.northRailStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>({status:document.querySelector('#status').textContent,rail:window.__bund.northRailStats(),wet:window.__bund.wetStats(),night:window.__bund.iconicNightStats(),skyline:!!window.__bund.skylineStats()}));console.log(name,st);
  if(!st.rail||!st.skyline||name==='night'&&(!st.wet||st.night.count!==9)||name==='day'&&st.wet)throw Error(JSON.stringify(st));
  await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/final-compact-'+name+'.png',timeout:120000});
 }
 await p.goto(url+'?capture=1&panoramaStudy=1&panoLayered=1');await p.waitForFunction(()=>window.__bundlePanorama?.stats?.layered,undefined,{timeout:180000});
 await p.evaluate(()=>{window.__bundlePanorama.camera.position.set(3,0,0);window.__bundlePanorama.step();document.body.classList.add('reference')});await p.screenshot({path:'test-results/final-compact-photo.png',timeout:120000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Latest compact day, wet night and full-resolution photo plaza passed entirely offline.');
}finally{await browser.close()}
