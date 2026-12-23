import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1100,height:733}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,1000));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&crowd=off&correctedOverlay=1&capturedBlend=1&localOverlap=1');
 await p.waitForFunction(()=>window.__bund?.capturedBlend?.()?.stats().projectors===22&&document.querySelector('#status').textContent.includes('corrected captured'),undefined,{timeout:180000});
 const views=await p.evaluate(()=>window.__bund.videoOverlayStats().views);
 for(const frame of ['C61','C91']){
  const v=views.find(x=>x.frame===frame);
  for(const mode of ['base','blended','support']){
   await p.evaluate(({v,mode})=>{const s=window.__bund,c=s.camera,b=s.capturedBlend();b.setEnabled(mode!=='base');b.setDebug(mode==='support');c.position.fromArray(v.camera);c.up.fromArray(v.up);c.lookAt(c.position.clone().add(c.position.clone().fromArray(v.forward)));c.fov=v.verticalFov;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{v,mode});
   await p.screenshot({path:'test-results/capture-blend-'+frame+'-'+mode+'.png',timeout:120000});
   const stats=await p.evaluate(()=>window.__bund.capturedBlend().stats());console.log(frame,mode,stats);if(!stats.neighbors.length)throw Error('No neighboring capture selected');
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six depth-tested multi-view blend comparison renders passed offline.');
}finally{await browser.close()}
