import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&trackStudy=1&correctedTrack=1');await p.waitForFunction(()=>window.__bundTrack&&document.querySelector('#status').textContent.includes('Corrected sparse'),undefined,{timeout:120000});
 const st=await p.evaluate(()=>window.__bundTrack.stats);if(st.registered!==136||st.length<300||st.registration.holdoutAfterM>=5||st.registration.holdoutAfterM>=st.registration.holdoutBeforeM)throw Error(JSON.stringify(st));
 for(const b of [true,false]){await p.evaluate(b=>{document.body.classList.add('reference');window.__bundTrack.overview();window.__bundTrack.originalAlignment(b);window.__bundTrack.step()},b);await p.screenshot({path:'test-results/corrected-track-'+(b?'before':'after')+'.png'});}
 for(const i of [20,75,125]){await p.evaluate(i=>{window.__bundTrack.select(i);window.__bundTrack.step()},i);await p.screenshot({path:'test-results/corrected-track-'+i+'.png'});}
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));console.log({...st,views:st.views.length});console.log('Five corrected street track views passed offline.');
}finally{await browser.close()}
