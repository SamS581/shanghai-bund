import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&trackStudy=1');await p.waitForFunction(()=>window.__bundTrack&&document.querySelector('#status').textContent.includes('Connected sparse'),undefined,{timeout:120000});
 const stats=await p.evaluate(()=>window.__bundTrack.stats);if(stats.registered<30||stats.shared<6||stats.points<5000||stats.length<10||stats.displayPoints<5000)throw Error(JSON.stringify(stats));
 await p.evaluate(()=>{document.body.classList.add('reference');window.__bundTrack.step()});await p.screenshot({path:'test-results/track-overview.png'});
 for(const i of [0,Math.floor(stats.registered/2),stats.registered-1]){await p.evaluate(i=>{window.__bundTrack.select(i);window.__bundTrack.step()},i);await p.screenshot({path:`test-results/track-${i}.png`});}
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));console.log({...stats,views:stats.views.length});console.log('Four connected track renders confirmed offline.');
}finally{await browser.close()}
