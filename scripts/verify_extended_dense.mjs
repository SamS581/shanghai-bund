import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&videoWalkStudy=1&extendedDense=1');await p.waitForFunction(()=>window.__bundVideo&&document.querySelector('#status').textContent.includes('Video stereo study'),undefined,{timeout:120000});
 const stats=await p.evaluate(()=>window.__bundVideo.stats);if(stats.views!==8||stats.triangles<180000||stats.rawTriangles<100000)throw Error(JSON.stringify(stats));
 for(const i of [0,2,3,6,7]){await p.evaluate(i=>{document.body.classList.add('reference');window.__bundVideo.select(i);window.__bundVideo.step()},i);await p.screenshot({path:'test-results/extended-dense-'+i+'.png'});}
 await p.evaluate(()=>{const s=window.__bundVideo;s.select(3);s.camera.position.x+=1.5;s.camera.position.z+=1;s.step()});await p.screenshot({path:'test-results/extended-dense-translated.png'});
 await p.evaluate(()=>{const s=window.__bundVideo;s.select(3);s.raw(true);s.step()});await p.screenshot({path:'test-results/extended-dense-raw.png'});
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));console.log(stats);console.log('Seven extended dense reconstruction renders confirmed offline.');
}finally{await browser.close()}
