import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});await p.goto(url+'?capture=1&videoWalkStudy=1');
 await p.waitForFunction(()=>window.__bundVideo&&document.querySelector('#status').textContent.includes('Video stereo study'),undefined,{timeout:120000});
 const stats=await p.evaluate(()=>window.__bundVideo.stats);if(stats.views!==3||stats.triangles<30000||stats.rawTriangles<30000||stats.registration.gate_inliers<100)throw Error(JSON.stringify(stats));
 await p.evaluate(()=>{const s=window.__bundVideo;s.select(0);s.raw(true);s.combined(false);document.body.classList.add('reference');s.step()});
 await p.screenshot({path:'test-results/video-surface-raw.png',timeout:90000});
 for(let i=0;i<3;i++){
  await p.evaluate(i=>{const s=window.__bundVideo;s.select(i);s.raw(false);s.combined(false);document.body.classList.add('reference');s.step();},i);
  await p.screenshot({path:'test-results/video-surface-'+i+'.png',timeout:90000});
 }
 await p.evaluate(()=>{const s=window.__bundVideo;s.select(1);s.combined(true);s.camera.position.x+=1.2;s.camera.position.z+=1.0;s.step();});
 await p.screenshot({path:'test-results/video-surface-combined.png',timeout:90000});
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log(JSON.stringify(stats));console.log('Three individual and one translated combined surface rendered offline.');
}finally{await browser.close()}
