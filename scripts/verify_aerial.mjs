import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1280,height:720}}),errors=[],external=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&aerialStudy=1');await p.waitForFunction(()=>window.__bundAerial&&document.querySelector('#status').textContent.includes('Aerial 3D capture'),undefined,{timeout:120000});
 const stats=await p.evaluate(()=>window.__bundAerial.stats);if(stats.views!==21||stats.triangles<50000||stats.directSupport<.6)throw Error(JSON.stringify(stats));
 for(const i of [10,13,17,0]){await p.evaluate(i=>{document.body.classList.add('reference');window.__bundAerial.select(i);window.__bundAerial.step()},i);await p.screenshot({path:'test-results/aerial-'+i+'.png'});}
 await p.evaluate(()=>{const s=window.__bundAerial;s.overview();s.showMap(true);s.step()});await p.screenshot({path:'test-results/aerial-map.png'});
 await p.evaluate(()=>{const s=window.__bundAerial;s.sparse(true);s.step()});await p.screenshot({path:'test-results/aerial-points.png'});
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));console.log(stats);console.log('Six aerial surface renders passed offline.');
}finally{await browser.close()}
