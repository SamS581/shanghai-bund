import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await page.goto(url+'?capture=1&neuralStudy=1');await page.waitForFunction(()=>window.__bundNeural&&document.querySelector('#status').textContent.includes('Neural geometry study'),undefined,{timeout:120000});
 await mkdir('test-results',{recursive:true});
 const stats=await page.evaluate(()=>window.__bundNeural.stats);
 if(stats.views!==4||stats.triangles<30000||stats.fitRMSE>5||stats.heldoutPalace<10)throw Error(JSON.stringify(stats));
 for(const [view,combined,shift,name] of [[0,false,0,'oblique-source'],[0,false,2,'oblique-moved'],[0,true,2,'oblique-fused'],[1,true,1,'taiwan-fused'],[2,false,0,'aia-source'],[3,false,1,'chartered-moved']]){
  await page.evaluate(({view,combined,shift})=>{const a=window.__bundNeural;a.select(view);a.combined(combined);a.camera.position.z+=shift;document.body.classList.add('reference');a.step()},{view,combined,shift});
  await page.screenshot({path:'test-results/neural-'+name+'.png',timeout:120000});
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Independent neural-depth meshes rendered from five actual novel/capture viewpoints, no offline errors.',stats);
}finally{await browser.close()}
