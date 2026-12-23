import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}});const errors=[],external=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['original','raw','surface','points']){
  await page.goto(url+'?capture=1&crowd=off&weather=night'+(mode==='original'?'':'&capturedFacade=1')+(mode==='points'?'&capturePoints=1':'')+(mode==='raw'?'&captureRaw=1':''));
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  await page.getByRole('button',{name:'South Bund viewpoint'}).click();
  const stats=await page.evaluate(()=>{
   const c=window.__bund.camera;
   c.rotation.y=Math.atan2(c.position.x+5,c.position.z-288);c.rotation.x=.11;c.fov=44;c.updateProjectionMatrix();window.__bund.step();document.body.classList.add('reference');return window.__bund.capturedStats();
  });
  if(mode==='original'&&stats!==null)throw Error('Unexpected capture patch');
  if(mode!=='original'&&(!stats||stats.triangles!==(mode==='raw'?5821:32046)||stats.pointCount!==4583))throw Error('Captured mesh geometry wrong '+JSON.stringify(stats));
  await page.screenshot({path:'test-results/telegraph-'+mode+'.png'});
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Night facade reconstructed surface and 3D points verified offline from playable endpoint.');
}finally{await browser.close()}
