import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['regularized','dense']){
  await page.goto(url+'?capture=1&crowd=off&weather=night&capturedFacade=1&captureView=1&plaza=1'+(mode==='dense'?'&captureDense=1':''));
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  const stats=await page.evaluate(()=>{
   const b=window.__bund,c=b.camera;c.position.set(19.8,1.68,275);c.rotation.y=Math.atan2(c.position.x+6.09,c.position.z-288.25);c.rotation.x=.30;c.fov=55;c.updateProjectionMatrix();b.step();document.body.classList.add('reference');return b.capturedStats();
  });
  if(stats.mode!==mode||stats.triangles!==(mode==='dense'?127748:32046))throw Error(JSON.stringify(stats));
  await page.screenshot({path:'test-results/telegraph-'+mode+'-close.png'});
  if(mode==='dense'){
   await page.keyboard.down('KeyD');await page.evaluate(()=>window.__bund.step());await page.keyboard.up('KeyD');
   const p=await page.evaluate(()=>({x:window.__bund.camera.position.x,z:window.__bund.camera.position.z}));
   if(Math.hypot(p.x-19.8,p.z-275)>.15)throw Error('Collision teleport '+JSON.stringify(p));
  }
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Both dense and sparse-relief surfaces rendered from modeled pedestrian sidewalk; no errors or network requests.');
}finally{await browser.close()}
