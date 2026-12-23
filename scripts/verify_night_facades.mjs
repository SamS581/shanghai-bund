import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}});const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const [label,name,tx,tz,pitch] of [['North skyline viewpoint','bank',-76,-199,.30],['South Bund viewpoint','south',-5,288,.11]]){
  for(const mode of ['off','on']){
   await page.goto(url+'?capture=1&crowd=off&weather=night&facades='+mode);
   await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable 490 m'),undefined,{timeout:90000});
   await page.getByRole('button',{name:label}).click();
   await page.evaluate(({tx,tz,pitch})=>{
    const camera=window.__bund.camera;
    camera.rotation.y=Math.atan2(camera.position.x-tx,camera.position.z-tz);camera.rotation.x=pitch;camera.fov=59;camera.updateProjectionMatrix();
    window.__bund.step();document.body.classList.add('reference');
   },{tx,tz,pitch});
   await page.screenshot({path:'test-results/nightfacade-'+name+'-'+mode+'.png'});
  }
 }
 await page.goto(url+'?capture=1&weather=night&capturedFacade=1&captureView=1');
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable 490 m'),undefined,{timeout:90000});
 const p=await page.evaluate(()=>({z:window.__bund.camera.position.z,stats:window.__bund.capturedStats()}));
 if(p.z!==275||p.stats?.mode!=='regularized')throw Error('Capture inspection route invalid '+JSON.stringify(p));
 await page.evaluate(()=>{document.body.classList.add('reference');window.__bund.step()});
 await page.screenshot({path:'test-results/captured-south-490m.png'});
 if(errors.length)throw Error(errors.join('\n'));
 console.log('Night maps, original fallback, and expanded capture viewpoint verified offline.');
}finally{await browser.close()}
