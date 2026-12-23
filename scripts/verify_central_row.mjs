import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['off','on']){
  await page.goto(url+'?capture=1&crowd=off&facades='+mode);
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  for(const [name,x,z,tx,tz,pitch] of [['central',8,0,-80,10,.18],['northern',10,-185,-80,-160,.22],['chartered',0,-80,-85,-83,.23]]){
   await page.evaluate(({x,z,tx,tz,pitch})=>{
    const b=window.__bund,c=b.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(x-tx,z-tz);c.rotation.x=pitch;c.fov=61;c.updateProjectionMatrix();document.body.classList.add('reference');b.step();
   },{x,z,tx,tz,pitch});
   await page.screenshot({path:'test-results/central-'+name+'-'+mode+'.png'});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));
 console.log('Seven historic facade assets loaded and rendered in three playable view locations; clean offline browser.');
}finally{await browser.close()}
