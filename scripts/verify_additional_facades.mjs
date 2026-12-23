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
 for(const [label,name,tx,tz,pitch] of [['North skyline viewpoint','bank',-76,-199,.30],['South Bund viewpoint','south',-24,276,.11]]){
  if(process.env.VERIFY_FACADE&&process.env.VERIFY_FACADE!==name)continue;
  for(const mode of (process.env.VERIFY_MODE?[process.env.VERIFY_MODE]:['off','on'])){
   await page.goto(url+'?capture=1&crowd=off&facades='+mode);
   await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
   await page.getByRole('button',{name:label}).click();
   await page.evaluate(({tx,tz,pitch})=>{
    const camera=window.__bund.camera;
    camera.rotation.y=Math.atan2(camera.position.x-tx,camera.position.z-tz);camera.rotation.x=pitch;camera.fov=59;camera.updateProjectionMatrix();
    window.__bund.step();document.body.classList.add('reference');
   },{tx,tz,pitch});
   await page.screenshot({path:'test-results/newfacade-'+name+'-'+mode+'.png'});
  }
 }
 if(errors.length)throw Error(errors.join('\n'));
 console.log('Three additional fixed facade maps rendered from both playable promenade endpoints.');
}finally{await browser.close()}
