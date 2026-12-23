// Capture playable north/south views with UI hidden (no camera fabrication).
import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}});const errors=[];
 page.on('pageerror',e=>errors.push(e.message));const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const [label,view] of [['North skyline viewpoint','north'],['South Bund viewpoint','south']]){
  await page.goto(url+'?capture=1&photo=1');
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  await page.getByRole('button',{name:label}).click();
  await page.evaluate(()=>{window.__bund.step();document.body.classList.add('reference')});
  await page.screenshot({path:'test-results/progress-'+view+'.png'});
 }
 if(errors.length)throw Error(errors.join('\n'));
}finally{await browser.close()}
