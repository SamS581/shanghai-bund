// Visual regression: identical reference camera and geometry, with/without local photo map.
import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:960,height:640}});const errs=[];
 page.on('pageerror',e=>errs.push(e.message));
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['off','on']){
  await page.goto(url+'?reference=bund&crowd=off&facades='+mode);
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  await page.screenshot({path:'test-results/facade-'+mode+'.png'});
 }
 if(errs.length)throw new Error(errs.join('\n'));
 console.log('Both photographic facade comparison views rendered from the portable build.');
}finally{await browser.close()}
