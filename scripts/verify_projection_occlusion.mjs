import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1200,height:800}});const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text())}});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const [label,view] of [['North skyline viewpoint','north'],['South Bund viewpoint','south']]){
  for(const mode of ['off','on']){
   await page.goto(url+'?capture=1&photo=1&photoOcclusion='+mode);
   await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
   await page.getByRole('button',{name:label}).click();
   await page.evaluate(()=>{window.__bund.step();document.body.classList.add('reference')});
   await page.screenshot({path:'test-results/occlusion-'+view+'-'+mode+'.png'});
  }
 }
 if(errors.length)throw Error(errors.join('\n'));
 console.log('Both playable viewpoints rendered with and without occlusion mask.');
}finally{await browser.close()}
