import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:960,height:720}});const errors=[],external=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await mkdir('test-results',{recursive:true});
 await page.goto(pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href+'?reference=july2026&weather=sunny');
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
 if((await page.locator('#daylight').textContent())!=='Overcast daylight')throw new Error('Sunny weather mode not selected');
 await page.screenshot({path:'test-results/sunny-july2026.png'});
 await page.goto(pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href+'?capture=1&weather=sunny');
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
 await page.getByRole('button',{name:'Overcast daylight'}).click();
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
 if(await page.getByRole('button',{name:'Sunny daylight'}).count()!==1)throw new Error('Weather return failed');
 if(errors.length||external.length)throw new Error(JSON.stringify({errors,external}));
 console.log('Sunny/overcast switching verified in offline reference view.');
}finally{await browser.close()}
