// Capture the independent July 2026 camera with no projected photo.
import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:960,height:720}});const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await mkdir('test-results',{recursive:true});
 await page.goto(pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href+'?reference=july2026');
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
 const p=await page.evaluate(()=>({z:window.__bund.camera.position.z,photo:window.__bund.photoEnabled()}));
 if(p.photo||Math.abs(p.z+81.454625)>.01||errors.length)throw new Error(JSON.stringify({p,errors}));
 await page.screenshot({path:'test-results/holdout-july2026.png'});
 console.log('Independent camera rendered; photographic projection inactive.');
}finally{await browser.close()}
