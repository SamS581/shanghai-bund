// Real browser smoke test of the offline single-file output.
import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:1024,height:576}});
 const errors=[],external=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await page.goto(url+'?capture=1');
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
 const visitorCount=await page.evaluate(()=>window.__bund.visitorCount());
 if(visitorCount<10)throw new Error('Expected static visitor groups in scene: '+visitorCount);
 await mkdir('test-results',{recursive:true});await page.screenshot({path:'test-results/portable-pudong.png'});
 await page.getByRole('button',{name:'Look toward the Bund'}).click();await page.evaluate(()=>window.__bund.step());await page.screenshot({path:'test-results/portable-bund.png'});
 const before=await page.evaluate(()=>window.__bund.camera.position.z);await page.keyboard.down('KeyA');await page.evaluate(()=>window.__bund.step());await page.keyboard.up('KeyA');
 const after=await page.evaluate(()=>window.__bund.camera.position.z);if(Math.abs(before-after)<.005)throw new Error('Movement failed');
 await page.getByRole('button',{name:'North skyline viewpoint'}).click();await page.evaluate(()=>window.__bund.step());
 if(await page.evaluate(()=>window.__bund.camera.position.z)>-175)throw new Error('North viewpoint did not move the camera');
 await page.getByRole('button',{name:'Photo detail: off'}).click();await page.waitForFunction(()=>window.__bund?.photoEnabled(),undefined,{timeout:30000});await page.evaluate(()=>window.__bund.step());await page.screenshot({path:'test-results/portable-photo.png'});
 await page.getByRole('button',{name:'Switch to night'}).click();
 await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('night study'),undefined,{timeout:90000});
 await page.screenshot({path:'test-results/portable-night.png'});
 if(errors.length)throw new Error(errors.join('\n'));if(external.length)throw new Error('Unexpected network requests: '+external.join(', '));
 console.log('Offline demo: visitors='+visitorCount+', both directions, movement, daytime photo projection, night mode; no external network requests or page errors.');
}finally{await browser.close();}
