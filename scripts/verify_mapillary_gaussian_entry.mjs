import {chromium} from '@playwright/test';import {mkdir,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results/mapillary-gaussian',{recursive:true});
try{
 const p=await b.newPage({viewport:{width:896,height:560}}),errors=[],ext=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error')errors.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&elevation=connected&plaza=1&quality=low&crowd=off',{timeout:180000});
 await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});const main=await p.evaluate(()=>window.__bund.elevationStats());if(!main.connected)throw Error('Mapped route missing');
 await p.locator('#mapillary-gaussian').click();await p.waitForURL(/mapillaryGaussian=1/);await p.waitForFunction(()=>!!window.__bundGaussian,undefined,{timeout:180000});
 const counts=await p.evaluate(()=>window.__bundGaussian.pointCounts);if(counts.join(',')!=='36000,58000')throw Error('Wrong trained models');
 await p.locator('#photo').click();if(!(await p.locator('#status').textContent()).includes('36,000'))throw Error('Previous model toggle failed');
 await p.locator('#photo').click();if(!(await p.locator('#status').textContent()).includes('58,000'))throw Error('Refined model toggle failed');
 await p.locator('#plaza').click();await p.evaluate(()=>{document.body.classList.add('reference');window.__bundGaussian.render()});await p.screenshot({path:'test-results/mapillary-gaussian/entry-eye.png',timeout:120000});
 await p.evaluate(()=>document.body.classList.remove('reference'));await p.locator('#connected-elevation').click();await p.waitForURL(/mapillaryPilot=1/);await p.waitForFunction(()=>!!window.__bundPilot,undefined,{timeout:180000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));await writeFile('test-results/mapillary-gaussian/entry-report.json',JSON.stringify({mainConnected:main.connected,counts,modelToggle:true,eyeHeight:true,returnToCoherentPilot:true,errors,externalRequests:ext},null,2)+'\n');console.log('Main menu, both models, eye height, and return to coherent pilot passed');
}finally{await b.close()}
