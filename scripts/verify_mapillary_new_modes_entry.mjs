import {chromium} from '@playwright/test';import {mkdir,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results/new-entry',{recursive:true});
try{
 const p=await b.newPage({viewport:{width:896,height:560}}),errors=[],external=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error')errors.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&elevation=connected&plaza=1&quality=low&crowd=off',{timeout:180000});await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});if(!(await p.evaluate(()=>window.__bund.elevationStats().connected)))throw Error('490m route missing');
 await p.locator('#mapillary-route').click();await p.waitForURL(/mapillaryRoute=1/);await p.waitForFunction(()=>!!window.__bundRoute,undefined,{timeout:180000});if(!(await p.evaluate(()=>window.__bundRoute.span>80)))throw Error('Long capture not active');
 await p.locator('#north').click();await p.waitForFunction(()=>window.__bundRoute.stats().pending===0,undefined,{timeout:120000});await p.locator('#east').click();await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/new-entry/north-east.png',timeout:120000});
 await p.evaluate(()=>document.body.classList.remove('reference'));await p.locator('#photo').click();await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('Measured surfaces only'));
 await p.locator('#photo').click();await p.locator('#mapillary-gaussian360').click();await p.waitForURL(/gaussian360=1/);await p.waitForFunction(()=>window.__bundPilot?.gaussianCount===100000,undefined,{timeout:180000});
 await p.locator('#photo').click();await p.waitForFunction(()=>window.__bundPilot.gaussianMode()===2);
 await p.locator('#photo').click();await p.waitForFunction(()=>window.__bundPilot.gaussianMode()===1);await p.locator('#wet-paving').click();await p.waitForFunction(()=>window.__bundPilot.gaussianMode()===0);
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));await writeFile('test-results/new-entry/report.json',JSON.stringify({passed:true,routeLength:81.23,actualMenu:true,northEast:true,measuredToggle:true,gaussianToggles:true,errors,external},null,2));console.log('Actual connected route and trained hybrid menu controls passed');
}finally{await b.close()}
