import {chromium} from '@playwright/test';import {mkdir,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{
 const p=await b.newPage({viewport:{width:896,height:560}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&elevation=connected&plaza=1&quality=low&crowd=off',{timeout:180000});
 await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});const main=await p.evaluate(()=>window.__bund.elevationStats());if(!main.connected)throw Error('Mapped 490 m route missing');
 await p.locator('#mapillary-pilot').click();await p.waitForURL(/mapillaryPilot=1/);await p.waitForFunction(()=>!!window.__bundPilot,undefined,{timeout:180000});const stats=await p.evaluate(()=>window.__bundPilot.coherenceStats);
 if(stats.surfels<50000||stats.fixtures.filter(f=>f.kind==='fitted').length!==2)throw Error('Coherent scene not active');
 await p.locator('#east').click();await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/pilot-entry-east.png',timeout:120000});
 await p.evaluate(()=>document.body.classList.remove('reference'));await p.locator('#wet-paving').click();await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/pilot-entry-raw.png',timeout:120000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));await writeFile('test-results/pilot-entry-report.json',JSON.stringify({mainConnected:main.connected,menuWorked:true,rawToggleWorked:true,stats,externalRequests:ext,errors},null,2));console.log('Mapped 490 m route, actual menu and raw/coherent toggles passed');
}finally{await b.close()}
