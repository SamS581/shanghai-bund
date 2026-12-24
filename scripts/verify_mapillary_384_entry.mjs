import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {writeFile,mkdir} from 'node:fs/promises';
const out='test-results/mapillary-384';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:896,height:560}}),errors=[],externalRequests=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error')errors.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))externalRequests.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?mapillaryRoute=1&extended=1&farSouth=1&nextSouth=1&capture=1',{timeout:240000});await p.waitForFunction(()=>window.__bundRoute?.nextSouth&&window.__bundRoute.foregroundCount===465116&&window.__bundRoute.skylineCount===205000,undefined,{timeout:240000});
 console.log('286 m trained route ready');
 await p.locator('#weather').click();await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('trained foreground'),undefined,{timeout:60000});
 console.log('Learned foreground control passed');
 const btn=p.locator('#owner-layer');await btn.scrollIntoViewIfNeeded();if(!await btn.isVisible())throw Error('Extension button hidden');await btn.click({timeout:120000});
 await p.waitForFunction(()=>window.__bundRoute?.nextNorth===true&&window.__bundRoute.stats().trainIds.length===111,undefined,{timeout:240000});
 const stats=await p.evaluate(()=>({span:window.__bundRoute.span,stats:window.__bundRoute.stats()}));if(errors.length||externalRequests.length||stats.span<383||stats.stats.error)throw Error(JSON.stringify({errors,externalRequests,stats}));
 await writeFile(out+'/entry.json',JSON.stringify({actualMenu:true,trainedForegroundControl:true,extended:stats,errors,externalRequests},null,2)+'\n');console.log('Actual new 384 m menu navigation passed');
}finally{await b.close()}
