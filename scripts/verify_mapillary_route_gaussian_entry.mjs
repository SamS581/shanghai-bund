import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-route-gaussian-browser.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await browser.newPage({viewport:{width:640,height:400}}),errors=[],externalRequests=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))externalRequests.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await page.goto(url+'?capture=1&realism=1&elevation=connected&plaza=1&quality=low&crowd=off',{timeout:180000});
 await page.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});console.log('Mapped entry ready');
 await page.locator('#mapillary-route').click({timeout:180000});console.log('Clicked connected route');
 await page.waitForFunction(n=>window.__bundRoute?.foregroundCount===n,meta.model.count,{timeout:180000});
 console.log('Connected 81m route ready');await page.locator('#weather').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('trained foreground'));
 await page.locator('#wet-paving').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Learned shared foreground only'));
 await page.locator('#wet-paving').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('trained foreground'));
 await page.locator('#north').click();await page.waitForFunction(()=>Math.abs(window.__bundRoute.camera.position.z-window.__bundRoute.anchors.at(-1).z)<.001);
 await page.locator('#photo').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Measured surfaces only'));
 await page.locator('#photo').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('trained foreground'));
 const checks=await page.evaluate(()=>({count:window.__bundRoute.foregroundCount,span:window.__bundRoute.span,stats:window.__bundRoute.stats()}));
 console.log('All trained and measured controls passed');await page.locator('#southern-row').click({timeout:180000});
 await page.waitForFunction(()=>window.__bundRoute?.extended===true&&window.__bundRoute.stats().trainIds.length===37,undefined,{timeout:180000});
 const extended=await page.evaluate(()=>({span:window.__bundRoute.span,stats:window.__bundRoute.stats()}));
 if(extended.span<127||extended.stats.error)throw Error(JSON.stringify(extended));
 if(errors.length||externalRequests.length||checks.stats.resident>6||checks.stats.error)throw Error(JSON.stringify({errors,externalRequests,checks}));
 await mkdir('test-results/route-gaussian',{recursive:true});await writeFile('test-results/route-gaussian/entry.json',JSON.stringify({checks,extended,errors,externalRequests,actualMenu:true,learnedOnly:true,northernEnd:true,measuredOnly:true},null,2)+'\n');console.log('Actual menu and foreground, north, measured mode navigation passed');
}finally{await browser.close()}
