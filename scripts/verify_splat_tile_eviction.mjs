import {chromium} from '@playwright/test';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {readFile,writeFile} from 'node:fs/promises';
const folder=process.argv[2],out=process.argv[3]??'tile-eviction.json';
const meta=JSON.parse(await readFile(resolve(folder,'tile-manifest.json'),'utf8'));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}});const errors=[],net=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#folder').setInputFiles(resolve(folder));await page.waitForFunction(()=>bundQuality.ready()&&bundQuality.tileStats()?.pending===0,{},{timeout:120000});
 await page.evaluate(()=>bundQuality.setDiagnostic());
 const first=meta.routePointsM[0].map((v,i)=>v-meta.sceneOriginM[i]),last=meta.routePointsM.at(-1).map((v,i)=>v-meta.sceneOriginM[i]);
 await page.evaluate(p=>bundQuality.setPosition(p),first);await page.waitForFunction(()=>bundQuality.tileStats().pending===0);
 const start=await page.evaluate(()=>bundQuality.tileStats());
 await page.evaluate(p=>bundQuality.setPosition(p),last);await page.waitForFunction(()=>bundQuality.tileStats().pending===0);
 const end=await page.evaluate(()=>bundQuality.tileStats());
 const report={start,end,errors,networkRequests:net};await writeFile(resolve(out),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
 if(start.near!==3||end.near!==3||!start.ids.includes('near-00')||end.ids.includes('near-00')||!end.ids.includes('near-03')||!end.ids.includes('shared-far')||errors.length||net.length)throw Error('Eviction test failed');
}finally{await browser.close()}
