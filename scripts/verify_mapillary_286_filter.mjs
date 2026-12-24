import {chromium} from '@playwright/test';import {readFile,writeFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const out='test-results/mapillary-286-final';await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try {
 const p=await browser.newPage({viewport:{width:720,height:440}}),err=[],ext=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error')err.push(e.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const file=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(file+'?mapillaryRoute=1&extended=1&farSouth=1&capture=1',{timeout:240000});
 await p.waitForFunction(()=>window.__bundRoute?.farSouth&&window.__bundRoute.foregroundCount===365116&&window.__bundRoute.skylineCount===155000,undefined,{timeout:240000});
 console.log('208m trained entry loaded');
 await p.locator('#weather').click();await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('trained foreground'),undefined,{timeout:60000});console.log('Foreground toggle passed');
 await p.locator('#owner-layer').click({timeout:120000});await p.waitForFunction(()=>window.__bundRoute?.nextSouth===true&&window.__bundRoute.stats().trainIds.length===84,undefined,{timeout:240000});console.log('286m actual menu loaded');
 await p.evaluate(async()=>{const r=window.__bundRoute;r.eye(true);r.select(8);r.direction(1,-.055,0);await r.prepare();document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()});
 await p.screenshot({path:out+'/rail-coherent.png',timeout:120000});const stats=await p.evaluate(()=>window.__bundRoute.stats());
 if(stats.resident>6||stats.error||stats.triangles.reduce((a,b)=>a+b,0)<=stats.displayTriangles.reduce((a,b)=>a+b,0))throw Error(JSON.stringify(stats));
 await p.evaluate(()=>{const r=window.__bundRoute;r.measured(true);r.render()});await p.screenshot({path:out+'/rail-measured.png',timeout:120000});console.log('Coherent vs measured rail passed');
 await p.evaluate(async()=>{const r=window.__bundRoute;r.measured(false);r.select(25);r.direction(-1,-.055,0);await r.prepare();r.render()});await p.screenshot({path:out+'/seam.png',timeout:120000});
 const nav=await p.evaluate(()=>{const r=window.__bundRoute,a=r.anchors;let n=0,last=null,maxStep=0,minRail=1e9;for(let z=a[0].z;z>=a.at(-1).z;z-=.1){const p=r.clampWalk(a[0].x,z);if(last)maxStep=Math.max(maxStep,p.distanceTo(last));minRail=Math.min(minRail,r.edgeX(z)-p.x);last=p;n++;}return{n,maxStep,minRail,span:r.span}});
 if(nav.n<2860||nav.maxStep>.4||nav.minRail<.1||err.length||ext.length)throw Error(JSON.stringify({nav,err,ext}));
 await writeFile(out+'/report.json',JSON.stringify({nav,stats,errors:err,externalRequests:ext,actualMenu:true,coherentFilter:true,measuredOriginal:true},null,2)+'\n');console.log('Final offline menu, filter, measured mode, seam and navigation passed');
}finally{await browser.close()}
