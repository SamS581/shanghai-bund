import {chromium} from '@playwright/test';import {readFile,writeFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const m=JSON.parse(await readFile('data/reconstruction/mapillary-route-384.json','utf8')),sky=JSON.parse(await readFile('data/reconstruction/mapillary-286-skyline-gaussian-split.json','utf8')),out='test-results/mapillary-384';await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:720,height:440}}),err=[],ext=[],records=[];p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error'){err.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?mapillaryRoute=1&extended=1&farSouth=1&nextSouth=1&nextNorth=1&capture=1',{timeout:240000});
 await p.waitForFunction(()=>window.__bundRoute?.nextNorth===true,undefined,{timeout:240000});
 console.log('384 m route loaded');
 const initial=await p.evaluate(()=>({stats:window.__bundRoute.stats(),foreground:window.__bundRoute.foregroundCount,indexed:window.__bundRoute.foregroundIndexed,sky:window.__bundRoute.skylineCount}));
 if(initial.stats.trainIds.length!==111||m.wholeHoldoutIds.some(id=>initial.stats.trainIds.includes(id))||initial.foreground!==465116||initial.sky!==205000||!initial.indexed)throw Error('Invalid split or model '+JSON.stringify(initial));
 const nav=await p.evaluate(()=>{const r=window.__bundRoute,a=r.anchors;let count=0,maxStep=0,last=null,minRail=1e9;for(let z=a[0].z;z>=a.at(-1).z;z-=.1){const v=r.clampWalk(a[0].x,z);if(last)maxStep=Math.max(maxStep,last.distanceTo(v));last=v;count++;minRail=Math.min(minRail,r.edgeX(z)-v.x);if(Math.abs(v.y-r.groundY(v.x,v.z)-1.68)>1e-6)throw Error('Bad floor')}return {count,maxStep,minRail,span:r.span}});
 if(nav.span<383||nav.count<3830||nav.maxStep>.4||nav.minRail<.1)throw Error('Navigation or rail clearance '+JSON.stringify(nav));
 for(const [i,dir] of [[0,[-1,-.055,.04]],[25,[1,-.055,0]],[60,[0,-.055,-1]],[82,[-1,-.055,0]],[86,[-1,-.055,0]],[99,[0,-.055,1]],[110,[1,-.055,0]]]){
   await p.evaluate(async({i,dir})=>{const r=window.__bundRoute;r.eye(true);r.select(i);r.direction(...dir);await r.prepare();document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},{i,dir});
   const stat=await p.evaluate(()=>window.__bundRoute.stats());if(stat.resident>6||stat.pending||stat.error||stat.triangles.some(n=>n<100))throw Error(JSON.stringify(stat));
   const file=out+'/station-'+i+'.png';await p.screenshot({path:file,timeout:120000});records.push({i,stat,file});console.log('station',i,stat.resident);
 }
 await p.setViewportSize({width:640,height:640});const chosen=sky.heldoutCameras.filter(q=>q.C[2]>103.63).slice(0,3);
 for(const q of chosen){
  await p.evaluate(q=>{const r=window.__bundRoute;r.eye(false);r.place(...q.C);r.direction(...q.directionWorld);r.camera.fov=72;r.camera.updateProjectionMatrix();r.skylineOnly(true);r.render()},q);
  const file=out+'/held-'+q.id+'-optimized.png';await p.screenshot({path:file,timeout:120000});records.push({id:q.id,file});console.log('skyline holdout',q.id);
 }
 await p.setViewportSize({width:720,height:440});
 await p.evaluate(async()=>{const r=window.__bundRoute;r.skylineOnly(false);r.eye(true);r.select(27);r.direction(-1,-.04,0);r.measured(true);await r.prepare();r.render()});await p.screenshot({path:out+'/measured-only.png',timeout:120000});
 const final=await p.evaluate(()=>window.__bundRoute.stats());if(err.length||ext.length||final.evictions<1)throw Error(JSON.stringify({err,ext,final}));
 await writeFile(out+'/report.json',JSON.stringify({nav,initial,final,records,errors:err,externalRequests:ext,limits:'384m route; separate 286m trained models, untrained new south stereo; rail approximate, not surveyed.'},null,2)+'\n');console.log('384m route, trained skyline holdout, measured-only and bounded source cache checks passed');
}finally{await browser.close()}
