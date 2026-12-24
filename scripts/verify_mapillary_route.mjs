import {chromium} from '@playwright/test';import {mkdir,readFile,writeFile} from 'node:fs/promises';import path from 'node:path';import {pathToFileURL} from 'node:url';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-route.json','utf8')),out='test-results/mapillary-route';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:640,height:400}}),err=[],ext=[],records=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error'){err.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const uri=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;await p.goto(uri+'?mapillaryRoute=1&capture=1',{timeout:180000});await p.waitForFunction(()=>!!window.__bundRoute,undefined,{timeout:180000});
 const initial=await p.evaluate(()=>window.__bundRoute.stats());if(initial.resident!==3||initial.trainIds.length!==23||meta.wholeHoldoutIds.some(id=>initial.trainIds.includes(id)))throw Error('Incorrect loaded route or split');
 const nav=await p.evaluate(()=>{const r=window.__bundRoute,a=r.anchors;let count=0,maxStep=0,last=null;for(let z=a[0].z;z>=a.at(-1).z;z-=.1){const p=r.clampWalk(a[0].x,z);if(last)maxStep=Math.max(maxStep,last.distanceTo(p));last=p;count++;if(Math.abs(p.y-r.groundY(p.x,p.z)-1.68)>1e-5)throw Error('Bad height')}return {count,maxStep,span:r.span}});
 if(nav.span<80||nav.count<800||nav.maxStep>.30)throw Error('Route continuity');
 // Sequential stations exercise the real lazy loader and cache eviction,
 // including both sides of the original -59m seam.
 for(const [i,dir,shot] of [[0,[1,-.04,0],true],[4,[-1,-.04,0],false],[7,[0,-.06,-1],true],[9,[-1,-.03,0],true],[12,[1,-.04,0],true],[15,[-1,-.05,.08],true],[18,[0,-.06,-1],false],[22,[0,-.06,1],true]]){
  await p.evaluate(async({i,dir})=>{const r=window.__bundRoute;r.eye(true);r.select(i);r.direction(...dir);await r.prepare();r.measured(false);document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},{i,dir});
  const stats=await p.evaluate(()=>window.__bundRoute.stats());if(stats.resident>6||stats.pending||stats.triangles.some(n=>n<100)||stats.error)throw Error('Streaming invalid '+JSON.stringify(stats));
  const file=out+'/station-'+i+'.png';if(shot)await p.screenshot({path:file,timeout:120000});records.push({i,stats,shot:shot?file:null});console.log('station',i,'resident',stats.resident,'loaded',stats.loadCount,'evicted',stats.evictions);
 }
 await p.evaluate(async()=>{const r=window.__bundRoute;r.eye(false);r.select(17);await r.prepare();r.measured(true);r.direction(-1,-.04,0);r.render()});await p.screenshot({path:out+'/measured-only.png',timeout:120000});
 const final=await p.evaluate(()=>window.__bundRoute.stats());if(final.evictions<1||final.loadCount<15||err.length||ext.length)throw Error(JSON.stringify({final,err,ext}));
 await writeFile(out+'/report.json',JSON.stringify({nav,initial,final,records,errors:err,externalRequests:ext,limits:'Walk navigation sampled on intended connected corridor; browser images are actual renders, texture fallback separate from measured triangles.'},null,2)+'\n');console.log('81 m connected route, measured-only, bounded cache, no network passed');
}finally{await b.close()}
