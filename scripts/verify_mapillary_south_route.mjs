import {chromium} from '@playwright/test';import {mkdir,readFile,writeFile} from 'node:fs/promises';import path from 'node:path';import {pathToFileURL} from 'node:url';
const m=JSON.parse(await readFile('data/reconstruction/mapillary-route-south.json','utf8')),out='test-results/mapillary-south-route';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:720,height:440}}),err=[],ext=[],records=[];
 p.on('pageerror',e=>{err.push(e.message);console.error(e.message)});p.on('console',e=>{if(e.type()==='error'){err.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?mapillaryRoute=1&extended=1&capture=1',{timeout:180000});
 await p.waitForFunction(()=>window.__bundRoute?.extended===true,undefined,{timeout:180000});
 const initial=await p.evaluate(()=>window.__bundRoute.stats());if(initial.trainIds.length!==37||m.wholeHoldoutIds.some(id=>initial.trainIds.includes(id)))throw Error('Training split changed');
 const nav=await p.evaluate(()=>{const r=window.__bundRoute,a=r.anchors;let count=0,maxStep=0,last=null;for(let z=a[0].z;z>=a.at(-1).z;z-=.1){const v=r.clampWalk(a[0].x,z);if(last)maxStep=Math.max(maxStep,last.distanceTo(v));last=v;count++;if(Math.abs(v.y-r.groundY(v.x,v.z)-1.68)>1e-6)throw Error('Bad floor')}return {count,maxStep,span:r.span}});
 if(nav.span<127||nav.count<1270||nav.maxStep>.35)throw Error('Broken navigation '+JSON.stringify(nav));
 for(const [i,dir] of [[0,[-1,-.055,.04]],[4,[1,-.055,0]],[8,[0,-.055,-1]],[13,[-1,-.055,0]],[14,[0,-.055,1]],[22,[-1,-.055,0]],[36,[1,-.055,0]]]){
  await p.evaluate(async({i,dir})=>{const r=window.__bundRoute;r.eye(true);r.select(i);r.direction(...dir);await r.prepare();document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';r.render()},{i,dir});
  const stat=await p.evaluate(()=>window.__bundRoute.stats());if(stat.resident>6||stat.pending||stat.error||stat.triangles.some(n=>n<100))throw Error(JSON.stringify(stat));
  const file=out+'/station-'+i+'.png';await p.screenshot({path:file,timeout:120000});records.push({i,stat,file});console.log('station',i,stat.resident);
 }
 await p.evaluate(async()=>{const r=window.__bundRoute;r.select(7);r.direction(-1,-.04,0);r.measured(true);await r.prepare();r.render()});await p.screenshot({path:out+'/measured-only.png',timeout:120000});
 const final=await p.evaluate(()=>window.__bundRoute.stats());if(err.length||ext.length||final.evictions<1)throw Error(JSON.stringify({err,ext,final}));
 await writeFile(out+'/report.json',JSON.stringify({nav,initial,final,records,errors:err,externalRequests:ext,limits:'New south block measured static meshes, ground and inferred fallback; trained field restricted to original 81m.'},null,2)+'\n');console.log('127m connected source cache, navigation, and measured-only checks passed');
}finally{await b.close()}
