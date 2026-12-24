import {chromium} from '@playwright/test';import {mkdir,readFile,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-gaussian-360-browser.json','utf8')),split=JSON.parse(await readFile('data/reconstruction/mapillary-gaussian-360-split.json','utf8'));
const out='test-results/gaussian-360';await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const page=await b.newPage({viewport:{width:640,height:400},deviceScaleFactor:1}),errors=[],external=[],records=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}});page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await page.goto(url+'?mapillaryPilot=1&gaussian360=1&capture=1',{timeout:180000});await page.waitForFunction(()=>window.__bundPilot?.gaussianCount>0,undefined,{timeout:180000});
 const stats=await page.evaluate(()=>({count:window.__bundPilot.gaussianCount,mode:window.__bundPilot.gaussianMode(),ids:window.__bundPilot.trainIds}));
 if(stats.count!==meta.model.count||stats.ids.length!==10||stats.mode!==1)throw Error('Shared model not active');
 const held=split.heldoutCameras.filter(q=>q.photoId===split.heldoutCameras[4].photoId);
 for(const q of held){
  for(const mode of [0,1,2]){
   await page.evaluate(({q,mode})=>{const a=window.__bundPilot;a.eye(false);a.place(...q.C);a.direction(...q.directionWorld);a.gaussian(mode);document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';a.render()},{q,mode});
   const file=out+'/'+q.sector+'-'+mode+'.png';await page.screenshot({path:file,timeout:120000});records.push({sector:q.sector,mode,file});console.log('render',q.sector,mode);
  }
 }
 // A translated orbit: both height and lateral position change, full heading
 // continuity is handled by one shared field, not separate view cross-fades.
 for(const [i,dir] of [[0,[-1,-.08,.2]],[1,[.75,-.06,-.65]],[2,[.05,-.06,1]]]){
  await page.evaluate(({dir,i})=>{const a=window.__bundPilot;a.eye(true);const p=a.anchors[4+i];const q=a.clampWalk(p.x+1.1,p.z-1.2);a.place(q.x,q.y,q.z);a.direction(...dir);a.gaussian(1);a.render()},{dir,i});
  const file=out+'/translated-'+i+'.png';await page.screenshot({path:file,timeout:120000});records.push({translated:i,file});console.log('translated',i);
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 await writeFile(out+'/report.json',JSON.stringify({stats,records,errors,external,limits:'Actual offline WebGL. The hybrid retains photographic fallback and inferred physical fixture geometry; not a complete measured scene.'},null,2)+'\n');console.log('All hybrid comparisons and translated probes passed')
}finally{await b.close()}
