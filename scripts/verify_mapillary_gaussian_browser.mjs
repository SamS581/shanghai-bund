import {chromium} from '@playwright/test';import {mkdir,readFile,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-gaussian-browser.json','utf8')),split=JSON.parse(await readFile('data/reconstruction/mapillary-gaussian-training-split.json','utf8'));
const size=Math.round((meta.trainingResolution||split.resolution)*meta.trainingResolutionScale),out='test-results/mapillary-gaussian';
await mkdir(out,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:size,height:size},deviceScaleFactor:1}),errors=[],ext=[],records=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const uri=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;await p.goto(uri+'?capture=1&mapillaryGaussian=1',{timeout:120000});await p.waitForFunction(()=>!!window.__bundGaussian,undefined,{timeout:120000});
 const counts=await p.evaluate(()=>({counts:window.__bundGaussian.pointCounts,trainIds:window.__bundGaussian.trainIds}));if(counts.trainIds.length!==10||split.heldoutCameras.some(q=>counts.trainIds.includes(q.id)))throw Error('Training split changed');
 for(let i=0;i<3;i++)for(const model of ['initial','optimized']){
  await p.evaluate(({i,model})=>{const v=window.__bundGaussian;v.eye(false);v.select(i);v.model(model);document.body.classList.add('reference');document.querySelector('#attribution').style.display='none';v.render()},{i,model});const filename=`${out}/held-${split.heldoutCameras[i].id}-${model}.png`;await p.screenshot({path:filename,timeout:120000});records.push({i,model,file:filename});console.log('render',i,model);
 }
 for(const [i,x,z,eye] of [[0,.8,-1.5,false],[1,-1.3,2,true],[2,1.4,-1,true]]){
  await p.evaluate(({i,x,z,eye})=>{const v=window.__bundGaussian;v.eye(eye);v.select(i);const C=v.camera.position;C.x+=x;C.z+=z;v.model('optimized');v.direction(-1,-.04,.04);v.render()},{i,x,z,eye});await p.screenshot({path:`${out}/translated-${i}.png`,timeout:120000});console.log('translated',i,eye);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));
 await writeFile(out+'/browser-report.json',JSON.stringify({counts,size,records,translated:3,errors,externalRequests:ext,limits:'All holdout photos absent from browser bundle. Low-height/lateral views are visual probes, not ground truth. Browser renders actual fitted Gaussian parameters.'},null,2)+'\n');console.log('Six withheld views and three translated views passed');
}finally{await b.close()}
