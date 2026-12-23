import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import {readFile,mkdir} from 'node:fs/promises';import path from 'node:path';
const data=JSON.parse(await readFile('data/reconstruction/promenade-photos-sfm.json','utf8'));const v=data.views.find(q=>q.name==='005.jpg');
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const p=await b.newPage({viewport:{width:800,height:600}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
await mkdir('test-results',{recursive:true});
try{
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['old','new']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off'+(mode==='old'?'&photoPlanters=off':''));
  await p.waitForFunction(()=>window.__bund?.photoPlanterStats,undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.photoPlanterStats());console.log(mode,stats);
  if(mode==='new'&&(!stats||stats.shrubs<70)||mode==='old'&&stats)throw Error(JSON.stringify(stats));
  await p.evaluate(({v,f})=>{const {camera,step}=window.__bund;camera.position.fromArray(v.camera);camera.position.y=1.68;camera.up.fromArray(v.up);camera.lookAt(camera.position.x+v.forward[0],camera.position.y+v.forward[1],camera.position.z+v.forward[2]);camera.fov=f;camera.updateProjectionMatrix();step();document.body.classList.add('reference');},{v,f:2*Math.atan(data.sourceHeight/(2*data.cameraParams[0]))*180/Math.PI});
  await p.screenshot({path:'test-results/planter-photo-'+mode+'.png',timeout:120000});
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(0,1.68,-70);camera.lookAt(-10,1.2,-48);camera.up.set(0,1,0);camera.updateProjectionMatrix();step();});await p.screenshot({path:'test-results/planter-walk-'+mode+'.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('4 offline promenade planter comparisons passed.');
}finally{await b.close()}
