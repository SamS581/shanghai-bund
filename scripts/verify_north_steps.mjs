import {chromium} from '@playwright/test';import {mkdir,readFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const data=JSON.parse(await readFile('data/reconstruction/promenade-photos-sfm.json','utf8'));const v=data.views.find(q=>q.name==='010.jpg');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:920,height:620}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['flat','raised','night']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&northDeck=1&quality=low&crowd=off'+(mode==='flat'?'&flatDeck=1&bundCenter=off':mode==='night'?'&weather=night':''));
  await p.waitForFunction(()=>!!window.__bund?.deckStats()?.planters,undefined,{timeout:180000});
  const stats=await p.evaluate(()=>({...window.__bund.deckStats(),tower:window.__bund.bundCenterStats?.()}));console.log(mode,stats);
  if(mode==='flat'&&stats.raised||mode!=='flat'&&(!stats.raised||stats.steps!==7||stats.dividers!==8||stats.tower?.height!==198.9))throw Error(JSON.stringify(stats));
  await p.evaluate(({v,f})=>{const {camera,step}=window.__bund;camera.position.fromArray(v.camera);camera.up.fromArray(v.up);camera.lookAt(camera.position.x+v.forward[0],camera.position.y+v.forward[1],camera.position.z+v.forward[2]);camera.fov=f;camera.updateProjectionMatrix();step();document.body.classList.add('reference');},{v,f:2*Math.atan(data.sourceHeight/(2*data.cameraParams[0]))*180/Math.PI});
  await p.screenshot({path:'test-results/northsteps-'+mode+'-photo.png',timeout:120000});
  await p.evaluate(()=>{const {camera,step}=window.__bund;camera.position.set(21.8,1.68,-280);camera.up.set(0,1,0);camera.lookAt(9,1.9,-266);camera.fov=62;camera.updateProjectionMatrix();step();});
  await p.screenshot({path:'test-results/northsteps-'+mode+'-lower.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six offline terrace views passed.')
}finally{await browser.close()}
