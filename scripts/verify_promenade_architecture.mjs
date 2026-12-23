import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import {mkdir,readFile} from 'node:fs/promises';import path from 'node:path';
const data=JSON.parse(await readFile('data/reconstruction/promenade-photos-sfm.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:920,height:690}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const style of ['old','new']){
  await p.goto(url+'?capture=1&realism=1&northDeck=1&quality=low&crowd=off'+(style==='old'?'&promenadeArchitecture=off':''));
  await p.waitForFunction(()=>window.__bund?.promenadeArchitectureStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.promenadeArchitectureStats());console.log(style,stats);
  if(style==='new'&&(!stats||stats.bankEastInliers<1000||stats.bankNorthInliers<1000||stats.stereoViews!==5)||style==='old'&&stats)throw Error(JSON.stringify(stats));
  for(const [id,offset] of [['009.jpg',0],['011.jpg',0],['011.jpg',15]]){
   const v=data.views.find(q=>q.name===id);await p.evaluate(({v,offset,f})=>{
    const {camera,step}=window.__bund;camera.position.fromArray(v.camera);camera.position.z+=offset;camera.up.fromArray(v.up);camera.lookAt(camera.position.x+v.forward[0],camera.position.y+v.forward[1],camera.position.z+v.forward[2]);camera.fov=f;camera.updateProjectionMatrix();step();document.body.classList.add('reference');
   },{v,offset,f:2*Math.atan(data.sourceHeight/(2*data.cameraParams[0]))*180/Math.PI});
   await p.screenshot({path:'test-results/architecture-'+style+'-'+id.slice(0,3)+'-'+offset+'.png',timeout:120000});
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('6 offline architectural views passed.')
}finally{await browser.close()}
