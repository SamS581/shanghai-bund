import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {walkCustoms,customsLimits} from '../src/navigation.js';
import data from '../data/reconstruction/customs-walk-dense.json' with {type:'json'};
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 for(const v of data.views){const b=customsLimits(v.camera[2],true);if(v.camera[0]<b.minX||v.camera[0]>b.maxX)throw Error('Capture outside extended sidewalk');}
 let q={x:-45,z:119};for(let i=0;i<600;i++){q=walkCustoms(q,Math.PI,1,0,.05,false,true);if(q.z>145||q.x<customsLimits(q.z,true).minX||q.x>customsLimits(q.z,true).maxX)throw Error('Out of bounds');}if(q.z<144)throw Error('Could not walk along the captured zone');
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 for(const mode of ['mapped','capture']){
  await p.goto(url+'?capture=1&crowd=off&customsClose=1'+(mode==='capture'?'&videoWalkOverlay=1':'&westSidewalk=off'));
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  if(mode==='capture'&&!(await p.evaluate(()=>window.__bund.videoOverlayStats()?.triangles>85000)))throw Error('No captured mesh');
  for(const i of [0,1,2]){
   const v=data.views[i];await p.evaluate(v=>{const s=window.__bund,c=s.camera;c.position.fromArray(v.camera);c.up.fromArray(v.up);c.lookAt(c.position.clone().add(c.position.clone().fromArray(v.forward)));c.fov=v.verticalFov;c.updateProjectionMatrix();document.body.classList.add('reference');s.step();},v);
   await p.screenshot({path:'test-results/video-context-'+mode+'-'+i+'.png',timeout:120000});
  }
  console.log(mode,'three views');
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Mapped and photographic video context renders; extended sidewalk bounded.');
}finally{await browser.close()}
