import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {customsLimits,walkCustoms} from '../src/navigation.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 for(const z of [108,119,130]){
  const b=customsLimits(z);if(b.maxX-b.minX<2)throw Error('Invalid sidewalk');
  for(let yaw of [0,Math.PI/2,Math.PI,3*Math.PI/2]){
   let p={x:(b.minX+b.maxX)/2,z};
   for(let i=0;i<400;i++){p=walkCustoms(p,yaw,1,.5,.05);const k=customsLimits(p.z);if(p.x<k.minX-.001||p.x>k.maxX+.001||p.z<108||p.z>130)throw Error('Walk outside portico sidewalk');}
  }
 }
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['old','video']){
  await p.goto(url+'?capture=1&crowd=off&customsClose=1'+(mode==='old'?'&customsPortico=off':''));
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Customs House local sidewalk'),undefined,{timeout:120000});
  for(const [name,z,x] of [['front',119,-44.6],['oblique',124,-46.5]]){
   await p.evaluate(({x,z})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(x+54.5,z-119);c.rotation.x=.26;c.fov=67;c.updateProjectionMatrix();document.body.classList.add('reference');s.step();},{x,z});
   await p.screenshot({path:'test-results/customs-'+mode+'-'+name+'.png',timeout:120000});
  }
  console.log(mode,'both close-up views rendered');
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Local sidewalk bounds and four offline portico views passed.');
}finally{await browser.close()}
