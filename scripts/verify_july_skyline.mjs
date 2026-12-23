import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['july']){
  await p.goto(url+'?capture=1&crowd=off'+'&skylineCapture=1&skylineJuly=1&weather=sunny');
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const stats=await p.evaluate(()=>window.__bund.skylineStats());
  if(!stats||stats.mode!=='july-stereo-surface'||stats.triangles<20000||stats.directSupport<.3)throw Error(JSON.stringify(stats));
  for(const [name,z] of [['capture',-53],['translation',-23],['wide',170]]){
   await p.evaluate(({z})=>{
    const s=window.__bund,c=s.camera;
    // All positions inside default river-side band. Use fixed skyline aim
    // toward the actual tower cluster, allowing source parallax to change.
    const x=z===170?25:4;c.position.set(x,1.68,z);
    c.rotation.y=Math.atan2(c.position.x-1050,c.position.z-50);c.rotation.x=.15;c.fov=57;c.updateProjectionMatrix();
    document.body.classList.add('reference');s.step();
   },{z});
   await p.screenshot({path:'test-results/july-'+mode+'-'+name+'.png',timeout:120000});
   const weight=await p.evaluate(()=>window.__bund.skylineStats().parallaxWeight());if(name==='capture'&&weight<.95||name==='wide'&&weight>.01)throw Error('Unexpected weight '+weight);console.log(name,weight);
   
  }
  console.log(mode,stats);
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Three July views with changing parallax weight rendered offline; no WebGL errors.');
}finally{await browser.close()}
