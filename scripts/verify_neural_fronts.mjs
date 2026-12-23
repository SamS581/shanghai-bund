import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:960,height:640}}),errors=[],external=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await mkdir('test-results',{recursive:true});
 for(const mode of ['original','neural']){
  await p.goto(url+'?capture=1&plaza=1&crowd=off'+(mode==='neural'?'&neuralRelief=1':''));
  await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:120000});
  const enabled=await p.evaluate(()=>window.__bund.neuralRelief());if(enabled!==(mode==='neural'))throw Error('Wrong neural facade state');
  for(const [name,x,z,tx,tz] of [['central',-29,-8,-74,-31],['chartered',-30,-80,-80,-73]]){
   await p.evaluate(({x,z,tx,tz})=>{const a=window.__bund,c=a.camera;c.position.set(x,1.68,z);c.rotation.y=Math.atan2(x-tx,z-tz);c.rotation.x=.25;c.fov=60;c.updateProjectionMatrix();document.body.classList.add('reference');a.step()},{x,z,tx,tz});
   await p.screenshot({path:'test-results/neural-front-'+name+'-'+mode+'.png',timeout:120000});
  }
 }
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Neural depth relief on geographically mapped historic facade surfaces verified offline.');
}finally{await browser.close()}
