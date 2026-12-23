import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],requests=[];
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 p.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url())});
 await p.goto(pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href+'?capture=1&panoramaStudy=1');
 await p.waitForFunction(()=>window.__bundlePanorama&&document.querySelector('#status').textContent.includes('Single-view depth study'),undefined,{timeout:90000});
 await mkdir('test-results',{recursive:true});
 const stats=await p.evaluate(()=>window.__bundlePanorama.stats);
 if(stats.vertices!==513*257||stats.triangles!==512*256*2||stats.maxDepth<1000||stats.minDepth>2)throw Error(JSON.stringify(stats));
 for(const [look,button] of [['east','Pudong view'],['west','Historic Bund view']]){
  await p.getByRole('button',{name:button}).click();
  for(const [mode,offset] of [['anchor',0],['shift',1]]){
   await p.evaluate(({offset})=>{const s=window.__bundlePanorama;s.camera.position.set(offset,0,0);document.body.classList.add('reference');s.step()},{offset});
   await p.screenshot({path:'test-results/panorama-'+look+'-'+mode+'.png'});
   await p.evaluate(()=>document.body.classList.remove('reference'));
  }
 }
 await p.getByRole('button',{name:'Reset capture position'}).click();
 await p.keyboard.down('KeyW');
 await p.evaluate(()=>{for(let i=0;i<65;i++)window.__bundlePanorama.step()});
 await p.keyboard.up('KeyW');
 const radius=await p.evaluate(()=>window.__bundlePanorama.camera.position.length());
 if(Math.abs(radius-1.5)>.01||errors.length||requests.length)throw Error(JSON.stringify({radius,errors,requests}));
 console.log({stats,radius,errors,requests});
}finally{await browser.close()}
