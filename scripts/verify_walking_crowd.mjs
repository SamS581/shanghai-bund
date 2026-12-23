import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const b=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const p=await b.newPage({viewport:{width:760,height:520}}),errors=[],external=[];p.on('pageerror',e=>{errors.push(e.message);console.error('PAGEERR',e.message)});p.on('console',m=>{if(m.type()==='error'||m.type()==='warning')console.log(m.type(),m.text().slice(0,500))});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
await mkdir('test-results',{recursive:true});
try{
 await p.goto(pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href+'?capture=1&freeCapture=1&realism=1&quality=low&groundCapture=1');
 await p.waitForFunction(()=>window.__bund?.walkingCrowdStats()?.count>0,undefined,{timeout:180000});
 const start=await p.evaluate(()=>{const {walkingCrowdStats,promenadeGroundStats,photoClouds}=window.__bund;return {crowd:walkingCrowdStats(),ground:promenadeGroundStats(),clouds:photoClouds()}});
 console.log('initial',start.crowd.count,start.crowd.active,start.crowd.lod,start.ground,start.clouds);
 if(start.crowd.count!==22||start.crowd.lod!=='lod2'||!start.ground||!start.clouds)throw Error(JSON.stringify(start));
 const view=await p.evaluate(()=>{const {camera,step,walkingCrowdStats}=window.__bund;step();const stats=walkingCrowdStats();const q=stats.positions.find(x=>x[2]&&x[1]>camera.position.z)??stats.positions.find(x=>x[2]);camera.position.set(q[0]+1.6,1.68,q[1]-3.8);camera.up.set(0,1,0);camera.lookAt(q[0],1.05,q[1]);camera.fov=65;camera.updateProjectionMatrix();step();document.body.classList.add('reference');return {q,camera:[camera.position.x,camera.position.y,camera.position.z]}});
 console.log('close walker',view);await p.screenshot({path:'test-results/walking-crowd-first.png',timeout:120000});
 const finish=await p.evaluate(()=>{const {step,walkingCrowdStats}=window.__bund;let prior=walkingCrowdStats();for(let i=0;i<10;i++)step();return {prior,after:walkingCrowdStats()}});
 let dist=finish.after.positions.map((x,i)=>Math.hypot(x[0]-finish.prior.positions[i][0],x[1]-finish.prior.positions[i][1])).filter(x=>x<10);
 console.log('motion',Math.min(...dist),Math.max(...dist));
 if(!dist.some(x=>x>.4)||finish.after.active<1)throw Error('No measurable walker movement');
 await p.screenshot({path:'test-results/walking-crowd-second.png',timeout:120000});
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));console.log('Offline rigged crowd, ground tiles, clouds and animation motion passed.');
}finally{await b.close()}
