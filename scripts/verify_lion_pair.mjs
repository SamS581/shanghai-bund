import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {lionLimits,walkLion} from '../src/navigation.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 for(const z of [194,203,212]){const b=lionLimits(z);if(b.maxX-b.minX<2)throw Error('Invalid lion sidewalk');let p={z,x:(b.minX+b.maxX)/2};for(let i=0;i<400;i++){p=walkLion(p,0,1,1,.05,false,true);const c=lionLimits(p.z);if(p.z<194||p.z>212||p.x<c.minX-.001||p.x>c.maxX+.001)throw Error('walk bounds');}}
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],external=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 await p.goto(url+'?capture=1&lionStudy=1&southLion=1');await p.waitForFunction(()=>window.__bundLion&&document.querySelector('#status').textContent.includes('Reconstructed silhouette'),undefined,{timeout:120000});
 const stats=await p.evaluate(()=>window.__bundLion.stats);if(stats.hull_triangles<40000||stats.depth_carved_voxels<10000||stats.registered!==12)throw Error(JSON.stringify(stats));
 for(const i of [0,1,2,3]){await p.evaluate(i=>{const s=window.__bundLion;s.select(i);document.body.classList.add('reference');s.step();},i);await p.screenshot({path:'test-results/south-lion-orbit-'+i+'.png',timeout:90000});}
 await p.goto(url+'?capture=1&crowd=off&lionClose=1&southLion=1');await p.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('HSBC lion close-up'),undefined,{timeout:120000});
 const world=await p.evaluate(()=>window.__bund.lionStats());if(world.southTriangles!==stats.hull_triangles||world.triangles!==65020)throw Error('No mapped lion');await p.evaluate(()=>{document.body.classList.add('reference');window.__bund.step()});await p.screenshot({path:'test-results/south-lion-mapped.png',timeout:120000});
 await p.evaluate(()=>{const s=window.__bund,c=s.camera;c.position.set(-29.8,1.68,194);c.lookAt(c.position.clone().set(-43,2.8,190));c.fov=84;c.updateProjectionMatrix();s.step()});await p.screenshot({path:'test-results/lion-pair-mapped.png',timeout:120000});
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log(stats,world);console.log('Four orbit views, south lion and pair render offline, local bounds verified.');
}finally{await browser.close()}
