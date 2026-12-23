import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {mkdir} from 'node:fs/promises';
import {flowerBounds,flowerLimits,walkFlower} from '../src/flowerWalk.js';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 for(const z of [135,180,235]){let l=flowerLimits(z),p={x:(l.minX+l.maxX)/2,z};if(l.maxX-l.minX<4)throw Error('lower walk width');for(let i=0;i<800;i++){p=walkFlower(p,i*.02,1,1,.05,true);l=flowerLimits(p.z);if(p.z<flowerBounds.minZ||p.z>flowerBounds.maxZ||p.x<l.minX-.001||p.x>l.maxX+.001)throw Error('walk outside flower corridor');}}
 const p=await browser.newPage({viewport:{width:1200,height:800}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;await mkdir('test-results',{recursive:true});
 await p.goto(url+'?capture=1&flowerClose=1&crowd=off&weather=overcast');await p.waitForFunction(()=>window.__bund?.flowerStats&&document.querySelector('#status').textContent.includes('lower promenade flower wall'),undefined,{timeout:120000});
 const st=await p.evaluate(()=>window.__bund.flowerStats());if(!st||st.segmentLength!==100||st.triangles<30000)throw Error(JSON.stringify(st));
 for(const [name,z,d,lookX,lookZ,h] of [['along',207,9,-3,-38,2.6],['oblique',178,5,3,-12,1.7],['close',180,2.3,3,0,1.45]]){
  const l=flowerLimits(z),x=l.maxX-d;
  await p.evaluate(({x,z,lookX,lookZ,h})=>{const s=window.__bund,c=s.camera;c.position.set(x,1.68,z);c.lookAt(c.position.clone().set(x+lookX,h,z+lookZ));c.fov=70;c.updateProjectionMatrix();document.body.classList.add('reference');s.step()},{x,z,lookX,lookZ,h});
  await p.screenshot({path:'test-results/flower-'+name+'.png',timeout:90000});
 }
 await p.goto(url+'?capture=1&crowd=off');await p.waitForFunction(()=>window.__bund?.flowerStats&&document.querySelector('#status').textContent.includes('Walkable 490 m'),undefined,{timeout:120000});if(await p.evaluate(()=>window.__bund.flowerStats()))throw Error('flower study should not alter default scene');
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log(st);console.log('Three flower-wall views, navigation and default 490 m route verified offline.');
}finally{await browser.close()}
