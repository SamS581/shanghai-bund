import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{const p=await b.newPage({viewport:{width:1000,height:700}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.log(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&freeCapture=1&realism=1&quality=low&crowd=off&elevation=connected&plaza=1&weather=sunny&ownerLayer=1');
 await p.waitForFunction(()=>!!window.__bund?.ownerLayerStats(),undefined,{timeout:180000});
 for(const [i,z,x] of [[0,-146,12],[1,0,9],[2,116,20],[3,244,44]]){
  await p.evaluate(({z,x})=>{const {camera,step}=window.__bund;camera.position.set(x,5.25,z);camera.up.set(0,1,0);camera.lookAt(1050,195,-25);camera.fov=55;camera.updateProjectionMatrix();document.body.classList.add('reference');step()},{z,x});
  await p.screenshot({path:'test-results/owner-layer-'+i+'.png',timeout:120000});const st=await p.evaluate(()=>window.__bund.ownerLayerStats());console.log(st);if(st.views!==5||st.sourceSamples!==51077)throw Error('owner layer missing');
 }
 await p.evaluate(()=>{window.__bund.ownerLayerRaw(true);window.__bund.step()});await p.screenshot({path:'test-results/owner-layer-raw.png',timeout:120000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Five offline owner skyline layer views passed');
}finally{await b.close()}
