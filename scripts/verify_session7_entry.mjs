import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{const p=await b.newPage({viewport:{width:900,height:650}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.log(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&elevation=connected&plaza=1&quality=low&crowd=off');
 await p.waitForFunction(()=>!!window.__bund?.elevationStats(),undefined,{timeout:180000});
 const st=await p.evaluate(()=>window.__bund.elevationStats());if(!st.connected)throw Error('Existing 490 m mode missing');
 await p.locator('#mapillary-corridor').click();await p.waitForURL(/groundStable=1/);await p.waitForFunction(()=>!!window.__bundCorridor,undefined,{timeout:180000});
 const stats=await p.evaluate(()=>window.__bundCorridor.groundStats);console.log('actual entry',stats);if(!stats.enabled||stats.observedAreaM2<190||stats.stableGroundVertices<10000)throw Error('Pavement not integrated');
 for(const [name,dir] of [['north',[.1,-.33,-1]],['west',[-1,-.28,.2]],['south',[0,-.35,1]]]){
  await p.evaluate(dir=>{const v=window.__bundCorridor;v.select(1);v.camera.position.add({x:.6,y:0,z:-1.5});v.direction(...dir);document.body.classList.add('reference');v.render()},dir);
  await p.screenshot({path:'test-results/pavement-final-'+name+'.png',timeout:120000});console.log(name);
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Final compact build entry and three translated views passed');
}finally{await b.close()}
