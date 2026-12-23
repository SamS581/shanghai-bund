import {chromium} from '@playwright/test';import {mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{const p=await b.newPage({viewport:{width:900,height:650}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.log(e.text())}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const mode of ['original','stabilized']){
  if(mode==='original')await p.goto(url+'?capture=1&mapillaryCorridor=1');else{await p.evaluate(()=>document.body.classList.remove('reference'));await p.locator('#connected-elevation').click();await p.waitForURL(/groundStable=1/);}
  await p.waitForFunction(()=>!!window.__bundCorridor,undefined,{timeout:180000});const stats=await p.evaluate(()=>window.__bundCorridor.groundStats);console.log(mode,stats);if(mode==='stabilized'&&(!stats.enabled||stats.observedAreaM2<190||stats.stableGroundVertices<10000))throw Error('Shared ground not integrated');
  for(const [name,dir,offset] of [['north',[.1,-.33,-1],[.6,0,-1.5]],['west',[-1,-.28,.2],[.6,0,-1.5]],['south',[0,-.35,1],[.6,0,-1.5]]]){
   await p.evaluate(({dir,offset})=>{const v=window.__bundCorridor;v.select(1);v.camera.position.add({x:offset[0],y:offset[1],z:offset[2]});v.direction(...dir);document.body.classList.add('reference');v.render()},{dir,offset});
   await p.screenshot({path:'test-results/pavement-'+mode+'-'+name+'.png',timeout:120000});console.log(mode,name);
  }
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six offline shared pavement views passed');
}finally{await b.close()}
