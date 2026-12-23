import {chromium} from '@playwright/test';import {mkdir,writeFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});
try{const page=await browser.newPage({viewport:{width:960,height:640}}),errs=[],ext=[];page.on('pageerror',e=>{errs.push(e.message);console.log(e.message)});page.on('console',e=>{if(e.type()==='error')console.log(e.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 await page.goto(pathToFileURL(path.resolve(process.argv[2]||'dist/shanghai-bund-preview.html')).href+'?mapillaryCorridor=1&capture=1');
 await page.waitForFunction(()=>!!window.__bundCorridor,undefined,{timeout:120000});console.log('stats',await page.evaluate(()=>window.__bundCorridor.stats));
 const results=[];
 for(const [name,offset,direction,exclude,diag] of [
 ['anchor-bund',[0,0,0],[-1,.02,.5],-1,false],['anchor-pudong',[0,0,0],[1,.02,-.1],-1,false],
 ['translated-bund',[1,0,-2.6],[-1,.02,.5],-1,false],['translated-pudong',[1,0,-2.6],[1,.02,-.1],-1,false],
 ['translated-north',[1,0,-2.6],[.1,-.06,-1],-1,false],['translated-south',[1,0,-2.6],[-.1,-.06,1],-1,false],
 ['translated-diagnostic',[1,0,-2.6],[-1,.02,.5],-1,true],
 ['heldout-bund',[0,0,0],[-1,.02,.5],1,false],['heldout-pudong',[0,0,0],[1,.02,-.1],1,false],
 ['heldout-north',[0,0,0],[.1,-.06,-1],1,false],['heldout-diagnostic',[0,0,0],[-1,.02,.5],1,true],['old-only-bund',[1,0,-2.6],[-1,.02,.5],-1,false],['old-only-pudong',[1,0,-2.6],[1,.02,-.1],-1,false]]){
  const r=await page.evaluate(({offset,direction,exclude,diag,name})=>{const v=window.__bundCorridor;v.select(1);v.camera.position.add({x:offset[0],y:offset[1],z:offset[2]});v.direction(...direction);v.exclude(exclude);v.diagnostic(diag);v.originalOnly?.(name.startsWith('old-only'));document.body.classList.add('reference');v.render();return{position:v.camera.position.toArray(),matrix:v.camera.matrixWorld.elements,projection:v.camera.projectionMatrix.elements};},{offset,direction,exclude,diag,name});
  await page.screenshot({path:'test-results/corridor-'+name+'.png'});results.push({name,...r});console.log(name);
 }
 await writeFile('test-results/corridor-camera-poses.json',JSON.stringify(results,null,2));if(errs.length||ext.length)throw Error(JSON.stringify({errs,ext}));console.log('Thirteen offline corridor renders passed');
}finally{await browser.close()}
