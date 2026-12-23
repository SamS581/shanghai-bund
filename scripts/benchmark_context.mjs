// Compare rendering loads for two locally built portable HTML versions.
// Usage: node scripts/benchmark_context.mjs BEFORE.html AFTER.html
import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const results=[];
 for(const [i,file] of process.argv.slice(2).entries()){
  const page=await browser.newPage({viewport:{width:800,height:450}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(file)).href+'?capture=1&quality=low'+(i===1&&process.env.QUERY_AFTER?'&'+process.env.QUERY_AFTER:''));
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  const views=[];
  for(const direction of ['Pudong','the Bund']){
   await page.getByRole('button',{name:'Look toward '+direction}).click();
   const data=await page.evaluate(()=>{
    const {renderer,step}=window.__bund,gl=renderer.getContext(),ext=gl.getExtension('WEBGL_debug_renderer_info');
    step();gl.finish();let samples=[];
    for(let i=0;i<3;i++){const start=performance.now();step();gl.finish();samples.push(performance.now()-start);}
    samples.sort((a,b)=>a-b);
    return {renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),triangles:renderer.info.render.triangles,calls:renderer.info.render.calls,medianMs:+samples[1].toFixed(1)};
   });
   views.push({direction,...data});
  }
  if(errors.length)throw Error(errors.join('\n'));
  results.push({file,views});console.error(JSON.stringify({file,views}));await page.close();
 }
 console.log(JSON.stringify(results,null,2));
}finally{await browser.close()}
