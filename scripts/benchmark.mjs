// Deterministic synchronous frame cost, not a typical real-time FPS benchmark.
// Requires installed dependencies and Playwright Chromium or CHROMIUM_PATH.
import {chromium} from '@playwright/test';
import {spawn} from 'node:child_process';
const port=4175,url='http://127.0.0.1:'+port;
const server=spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',String(port),'--strictPort'],{stdio:'ignore'});
let browser;
try{
 for(let i=0;i<100;i++){try{if((await fetch(url)).ok)break}catch{}await new Promise(r=>setTimeout(r,200));}
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 const page=await browser.newPage({viewport:{width:800,height:450}});
 const report={viewport:[800,450],repeats:3,results:[]};
 for(const quality of (process.env.QUALITY?[process.env.QUALITY]:['low','high'])){
  await page.goto(url+'/?capture=1&quality='+quality);
  await page.waitForFunction(()=>window.__bund&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:90000});
  const sample=await page.evaluate(()=>{
   const {renderer,step}=window.__bund,gl=renderer.getContext(),ext=gl.getExtension('WEBGL_debug_renderer_info');
   const vendor=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
   step();gl.finish();const t=[];
   for(let i=0;i<3;i++){const start=performance.now();step();gl.finish();t.push(performance.now()-start)}
   t.sort((a,b)=>a-b);
   return {renderer:vendor,medianMs:+t[1].toFixed(1),minMs:+t[0].toFixed(1),maxMs:+t[2].toFixed(1),calls:renderer.info.render.calls,triangles:renderer.info.render.triangles,geometries:renderer.info.memory.geometries,textures:renderer.info.memory.textures};
  });
  report.results.push({quality,...sample});console.error(JSON.stringify({quality,...sample}));
 }
 console.log(JSON.stringify(report,null,2));
}finally{
 if(browser)await browser.close();
 server.kill('SIGTERM');
}
