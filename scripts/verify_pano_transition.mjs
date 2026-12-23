import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{const p=await browser.newPage({viewport:{width:1000,height:667}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-portable.html')).href;
 await p.goto(url+'?capture=1&crowd=off');await p.waitForFunction(()=>window.__bund?.deckStats,undefined,{timeout:180000});
 await p.getByRole('button',{name:'Local photographic plaza'}).evaluate(b=>b.click());await p.waitForFunction(()=>window.__bundlePanorama?.stats?.layered,undefined,{timeout:180000});
 await p.getByRole('button',{name:'Return to mapped route'}).evaluate(b=>b.click());await p.waitForFunction(()=>window.__bund?.deckStats&&document.querySelector('#status').textContent.includes('122 m'),undefined,{timeout:180000});
 const q=await p.evaluate(()=>window.__bund.camera.position.toArray());if(Math.abs(q[2]+220)>1||errors.length||ext.length)throw Error(JSON.stringify({q,errors,ext}));console.log('Main scene to photo-plaza and mapped return passed.',q);
}finally{await browser.close()}
