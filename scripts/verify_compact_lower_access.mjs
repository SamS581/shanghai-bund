import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:1100,height:740}}),errors=[],ext=[];p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&quality=low&crowd=off');await p.waitForFunction(()=>window.__bund?.realismStats,undefined,{timeout:180000});
 const btn=p.locator('#flower-walk');if(!(await btn.isVisible())||(await btn.textContent())!=='Measured lower promenade')throw Error('New measured scene not reachable');
 await btn.click();await p.waitForFunction(()=>window.__bund?.flowerStats()?.reliefCells===365,undefined,{timeout:180000});
 const s=await p.evaluate(()=>({stats:window.__bund.flowerStats(),button:document.querySelector('#flower-walk').textContent,nav:document.querySelector('#status').textContent}));
 if(s.button!=='Return to upper waterfront'||!s.nav.includes('Walkable 100 m')||errors.length||ext.length)throw Error(JSON.stringify({s,errors,ext}));
 console.log('Visible compact control opens measured lower promenade with 365-cell relief, no external requests.',s);
}finally{await b.close()}
