import {chromium} from '@playwright/test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await b.newPage({viewport:{width:1000,height:720}}),errors=[],external=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&realism=1&quality=low&crowd=off');
 await p.waitForFunction(()=>!!window.__bund?.realismStats(),undefined,{timeout:180000});
 const control=p.getByRole('button',{name:'Connected raised waterfront',exact:true});if(!await control.isVisible())throw Error('Connected waterfront control not visible');
 await control.click();
 await p.waitForFunction(()=>window.__bund?.elevationStats()?.connected===true,undefined,{timeout:180000});
 const stats=await p.evaluate(()=>({terrain:window.__bund.elevationStats(),planters:window.__bund.roadsidePlanterStats(),wall:window.__bund.connectedWallStats()}));
 if(stats.terrain.ownerWallSections<1||stats.planters.planters!==31||stats.wall.reliefCells!==365)throw Error(JSON.stringify(stats));
 if(!await p.getByRole('button',{name:'Return to original terrain'}).isVisible())throw Error('Return control not visible');
 if(errors.length||external.length)throw Error(JSON.stringify({errors,external}));
 console.log('Compact owner-photo connected mode controls passed',JSON.stringify(stats));
}finally{await b.close();}
