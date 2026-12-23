import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import {mkdir} from 'node:fs/promises';import path from 'node:path';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
const p=await browser.newPage({viewport:{width:920,height:620}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
for(const [style,settings] of [['old','photoWaterfront=off'],['new',''],['night','weather=night']]){
 await p.goto(url+'?capture=1&realism=1&quality=low&crowd=off&'+settings);await p.waitForFunction(()=>window.__bund?.waterfrontStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
 const stat=await p.evaluate(()=>window.__bund.waterfrontStats());console.log(style,stat);
 if(style!=='old'&&(!stat||stat.piers<100||stat.slantedSupports<500||stat.lamps<25)||style==='old'&&stat)throw Error(JSON.stringify(stat));
 for(const [k,heading] of [['river',-Math.PI/2],['along',.10]]){
   await p.evaluate(({heading})=>{const {camera,step}=window.__bund;camera.rotation.set(-.05,heading,0,'YXZ');step();document.body.classList.add('reference');},{heading});
   await p.screenshot({path:'test-results/waterfront-'+style+'-'+k+'.png',timeout:120000});
 }
}
if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('6 offline waterfront views passed.')
}finally{await browser.close()}
