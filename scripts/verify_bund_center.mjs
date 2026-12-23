import {chromium} from '@playwright/test';import {readFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const data=JSON.parse(await readFile('data/reconstruction/promenade-photos-sfm.json','utf8'));const v=data.views.find(q=>q.name==='000.jpg');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
const p=await browser.newPage({viewport:{width:740,height:555}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
await mkdir('test-results',{recursive:true});
try{
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 for(const mode of ['old','new']){
  await p.goto(url+'?capture=1&freeCapture=1&realism=1&northDeck=1&quality=low&crowd=off'+(mode==='old'?'&bundCenter=off':''));
  await p.waitForFunction(()=>window.__bund?.bundCenterStats,undefined,{timeout:180000});
  const stats=await p.evaluate(()=>window.__bund.bundCenterStats());console.log(mode,stats);if(mode==='old'&&stats||mode==='new'&&stats?.petals!==16)throw Error('tower toggle');
  await p.evaluate(({v})=>{const {camera,step}=window.__bund;camera.position.fromArray(v.camera);camera.up.set(0,1,0);camera.lookAt(-289.8,130,572.7);camera.fov=34;camera.updateProjectionMatrix();step();document.body.classList.add('reference');},{v});
  await p.screenshot({path:'test-results/bundcenter-'+mode+'.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('2 offline geographic Bund Center comparisons passed.');
}finally{await browser.close()}
