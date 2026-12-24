import {chromium} from '@playwright/test';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {mkdir,writeFile} from 'node:fs/promises';
import manifest from '../data/reconstruction/mapillary-highres-pilot-manifest.json' with {type:'json'};
const [model,out='quality-browser-test']=process.argv.slice(2);if(!model)throw Error('Usage: node scripts/verify_photoreal_viewer.mjs model.ply output');
await mkdir(out,{recursive:true});const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}});const errors=[],net=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#file').setInputFiles(resolve(model));
 await page.waitForFunction(()=>window.bundQuality?.ready(),{},{timeout:120000});
 await page.evaluate(()=>bundQuality.setDiagnostic());
 const hold=manifest.views.filter(v=>v.role==='holdout'&&v.pitch===0&&[0,180,240,300].includes(v.heading));
 const tests=[...hold.slice(0,4).map(v=>({name:v.name,offset:[0,0,0]})),{name:hold[2].name,offset:[.8,-.25,1.5]}];
 const results=[];
 for(let i=0;i<tests.length;i++){
   const q=tests[i];await page.evaluate(q=>bundQuality.pose(q.name,q.offset),q);
   await page.evaluate(()=>bundQuality.render());
   for(let j=0;j<4;j++){await page.waitForTimeout(350);await page.evaluate(()=>bundQuality.render());}
   const data=await page.evaluate(()=>bundQuality.snapshot());
   await writeFile(resolve(out,`${i}-${q.name.replace('.jpg','')}.png`),Buffer.from(data.split(',')[1],'base64'));
   results.push({...q,position:await page.evaluate(()=>bundQuality.position()),points:await page.evaluate(()=>bundQuality.count())});
 }
 const start=await page.evaluate(()=>bundQuality.position());await page.keyboard.down('w');for(let i=0;i<3;i++){await page.waitForTimeout(100);await page.evaluate(()=>bundQuality.tick())}await page.keyboard.up('w');const end=await page.evaluate(()=>bundQuality.position());const nav=Math.hypot(...end.map((x,i)=>x-start[i]));
 const report={results,navDistance:nav,errors,networkRequests:net};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
 if(!results.every(v=>v.points>0)||nav<.02||net.length||errors.length)throw Error('Quality viewer checks failed');
}finally{await browser.close()}
