import {chromium} from '@playwright/test';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {mkdir,writeFile} from 'node:fs/promises';
import manifest from '../data/reconstruction/mapillary-highres-pilot-manifest.json' with {type:'json'};
const [model,folder,out='tile-browser-check']=process.argv.slice(2);
await mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}});const errors=[],net=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
const name=manifest.views.find(v=>v.role==='holdout'&&v.heading===240&&v.pitch===0).name;
async function capture(name,file){
 await page.evaluate(n=>bundQuality.pose(n),name);for(let i=0;i<4;i++){await page.waitForTimeout(250);await page.evaluate(()=>bundQuality.render())}
 const data=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,file),Buffer.from(data.split(',')[1],'base64'));
}
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#file').setInputFiles(resolve(model));await page.waitForFunction(()=>bundQuality.ready(),{},{timeout:120000});const single=await page.evaluate(()=>bundQuality.count());
 // Hide panels and use exact same camera for both screenshots.
 await page.evaluate(()=>bundQuality.setDiagnostic());await capture(name,'single.png');
 await page.locator('#folder').setInputFiles(resolve(folder));await page.waitForFunction(()=>bundQuality.tileStats()?.points===12000&&bundQuality.tileStats()?.pending===0,{},{timeout:120000});
 await capture(name,'streamed.png');
 const tiled=await page.evaluate(()=>bundQuality.tileStats());const start=await page.evaluate(()=>bundQuality.position());
 await page.keyboard.down('w');for(let i=0;i<3;i++){await page.waitForTimeout(100);await page.evaluate(()=>bundQuality.tick())}await page.keyboard.up('w');
 const end=await page.evaluate(()=>bundQuality.position()),y=await page.evaluate(()=>{const p=bundQuality.position();return bundQuality.eyeY(p[0],p[2])});
 const report={single,tiled,navHorizontalDistance:Math.hypot(end[0]-start[0],end[2]-start[2]),eyeHeightResidual:Math.abs(end[1]-y),errors,networkRequests:net};
 await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
 if(single!==12000||tiled.points!==12000||tiled.near!==2||report.navHorizontalDistance<.02||report.eyeHeightResidual>1e-6||errors.length||net.length)throw Error('Tile stream diagnostics failed');
}finally{await browser.close()}
