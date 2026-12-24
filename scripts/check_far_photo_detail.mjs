import {chromium} from '@playwright/test';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [folder,farManifest,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const meta=JSON.parse(await readFile(farManifest,'utf8'));const h=meta.views.filter(v=>v.role==='holdout'),views=[h[0],h[Math.floor(h.length/2)],h.at(-1)];
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')console.error(m.text().slice(0,400))});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder));await page.waitForFunction(()=>bundQuality?.sceneStats()?.photoDetail?.ready&&bundQuality.ready(),{}, {timeout:180000});
 await page.evaluate(()=>bundQuality.setDiagnostic());const results=[];
 for(const v of views){
  await page.evaluate(async({v,fov})=>{await bundQuality.poseCalibrated(v,fov);bundQuality.setPhotoDetail(false);bundQuality.render()},{v,fov:meta.fovDegrees});
  for(let i=0;i<4;i++){await page.waitForTimeout(350);await page.evaluate(()=>bundQuality.render())}
  for(const b of [false,true]){
   await page.evaluate(b=>{bundQuality.setPhotoDetail(b);bundQuality.render()},b);await page.waitForTimeout(300);await page.evaluate(()=>bundQuality.render());
   const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,v.photoId+(b?'-detail.png':'-base.png')),Buffer.from(png.split(',')[1],'base64'));
  }
  const s=await page.evaluate(()=>bundQuality.sceneStats());if(!s.photoDetail.ready||s.photoDetail.resident!==4||s.photoDetail.pending!==0)throw Error('Detail cache invariant');results.push({id:v.photoId,stats:s});
 }
 const report={results,errors,network,method:'Full learned far field; reduced near-field subset. Exact wholly withheld calibrated cameras; baseline and candidate use same geometry.'};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length||network.length)throw Error('Browser errors');
}finally{await browser.close()}
