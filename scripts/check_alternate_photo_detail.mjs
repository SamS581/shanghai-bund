import {chromium} from 'playwright';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [html,folder,casesFile,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const cases=JSON.parse(await readFile(casesFile,'utf8'));const manifest=JSON.parse(await readFile(resolve(folder,'scene-manifest.json'),'utf8'));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,channel:process.env.CHROMIUM_PATH?undefined:process.env.BUND_BROWSER_CHANNEL||'msedge',headless:true,args:['--disable-dev-shm-usage','--use-gl=angle','--use-angle=d3d11','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')console.error(m.text().slice(0,400))});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve(html)).href);await page.locator('#folder').setInputFiles(resolve(folder));await page.waitForFunction(()=>bundQuality?.ready()&&bundQuality.sceneStats()?.loaded&&bundQuality.sceneStats()?.photoDetail?.ready,{}, {timeout:180000});await page.evaluate(()=>bundQuality.setDiagnostic());const results=[];
 for(const c of cases){
  await page.evaluate(async({view,fov,mode})=>{await bundQuality.poseCalibrated(view,fov);await bundQuality.setLighting(mode);await bundQuality.poseCalibrated(view,fov);bundQuality.setPhotoDetail(false);bundQuality.render()},c);
  for(let i=0;i<6;i++){await page.waitForTimeout(300);await page.evaluate(()=>bundQuality.render())}
  const before=await page.evaluate(()=>bundQuality.sceneStats());const allowed=new Set(manifest.lightingVariants[c.mode].farPhotoDetail.sources.map(q=>q.id));if(!before.photoDetail?.active.every(id=>allowed.has(id)))throw Error('Wrong lighting source type '+JSON.stringify(before));if(before.lightingMode!==c.mode||!before.photoDetail?.ready||before.photoDetail.resident!==4||before.photoDetail.pending!==0)throw Error('Layer not ready '+JSON.stringify(before));
  for(const enabled of [false,true]){
   await page.evaluate(b=>{bundQuality.setPhotoDetail(b);bundQuality.render()},enabled);await page.waitForTimeout(350);await page.evaluate(()=>bundQuality.render());const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,c.mode+'-'+c.view.photoId+(enabled?'-detail.png':'-base.png')),Buffer.from(png.split(',')[1],'base64'));
  }
  results.push({mode:c.mode,id:c.view.photoId,stats:await page.evaluate(()=>bundQuality.sceneStats())});
 }
 // One distant station must not falsely claim local observed detail.
 const far=await page.evaluate(async()=>{await bundQuality.station(bundQuality.routePath().length-1);bundQuality.setPhotoDetail(true);bundQuality.render();return bundQuality.sceneStats()});
 if(far.photoDetail?.ready)throw Error('Local detail did not disable outside its geographic bound');
 await page.evaluate(async()=>{await bundQuality.setLighting('dusk');bundQuality.render()});
 const report={results,far,errors,network,method:'Four independent alternate-lighting poses with actual full WebGL baseline/detail render; no training-image camera used. Local sweep radius 100 m; far station must disable detail; returned to dusk.'};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length||network.length)throw Error('Browser errors');
}finally{await browser.close()}
