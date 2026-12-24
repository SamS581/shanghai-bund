import {chromium} from '@playwright/test';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [folder,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const doc=JSON.parse(await readFile(resolve(folder,'scene-manifest.json'),'utf8'));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try {
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#folder').setInputFiles(resolve(folder));
 await page.waitForFunction(()=>bundQuality?.sceneStats()?.loaded&&bundQuality?.sceneStats()?.water?.resident===3&&bundQuality?.ready(),{}, {timeout:180000});
 const path=await page.evaluate(()=>bundQuality.routePath()),dist=await page.evaluate(()=>bundQuality.routeDistances());if(path.length!==144||path.at(-1)[2]-path[0][2]<495)throw Error('Route coverage');
 const options=await page.locator('#routeStation option').count();if(options<10)throw Error('Station menu incomplete');
 await page.locator('#routeStation').selectOption({index:0});
 await page.waitForFunction(()=>bundQuality.position()[2]<bundQuality.routePath()[0][2]+.01);
 await page.evaluate(()=>bundQuality.setDiagnostic());
 const results=[];
 for(const i of [0,Math.round(path.length*.20),Math.round(path.length*.40),Math.round(path.length*.60),Math.round(path.length*.80),path.length-1]){
  await page.evaluate(async i=>{await bundQuality.station(i);bundQuality.render()},i);
  for(let j=0;j<4;j++){await page.waitForTimeout(280);await page.evaluate(()=>bundQuality.render())}
  const s=await page.evaluate(()=>bundQuality.sceneStats()),t=await page.evaluate(()=>bundQuality.tileStats()),p=await page.evaluate(()=>bundQuality.position());
  if(Math.abs(p[2]-path[i][2])>.001||t.near!==3||s.ground.resident>4||s.water.resident>3||t.pending||!t.ids.includes('shared-far'))throw Error('Station streaming contract');
  const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,i+'.png'),Buffer.from(png.split(',')[1],'base64'));
  results.push({i,position:p,distanceM:dist[i],scene:s,tiles:t});
 }
 const report={subsetTest:doc.subsetTest,stations:results,routeLengthM:dist.at(-1),longitudinalSpanM:path.at(-1)[2]-path[0][2],stationMenuOptions:options,errors,network};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length||network.length)throw Error('Browser errors');
}finally{await browser.close()}
