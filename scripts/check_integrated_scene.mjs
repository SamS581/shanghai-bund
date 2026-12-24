import {chromium} from '@playwright/test';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [folder,out]=process.argv.slice(2);await mkdir(out,{recursive:true});
const manifest=JSON.parse(await readFile(resolve(folder,'scene-manifest.json'),'utf8'));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('console',m=>{if(m.type()==='error')console.error(m.text().slice(0,400))});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#folder').setInputFiles(resolve(folder));
 await page.waitForFunction(()=>{const s=window.bundQuality?.sceneStats();return s?.loaded&&s?.sky&&s?.water?.resident===3&&s?.ground?.resident>0&&s?.fixtures?.lamps>0&&window.bundQuality.ready()}, {}, {timeout:120000});
 await page.evaluate(()=>bundQuality.setDiagnostic());
 const results=[];
 for(const [i,v,offset] of [[0,'1130031850037058_60_0.jpg',[0,0,0]],[1,'1130031850037058_240_0.jpg',[0,0,0]],[2,'29988865140803532_60_0.jpg',[0,0,-1.25]],[3,'29988865140803532_0_0.jpg',[0,0,1.5]]]){
  await page.evaluate(async ({v,offset})=>{bundQuality.pose(v,offset);await bundQuality.setPosition(bundQuality.position());bundQuality.render()},{v,offset});
  // Wait for Spark sort and shader programs, then render again.
  for(let j=0;j<3;j++){await page.waitForTimeout(450);await page.evaluate(()=>bundQuality.render())}
  const snapshot=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,i+'.png'),Buffer.from(snapshot.split(',')[1],'base64'));
  const s=await page.evaluate(()=>bundQuality.sceneStats()),t=await page.evaluate(()=>bundQuality.tileStats());
  results.push({view:v,offset,scene:s,tiles:t});
  if(s.water.resident>3||s.ground.resident>4||!s.sky||!s.fixtures.lamps||!t.ids.includes('shared-far'))throw Error('Layer/caching contract violated');
 }
 const report={results,errors,network,subsetTest:manifest.subsetTest,points:await page.evaluate(()=>bundQuality.count())};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length||network.length)throw Error('Offline scene check failed');
}finally{await browser.close()}
