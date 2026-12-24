import {chromium} from '/opt/codex/cua_node/lib/node_modules/playwright/index.mjs';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
const [folder,casefile,out]=process.argv.slice(2),size=Number(process.env.DIAG_SIZE??384),cases=JSON.parse(await readFile(casefile,'utf8'));await mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:resolve('bund-browser/chrome-headless-shell-linux64/chrome-headless-shell'),headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
let errors=[],network=[],results=[];
try{
 const page=await browser.newPage({viewport:{width:size,height:size}});page.setDefaultTimeout(120000);page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.log('ERROR',m.text())}});
 await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);
 await page.evaluate(({c,size})=>{bundQuality.setDiagnostic(size);bundQuality.softwareDiagnostic();bundQuality.poseCalibrated(c.view,c.fov)},{c:cases[0],size});console.log('diagnostic early; animation stopped');
 await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));console.log('folder selected');
 await page.waitForFunction(()=>window.bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:240000});console.log('scene loaded');
 await page.evaluate(()=>bundQuality.setCrowd(false));
 for(const c of cases){
  console.log('posing',c.label);
  await page.evaluate(async c=>{await bundQuality.setLighting(c.mode);await bundQuality.poseCalibrated(c.view,c.fov)},c);
  console.log('pose settled',c.label);
  await page.waitForFunction(()=>bundQuality.tileStats().pending===0&&bundQuality.sceneStats().ground.pending===0&&bundQuality.sceneStats().water.pending===0,{},{timeout:240000});
  console.log('pre sort',await page.evaluate(()=>bundQuality.splatStatus()));
  const settled=await page.evaluate(()=>bundQuality.settleSplat());console.log('manual sort',JSON.stringify(settled));
  await page.evaluate(()=>bundQuality.render());
  const status=await page.evaluate(()=>bundQuality.splatStatus());console.log('rendered settled',JSON.stringify(status));if(!status.active||status.sorting||status.dirty||status.displayVersion!==status.currentVersion)throw Error('Splat not settled '+JSON.stringify(status));
  const png=await page.evaluate(()=>bundQuality.snapshot());const st=await page.evaluate(()=>({position:bundQuality.position(),tiles:bundQuality.tileStats(),scene:bundQuality.sceneStats(),sort:bundQuality.splatStatus()}));
  await writeFile(resolve(out,c.label+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({case:c.label,...st});await writeFile(resolve(out,'report.json'),JSON.stringify({results,errors,network},null,2));console.log('saved',c.label,st.scene.pearlLandmark??null);
 }
 if(errors.length||network.length)throw Error('Browser errors');console.log('PASS',results.length);
}finally{await browser.close()}
