import {chromium} from 'playwright';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [before,after,casesFile,out]=process.argv.slice(2);const cases=JSON.parse(await readFile(casesFile,'utf8'));await mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--no-sandbox','--use-angle=d3d11']});const errors=[],network=[],results=[];
try{
 for(const [tag,folder] of [['before',before],['after',after]]){
  const page=await browser.newPage({viewport:{width:512,height:512}});page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
  await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>bundQuality?.sceneStats()?.loaded&&bundQuality.sceneStats()?.photoDetail?.ready&&bundQuality.ready(),{}, {timeout:150000});await page.evaluate(()=>bundQuality.setDiagnostic());
  async function save(id){for(let k=0;k<6;k++){await page.waitForTimeout(220);await page.evaluate(()=>bundQuality.render())}const st=await page.evaluate(()=>({scene:bundQuality.sceneStats(),tiles:bundQuality.tileStats(),position:bundQuality.position()}));const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,tag+'-'+id+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({tag,id,stats:st});return st}
  for(const i of [15,70,125]){
   await page.evaluate(async i=>{await bundQuality.station(i);await bundQuality.setLighting('night');bundQuality.setPhotoDetail(false);bundQuality.render()},i);const st=await save('station-'+i+'-night');if(st.scene.lightingMode!=='night')throw Error('wrong mode');
   if(tag==='after'&&(st.scene.water.reflectionProbes!==9||st.scene.water.reflectionFitReady!==1||!st.scene.water.oppositeBankMapped||!st.tiles.ids.includes('shared-far-night')))throw Error('New night candidate not ready: '+JSON.stringify(st));
  }
  if(tag==='after'){
   await page.evaluate(async()=>{await bundQuality.station(70);bundQuality.setPhotoDetail(true);bundQuality.render()});await save('station-70-night-detail');
  }
  await page.evaluate(async()=>{await bundQuality.setLighting('dusk');bundQuality.setPhotoDetail(false)});
  for(const c of cases){
   await page.evaluate(async c=>{await bundQuality.poseCalibrated(c.view,c.fov);let p=bundQuality.position();p[0]+=.5;p[2]+=.4;p[1]=bundQuality.eyeY(p[0],p[2]);await bundQuality.setPosition(p);bundQuality.render()},c);const s=await save(c.tile+'-translated');if(!s.tiles.ids.includes(c.tile))throw Error('Wrong tile '+JSON.stringify(s))
  }
  await page.close();
 }
 const report={results,errors,network,limits:'Actual GPU WebGL before/after fixed walking stations and independently withheld southern poses shifted to walking eye height. Rendering quality comparisons, not an exact photo metric. Owner night 2025 reconstruction differs in lighting from 2026 reference; no raw private capture committed.'};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));if(errors.length||network.length)throw Error('Browser errors');console.log('Passed '+results.length+' renders');
}finally{await browser.close()}
