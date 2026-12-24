import {chromium} from 'playwright';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,readFile,writeFile} from 'node:fs/promises';
const [folder,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const west=JSON.parse(await readFile(resolve(folder,'west-cases.json'),'utf8')),east=JSON.parse(await readFile(resolve(folder,'east-cases.json'),'utf8'));
const mf=resolve(folder,'Full-scene','scene-manifest.json'),original=await readFile(mf,'utf8'),m=JSON.parse(original);const far=m.splat.tiles.find(t=>t.id==='shared-far');
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=d3d11','--enable-unsafe-swiftshader']});const errors=[],network=[],results=[];
try{
 for(const tag of ['baseline','constrained']){
  if(tag==='constrained'){far.file='shared-far-v4-constrained.ply';far.points=273128;await writeFile(mf,JSON.stringify(m))}
  const page=await browser.newPage({viewport:{width:512,height:512}});page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())});await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>window.bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:240000});await page.evaluate(()=>bundQuality.setDiagnostic());
  async function save(id,kind){for(let j=0;j<3;j++){await page.waitForTimeout(170);await page.evaluate(()=>bundQuality.render())}const png=await page.evaluate(()=>bundQuality.snapshot());const stats=await page.evaluate(()=>({scene:bundQuality.sceneStats(),tiles:bundQuality.tileStats()}));delete stats.scene.crowd.positions;await writeFile(resolve(out,id+'-'+kind+'-'+tag+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({id,kind,tag,stats});console.log(id,kind,tag,stats.scene.historicConsensus?.visibleFacades)}
  for(const c of east){await page.evaluate(async c=>{await bundQuality.setLighting('dusk');bundQuality.setCrowd(false);bundQuality.setPhotoDetail(false);await bundQuality.setWestPhoto(false);await bundQuality.setEastPhoto(false);await bundQuality.poseCalibrated(c.view,c.fov);bundQuality.render()},c);await save(c.id,'isolated');await page.evaluate(async()=>{await bundQuality.setEastPhoto(true);bundQuality.render()});await save(c.id,'integrated')}
  if(tag==='baseline'){
   for(const c of west){await page.evaluate(async c=>{await bundQuality.setWestPhoto(true);await bundQuality.setEastPhoto(false);await bundQuality.poseCalibrated(c.view,c.fov);bundQuality.setHistoricConsensus(false);bundQuality.render()},c);await save(c.id,'west-off');await page.evaluate(()=>{bundQuality.setHistoricConsensus(true);bundQuality.render()});await save(c.id,'west-on');
    if([west[0].id,west[3].id,west[6].id].includes(c.id)){await page.evaluate(async()=>{let p=bundQuality.position();p[0]+=.6;p[2]-=.45;p[1]=bundQuality.eyeY(p[0],p[2]);await bundQuality.setPosition(p);bundQuality.render()});await save(c.id,'west-translated')}
   }
   for(const [mode,station] of [['day',91],['day',115],['night',115]]){
    await page.evaluate(async({mode,station,o})=>{await bundQuality.station(station);await bundQuality.setLighting(mode);let p=bundQuality.position();await bundQuality.poseCalibrated({name:'west-walk',quatWXYZ:[0,-Math.SQRT1_2,0,Math.SQRT1_2],cameraWorldM:p.map((x,j)=>x+o[j])},76);await bundQuality.setWestPhoto(true);bundQuality.setHistoricConsensus(false);bundQuality.setNightAtlas(false);await bundQuality.setHistoric(false);bundQuality.render()},{mode,station,o:m.splat.sceneOriginM});await save(String(station),mode+'-off');await page.evaluate(()=>{bundQuality.setHistoricConsensus(true);bundQuality.render()});await save(String(station),mode+'-on');
   }
  }
  await page.close();
 }
 await writeFile(resolve(out,'report.json'),JSON.stringify({results,errors,network},null,2));if(errors.length||network.length)throw Error('browser errors');console.log('PASS '+results.length);
}finally{await writeFile(mf,original);await browser.close()}
