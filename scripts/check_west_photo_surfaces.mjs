import {chromium} from 'playwright';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
const [folder,casesPath,out,limitArg]=process.argv.slice(2);await mkdir(out,{recursive:true});const cases=JSON.parse(await readFile(casesPath,'utf8')).slice(0,limitArg?Number(limitArg):999);
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle='+ (process.env.ANGLE_DRIVER||'d3d11'),'--enable-unsafe-swiftshader']});
const errors=[],network=[],results=[];
try{const page=await browser.newPage({viewport:{width:512,height:512}});page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>window.bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:180000});await page.evaluate(()=>bundQuality.setDiagnostic());
async function save(id,tag){for(let j=0;j<3;j++){await page.waitForTimeout(160);await page.evaluate(()=>bundQuality.render())}const s=await page.evaluate(()=>bundQuality.sceneStats());const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,id+'-'+tag+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({id,tag,west:s.westPhoto,border:s.westBorder,lighting:s.lightingMode});console.log(id,tag,s.westPhoto?.triangles,s.westBorder?.visible)}
for(const c of cases){
 await page.evaluate(async c=>{await bundQuality.setLighting('dusk');await bundQuality.setWestPhoto(false);bundQuality.setWestBorder(false);await bundQuality.poseCalibrated(c.view,c.fov);bundQuality.setCrowd(false);bundQuality.setPhotoDetail(false);bundQuality.render()},c);
 await save(c.id,'before');
 await page.evaluate(()=>{bundQuality.setWestBorder(true);bundQuality.render()});await save(c.id,'border');
 await page.evaluate(async()=>{await bundQuality.setWestPhoto(true);bundQuality.render()});await save(c.id,'both');
 await page.evaluate(async()=>{let pos=bundQuality.position();pos[0]+=.45;pos[2]-=.35;pos[1]=bundQuality.eyeY(pos[0],pos[2]);await bundQuality.setPosition(pos);bundQuality.render()});await save(c.id,'translated');
}
await page.close();await writeFile(resolve(out,'report.json'),JSON.stringify({results,errors,network,limits:'Exact wholly withheld capture poses; translated walking-height views separate. Source-supported static mesh; lower border geometry inferred.'},null,2));if(errors.length||network.length)throw Error('offline WebGL error');console.log('PASS '+results.length)
}finally{await browser.close()}
