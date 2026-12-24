import {chromium} from '@playwright/test';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile} from 'node:fs/promises';
const [folder,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const errors=[],network=[],results=[];try{const page=await browser.newPage({viewport:{width:512,height:512}});page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('console',m=>{if(m.type()==='error')console.error(m.text().slice(0,400));});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:180000});await page.evaluate(()=>bundQuality.setDiagnostic());
const loaded=await page.evaluate(()=>bundQuality.sceneStats());console.log('loaded',JSON.stringify(loaded));if(!loaded.crowd?.walking)throw Error('No walking crowd');
async function save(tag){for(let k=0;k<3;k++){await page.waitForTimeout(250);await page.evaluate(()=>bundQuality.render())}const st=await page.evaluate(()=>({scene:bundQuality.sceneStats(),tiles:bundQuality.tileStats(),position:bundQuality.position()}));const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,tag+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({tag,stats:st});console.log(tag,JSON.stringify(st.scene.crowd));}
await page.evaluate(async()=>{await bundQuality.station(18);bundQuality.setPhotoDetail(false);bundQuality.setCrowd(false);await bundQuality.setCoherentGround(false)});await save('original');
await page.evaluate(async()=>{await bundQuality.setCoherentGround(true)});await save('coherent');
await page.evaluate(()=>bundQuality.setCrowd(true));await save('crowd-0');
await page.evaluate(()=>{for(let i=0;i<10;i++)bundQuality.advanceCrowd(.1)});await save('crowd-1');
await page.evaluate(async()=>{await bundQuality.setLighting('night')});await save('night-crowd');
const a=results.find(q=>q.tag==='crowd-0').stats.scene.crowd,b=results.find(q=>q.tag==='crowd-1').stats.scene.crowd;if(a.active<1||b.time-a.time<.9||JSON.stringify(a.positions)===JSON.stringify(b.positions))throw Error('Crowd motion missing');
await writeFile(resolve(out,'report.json'),JSON.stringify({results,errors,network},null,2));if(errors.length||network.length)throw Error('offline error');console.log('PASS');
}finally{await browser.close()}
