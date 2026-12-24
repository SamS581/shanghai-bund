import {chromium} from 'playwright';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,readFile,writeFile} from 'node:fs/promises';
const [folder,out]=process.argv.slice(2);await mkdir(out,{recursive:true});
const mf=resolve(folder,'Full-scene','scene-manifest.json'),hf=resolve(folder,'Bund-quality-viewer.html');const original=await readFile(mf),oldHTML=await readFile(hf);
const exact=await readFile(resolve(folder,'release243-manifest.json')),html=await readFile(resolve(folder,'release243.html'));
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=d3d11','--enable-unsafe-swiftshader']});const errors=[],network=[],results=[];
try{
 await writeFile(mf,exact);await writeFile(hf,html);
 const page=await browser.newPage({viewport:{width:900,height:650}});page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});await page.goto(pathToFileURL(hf).href);
 await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>window.bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:240000});
 const options=await page.locator('#routeStation option').evaluateAll(x=>x.map(e=>e.value)),order=[options[0],options[Math.floor(options.length/2)],options.at(-1)];
 for(const mode of ['dusk','day','night']){
  await page.locator('#lightingMode').selectOption(mode);
  await page.waitForFunction(v=>bundQuality.sceneStats().lightingMode===v,mode,{timeout:240000});
  for(const station of order){await page.locator('#routeStation').selectOption(station);await page.waitForTimeout(450);for(let i=0;i<3;i++){await page.evaluate(()=>bundQuality.render());await page.waitForTimeout(200)}const stats=await page.evaluate(()=>({scene:bundQuality.sceneStats(),tiles:bundQuality.tileStats(),path:bundQuality.routeDistances().at(-1)}));delete stats.scene.crowd.positions;if(stats.tiles.near>3||stats.scene.ground.resident>4||stats.scene.water.resident>3||stats.scene.lightingMode!==mode||stats.path<490||!stats.scene.westBorder.lowerStreet)throw Error('Scene coverage/cache/default failure');const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,mode+'-'+station+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({mode,station,stats});console.log(mode,station,stats.path)}
 }
 await page.locator('#lightingMode').selectOption('dusk');await page.waitForFunction(()=>bundQuality.sceneStats().lightingMode==='dusk',{},{timeout:240000});
 await page.locator('#routeStation').selectOption(order[1]);await page.waitForTimeout(300);await page.evaluate(()=>bundQuality.setDiagnostic());
 const a=await page.evaluate(()=>bundQuality.position());await page.keyboard.down('w');for(let i=0;i<12;i++){await page.waitForTimeout(60);await page.evaluate(()=>bundQuality.tick())}await page.keyboard.up('w');const b=await page.evaluate(()=>bundQuality.position());const delta=Math.hypot(b[0]-a[0],b[2]-a[2]);if(delta<.1)throw Error('Keyboard movement failed');await page.close();await writeFile(resolve(out,'report.json'),JSON.stringify({results,delta,errors,network},null,2));if(errors.length||network.length)throw Error('Offline browser errors');console.log('PASS',results.length,'movement',delta)
}finally{await writeFile(mf,original);await writeFile(hf,oldHTML);await browser.close()}
