import {chromium} from '@playwright/test';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile} from 'node:fs/promises';
const [before,after,out]=process.argv.slice(2);await mkdir(out,{recursive:true});const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const errors=[],network=[],results=[];
try{for(const [tag,folder] of [['before',before],['after',after]]){
 const page=await browser.newPage({viewport:{width:768,height:768}});page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});await page.goto(pathToFileURL(resolve(folder,'Bund-quality-viewer.html')).href);await page.locator('#folder').setInputFiles(resolve(folder,'Full-scene'));await page.waitForFunction(()=>window.bundQuality?.sceneStats()?.loaded&&bundQuality.ready(),{},{timeout:180000});
 if(tag==='after'){if(await page.locator('#routeStation option').count()<10)throw Error('route selector');await page.locator('#routeStation').selectOption({index:0});await page.locator('#lightingMode').selectOption('day');await page.waitForFunction(()=>bundQuality.sceneStats().lightingMode==='day');await page.locator('#lightingMode').selectOption('dusk');await page.waitForFunction(()=>bundQuality.sceneStats().lightingMode==='dusk');}
 await page.evaluate(()=>bundQuality.setDiagnostic());
 for(const [mode,i] of [['dusk',125],['dusk',107],['dusk',15],['day',125],['day',70],['night',125],['night',70]]){
  await page.evaluate(async({mode,i})=>{await bundQuality.station(i);await bundQuality.setLighting(mode);bundQuality.setCrowd(false);bundQuality.setPhotoDetail(mode==='day');bundQuality.setDisplayRGB?.(mode==='day');bundQuality.render()},{mode,i});
  for(let k=0;k<4;k++){await page.waitForTimeout(180);await page.evaluate(()=>bundQuality.render())}const stats=await page.evaluate(()=>({scene:bundQuality.sceneStats(),tiles:bundQuality.tileStats(),position:bundQuality.position()}));const png=await page.evaluate(()=>bundQuality.snapshot());await writeFile(resolve(out,tag+'-'+mode+'-'+i+'.png'),Buffer.from(png.split(',')[1],'base64'));results.push({tag,mode,i,stats});
  if(stats.scene.ground.resident>4||stats.tiles.near>3||stats.scene.lightingMode!==mode||!stats.scene.ground.coherent)throw Error('stream or lighting contract');
 }
 if(tag==='after'){
  const pre=await page.evaluate(()=>bundQuality.position());await page.keyboard.down('KeyW');for(let k=0;k<12;k++){await page.waitForTimeout(25);await page.evaluate(()=>bundQuality.tick())}await page.keyboard.up('KeyW');const post=await page.evaluate(()=>bundQuality.position());results.push({tag,movement:{pre,post,distance:Math.hypot(pre[0]-post[0],pre[2]-post[2])}});
 }
 await page.close();
}await writeFile(resolve(out,'report.json'),JSON.stringify({results,errors,network,limits:'Actual GPU WebGL comparison across full route and day/night, keyboard walking input. Physical fixture and ghost cleanup remain estimated.'},null,2));if(errors.length||network.length)throw Error('offline error');console.log('PASS '+results.length)}finally{await browser.close()}
