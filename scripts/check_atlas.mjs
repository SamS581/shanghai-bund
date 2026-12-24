import {chromium} from '@playwright/test';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {mkdir,writeFile} from 'node:fs/promises';
const [model,atlas,out]=process.argv.slice(2);
await mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#file').setInputFiles(resolve(model));
 await page.waitForFunction(()=>window.bundQuality?.ready(),{},{timeout:120000});
 await page.locator('#atlas').setInputFiles(resolve(atlas));
 await page.waitForFunction(()=>window.bundQuality?.atlasReady(),{},{timeout:30000});
 await page.evaluate(()=>bundQuality.setDiagnostic());
 for(const [i,v] of ['1130031850037058_180_-55.jpg','29988865140803532_270_-55.jpg'].entries()){
  await page.evaluate(v=>bundQuality.pose(v,[0,0,0]),v);
  for(const visible of [false,true]){
   await page.evaluate(v=>{bundQuality.atlasVisible(v);bundQuality.render()},visible);
   await page.waitForTimeout(800);await page.evaluate(()=>bundQuality.render());
   const data=await page.evaluate(()=>bundQuality.snapshot());
   await writeFile(resolve(out,i+'-'+visible+'.png'),Buffer.from(data.split(',')[1],'base64'));
  }
 }
 console.log(JSON.stringify({errors,network,count:await page.evaluate(()=>bundQuality.count())}));
 if(errors.length||network.length)throw Error('Browser check failed');
}finally{await browser.close()}
