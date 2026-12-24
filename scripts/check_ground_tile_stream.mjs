import {chromium} from '@playwright/test';
import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import {mkdir,writeFile,readFile} from 'node:fs/promises';
import pilot from '../data/reconstruction/mapillary-highres-pilot-manifest.json' with {type:'json'};
const [atlas,out]=process.argv.slice(2);await mkdir(out,{recursive:true});
const m=JSON.parse(await readFile(resolve(atlas,'manifest.json'),'utf8')),origin=pilot.worldOriginM;
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:512,height:512}}),errors=[],network=[];
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
try{
 await page.goto(pathToFileURL(resolve('dist-quality/Bund-quality-viewer.html')).href);
 await page.locator('#atlas').setInputFiles(resolve(atlas));await page.waitForFunction(()=>window.bundQuality?.atlasReady(),{},{timeout:60000});await page.evaluate(()=>bundQuality.setDiagnostic());
 const states=[];
 for(const t of [m.tiles[0],m.tiles[Math.floor(m.tiles.length/2)],m.tiles.at(-1),m.tiles[0]]){
  const [x0,z0,x1,z1]=t.boundsXZ,local=[(x0+x1)/2-origin[0],0,(z0+z1)/2-origin[2]];
  await page.evaluate(async p=>{p[1]=bundQuality.eyeY(p[0],p[2]);await bundQuality.setPosition(p);bundQuality.render()},local);
  const stats=await page.evaluate(()=>bundQuality.groundStats());states.push({target:t.tile,...stats});if(stats.resident>4||!stats.ids.includes(t.tile))throw Error('Bounded pavement stream failure');
 }
 const report={states,errors,network};await writeFile(resolve(out,'report.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length||network.length||states[0].ids.join()===states[2].ids.join())throw Error('Ground cache did not evict');
}finally{await browser.close()}
