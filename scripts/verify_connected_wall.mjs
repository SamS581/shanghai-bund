import {chromium} from '@playwright/test';
import {mkdir,readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {measuredWallBounds,connectedSectionX} from '../src/connectedWallProfile.js';
import {shoreline} from '../src/geography.js';
const d=JSON.parse(await readFile('data/reconstruction/kartaview-waterfront-alignment.json','utf8')).models[0],c=d.localAlignment.views.find(v=>v.name==='2924414-051.jpg'),k=Object.values(d.camera)[0],fov=2*Math.atan(k.height/(2*k.params[0]))*180/Math.PI;
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await browser.newPage({viewport:{width:900,height:675}});p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&freeCapture=1&realism=1&plaza=1&quality=low&crowd=off&elevation=connected');
 await p.waitForFunction(()=>window.__bund?.connectedWallStats()?.reliefCells===365,undefined,{timeout:180000});
 const stats=await p.evaluate(()=>window.__bund.connectedWallStats());console.log(stats);
 await p.evaluate(({c,fov})=>{const {camera,step}=window.__bund;camera.position.fromArray(c.camera);camera.up.fromArray(c.up);camera.lookAt(camera.position.x+c.forward[0],camera.position.y+c.forward[1],camera.position.z+c.forward[2]);camera.fov=fov;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{c,fov});
 await p.screenshot({path:'test-results/connected-wall-reference.png',timeout:120000});
 const z=(measuredWallBounds.minZ+measuredWallBounds.maxZ)/2;
 for(const v of [{name:'lower',x:connectedSectionX(.47,z),z,look:[connectedSectionX(.6,z),2.5,z+4]},{name:'upper',x:shoreline(z)[0]-5,z,look:[connectedSectionX(.7,z),2.8,z-6]}]){
  await p.evaluate(v=>{const {camera,step,elevationAt}=window.__bund;camera.position.set(v.x,1.68+elevationAt(v.x,v.z),v.z);camera.up.set(0,1,0);camera.lookAt(...v.look);camera.fov=65;camera.updateProjectionMatrix();step()},v);
  await p.screenshot({path:'test-results/connected-wall-'+v.name+'.png',timeout:120000});
 }
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Three offline integrated wall views passed.');
}finally{await browser.close()}
