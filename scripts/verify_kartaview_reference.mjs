import {chromium} from '@playwright/test';import {mkdir,readFile} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const d=JSON.parse(await readFile('data/reconstruction/kartaview-waterfront-alignment.json','utf8'));
const m=d.models[0],c=m.localAlignment.views.find(v=>v.name==='2924414-050.jpg'),intrinsics=Object.values(m.camera)[0],fov=2*Math.atan(intrinsics.height/(2*intrinsics.params[0]))*180/Math.PI;
const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});await mkdir('test-results',{recursive:true});const errors=[],ext=[];
try{
 const p=await b.newPage({viewport:{width:900,height:675}});p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});
 const url=pathToFileURL(path.resolve(process.env.PORTABLE_FILE||'dist/shanghai-bund-preview.html')).href;
 await p.goto(url+'?capture=1&freeCapture=1&flowerClose=1&realism=1&quality=low&crowd=off');
 await p.waitForFunction(()=>window.__bund?.flowerStats()?.reliefCells===365,undefined,{timeout:180000});
 await p.evaluate(({c,fov})=>{const {camera,step}=window.__bund;camera.position.fromArray(c.camera);camera.up.fromArray(c.up);camera.lookAt(camera.position.x+c.forward[0],camera.position.y+c.forward[1],camera.position.z+c.forward[2]);camera.fov=fov;camera.updateProjectionMatrix();document.body.classList.add('reference');step();},{c,fov});
 await p.screenshot({path:'test-results/karta-reference-render.png',timeout:120000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Calibrated 2017 source camera rendered entirely offline',{fov,camera:c.camera,sourceId:'1055782542'});
}finally{await b.close()}
