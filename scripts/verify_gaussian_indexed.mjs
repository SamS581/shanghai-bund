import {build} from 'esbuild';import {chromium} from '@playwright/test';import {readFile,writeFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-route-gaussian-browser.json','utf8')),views=JSON.parse(await readFile('data/reconstruction/mapillary-route-gaussian-split.json','utf8')).heldoutCameras.filter(q=>q.sector==='west'||q.sector==='north').slice(0,4);
const out='test-results/gaussian-indexed';await mkdir(out,{recursive:true});
const assets={};for(const p of meta.model.parts)assets[meta.assetPrefix+p]='data:application/octet-stream;base64,'+(await readFile('public/'+meta.assetPrefix+p)).toString('base64');
const source=`
import * as THREE from 'three';import {createGaussianRadianceLayer} from './src/gaussianRadianceLayer.js';
const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});renderer.setSize(448,448);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);document.body.append(renderer.domElement);
const camera=new THREE.PerspectiveCamera(88,1,.06,2800);const meta=${JSON.stringify(meta)};
const legacy=await createGaussianRadianceLayer(renderer,camera,meta.model,meta);
const indexed=await createGaussianRadianceLayer(renderer,camera,meta.model,{...meta,indexedTexture:true});
window.test=({q,mode})=>{
 camera.position.set(...q.C);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...q.directionWorld)));camera.updateMatrixWorld(true);
 const layer=mode==='indexed'?indexed:legacy;layer.draw(null,true);const gl=renderer.getContext();const buf=new Uint8Array(448*448*4);gl.readPixels(0,0,448,448,gl.RGBA,gl.UNSIGNED_BYTE,buf);return {pixels:Array.from(buf),bytes:layer.sortUploadBytes,count:layer.count};
};`;
const js=(await build({stdin:{contents:source,resolveDir:process.cwd()},bundle:true,format:'esm',platform:'browser',write:false,define:{'import.meta.env.BASE_URL':'"./"'}})).outputFiles[0].text.replace(/<\/script/gi,'<\\/script');
await writeFile(out+'/index.html','<!doctype html><meta charset="utf-8"><script>window.__bundAssets='+JSON.stringify(assets)+'</script><script type="module">'+js+'</script>');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:448,height:448}}),errs=[];p.on('pageerror',v=>{errs.push(v.message);console.error(v.message)});p.on('console',v=>{if(v.type()==='error'){errs.push(v.text());console.error(v.text())}});
 await p.goto(pathToFileURL(path.resolve(out+'/index.html')).href,{timeout:180000});await p.waitForFunction(()=>!!window.test,undefined,{timeout:180000});
 const rows=[];
 for(const q of views){
   const a=await p.evaluate(q=>window.test({q,mode:'legacy'}),q);
   const b=await p.evaluate(q=>window.test({q,mode:'indexed'}),q);
   let err=0,max=0;for(let i=0;i<a.pixels.length;i++){const d=Math.abs(a.pixels[i]-b.pixels[i]);err+=d;max=Math.max(max,d)}
   rows.push({id:q.id,mae:err/a.pixels.length/255,maxByteDifference:max,legacySortUploadBytes:a.bytes,indexedSortUploadBytes:b.bytes,count:b.count});
   console.log(rows.at(-1));await p.screenshot({path:out+'/'+q.id+'.png'});
 }
 if(errs.length||rows.some(r=>r.mae>0.0001))throw Error(JSON.stringify({errs,rows}));
 await writeFile(out+'/report.json',JSON.stringify({rows,errors:errs,limits:'Byte comparison of actual WebGL framebuffer; upload bytes computed from attribute sizes, not measured FPS.'},null,2)+'\n');
}finally{await browser.close()}
