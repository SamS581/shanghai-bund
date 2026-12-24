import {build} from 'esbuild';import {chromium} from '@playwright/test';import {readFile,writeFile,mkdir} from 'node:fs/promises';import {pathToFileURL} from 'node:url';import path from 'node:path';
const meta=JSON.parse(await readFile('data/reconstruction/mapillary-208-gaussian-browser.json','utf8')),views=JSON.parse(await readFile('data/reconstruction/mapillary-208-gaussian-split.json','utf8')).heldoutCameras.filter(q=>q.C[2]>22.88&&q.sector!=='east').slice(0,4);
const out='test-results/gaussian-culling';await mkdir(out,{recursive:true});const assets={};for(const p of meta.model.parts)assets[meta.assetPrefix+p]='data:application/octet-stream;base64,'+(await readFile('public/'+meta.assetPrefix+p)).toString('base64');
const source=`
import * as THREE from 'three';import {createGaussianRadianceLayer} from './src/gaussianRadianceLayer.js';
const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});renderer.setSize(448,448);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);document.body.append(renderer.domElement);
const camera=new THREE.PerspectiveCamera(88,1,.06,2800);const meta=${JSON.stringify(meta)};
const layer=await createGaussianRadianceLayer(renderer,camera,meta.model,{...meta,indexedTexture:true,cpuCull:true});
window.test=({q,mode,offset=0,maxX=1e6})=>{
 camera.position.set(q.C[0]+offset,q.C[1],q.C[2]);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...q.directionWorld)));camera.updateMatrixWorld(true);
 layer.setCull(mode==='culled');layer.draw(null,true,maxX);const gl=renderer.getContext();const buf=new Uint8Array(448*448*4);gl.readPixels(0,0,448,448,gl.RGBA,gl.UNSIGNED_BYTE,buf);return {pixels:Array.from(buf),visible:layer.visibleCount(),count:layer.count};
};`;
const js=(await build({stdin:{contents:source,resolveDir:process.cwd()},bundle:true,format:'esm',platform:'browser',write:false,define:{'import.meta.env.BASE_URL':'"./"'}})).outputFiles[0].text.replace(/<\/script/gi,'<\\/script');
await writeFile(out+'/index.html','<!doctype html><meta charset="utf-8"><script>window.__bundAssets='+JSON.stringify(assets)+'</script><script type="module">'+js+'</script>');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/tmp/chromium',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:448,height:448}}),errs=[];p.on('pageerror',v=>{errs.push(v.message);console.error(v.message)});p.on('console',v=>{if(v.type()==='error'){errs.push(v.text());console.error(v.text())}});
 await p.goto(pathToFileURL(path.resolve(out+'/index.html')).href,{timeout:180000});await p.waitForFunction(()=>!!window.test,undefined,{timeout:180000});
 const rows=[];
 for(const [i,q] of views.entries()){
   const config={q,offset:i===3?1.3:0,maxX:i===3?300:1e6};
   const a=await p.evaluate(config=>window.test({...config,mode:'full'}),config);
   const b=await p.evaluate(config=>window.test({...config,mode:'culled'}),config);
   let err=0,max=0;for(let i=0;i<a.pixels.length;i++){const d=Math.abs(a.pixels[i]-b.pixels[i]);err+=d;max=Math.max(max,d)}
   rows.push({id:q.id,offset:config.offset,mae:err/a.pixels.length/255,maxByteDifference:max,full:a.visible,culled:b.visible,instanceReduction:1-b.visible/a.visible});console.log(rows.at(-1));
 }
 if(errs.length||rows.some(r=>r.maxByteDifference!==0||r.culled>=r.full))throw Error(JSON.stringify({errs,rows}));
 await writeFile(out+'/report.json',JSON.stringify({rows,errors:errs,limits:'Actual WebGL byte comparison. Instance-count reduction is not measured frame-rate improvement.'},null,2)+'\n');
}finally{await browser.close()}
