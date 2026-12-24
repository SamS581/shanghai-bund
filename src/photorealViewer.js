import * as THREE from 'three';
import {SparkRenderer,SplatMesh} from '@sparkjsdev/spark';
import {SplatTileStream} from './splatTileStream.js';
import {GroundTileStream} from './groundTileStream.js';
import groundRoute from '../data/reconstruction/mapillary-route-490.json';
import pilot from '../data/reconstruction/mapillary-highres-pilot-manifest.json';
const el=id=>document.getElementById(id), status=el('status');
const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
renderer.setPixelRatio(1);renderer.outputColorSpace=THREE.LinearSRGBColorSpace;renderer.toneMapping=THREE.NoToneMapping;
renderer.setClearColor(new THREE.Color(.42,.44,.47),1);document.body.prepend(renderer.domElement);
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(pilot.fovDegrees,1,.05,6500);
const spark=new SparkRenderer({renderer,sortRadial:false,preBlurAmount:.3,blurAmount:0,minAlpha:1/255,maxStdDev:Math.sqrt(11.1),accumExtSplats:true,enableLod:false});
scene.add(spark);
let model=null,stream=null, selected=pilot.views.find(v=>v.role==='holdout'&&v.heading===270&&v.pitch===0)??pilot.views[0];
const pilotOrigin=new THREE.Vector3(...pilot.worldOriginM);
let origin=pilotOrigin.clone();
const pilotPath=pilot.views.filter(v=>v.role==='train'&&v.heading===0&&v.pitch===0).map(v=>new THREE.Vector3(...v.cameraWorldM).sub(origin)).sort((a,b)=>a.z-b.z);
let path=pilotPath;
const views=el('views');
for(const v of pilot.views.filter(v=>v.role==='holdout'||(v.heading===0&&v.pitch===0))){const op=document.createElement('option');op.value=v.name;op.textContent=`${v.role==='holdout'?'Withheld':'Training'} · ${v.photoId.slice(-5)} · ${v.heading}° / ${v.pitch}°`;views.append(op)}
let square=false;
function resize(){const w=square?512:innerWidth,h=square?512:innerHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}
window.addEventListener('resize',resize);resize();
function pose(v,offset=[0,0,0]) {
 selected=v;views.value=v.name;
 const [w,x,y,z]=v.quatWXYZ,rot=new THREE.Quaternion(x,y,z,w).invert();
 // COLMAP camera: +X right, +Y down, +Z forward. Three.js +Y up, -Z forward.
 camera.quaternion.copy(rot.multiply(new THREE.Quaternion(1,0,0,0)));
 camera.position.set(...v.cameraWorldM).sub(origin).add(new THREE.Vector3(...offset));camera.updateMatrixWorld(true);
}
pose(selected);
async function load(bytes,name){
 status.textContent='Loading Gaussian field…';
 if(stream){stream.dispose();stream=null;origin=pilotOrigin.clone();groundStream?.setOrigin(origin);path=pilotPath;pose(selected)}
 if(model){scene.remove(model);model.dispose();model=null}
 const m=new SplatMesh({fileBytes:bytes,fileName:name,extSplats:true,enableLod:false});
 scene.add(m);await m.initialized;model=m;model.maxSh=2;
 status.textContent='Loaded '+name+' · '+(model.extSplats?.numSplats??model.packedSplats?.numSplats??'')+' splats';
 return model;
}
el('file').onchange=async e=>{try{let f=e.target.files[0];if(f)await load(new Uint8Array(await f.arrayBuffer()),f.name)}catch(e){status.textContent='Load failed: '+e.message;console.error(e)}};
async function loadFolder(files){
 const index=new Map(Array.from(files).map(f=>[f.name,f]));
 const mf=index.get('tile-manifest.json');if(!mf)throw Error('Folder must contain tile-manifest.json');
 const meta=JSON.parse(await mf.text());for(const t of meta.tiles)if(!index.has(t.file))throw Error('Missing '+t.file);
 if(model){scene.remove(model);model.dispose();model=null}if(stream)stream.dispose();
 origin=new THREE.Vector3(...meta.sceneOriginM);groundStream?.setOrigin(origin);path=meta.routePointsM.map(v=>new THREE.Vector3(...v).sub(origin)).sort((a,b)=>a.z-b.z);
 stream=new SplatTileStream({scene,manifest:meta,read:async n=>new Uint8Array(await index.get(n).arrayBuffer()),maxNear:3,onChange:st=>status.textContent=st.near+' near tile(s) · '+st.points.toLocaleString()+' splats'});
 pose(selected);if(camera.position.z<path[0].z||camera.position.z>path.at(-1).z){camera.position.copy(path[Math.floor(path.length/2)]);camera.position.y=eyeY(camera.position.x,camera.position.z)}
 await stream.update(camera.position.z+origin.z);
}
el('folder').onchange=async e=>{try{status.textContent='Loading tile directory…';await loadFolder(e.target.files)}catch(err){status.textContent='Tile folder error: '+err.message;console.error(err)}};
// Optional fitted pavement, single pilot or full route tile manifest.
let groundStream=null;
function clearAtlas(){groundStream?.dispose();groundStream=null}
async function loadAtlas(files){
 const index=new Map(Array.from(files).map(f=>[f.name,f]));const mf=index.get('manifest.json')??index.get('ground-manifest.json');
 if(!mf)throw Error('Choose the observed pavement folder containing its manifest');
 const meta=JSON.parse(await mf.text());clearAtlas();
 groundStream=new GroundTileStream({scene,meta,origin,read:async n=>{const f=index.get(n);if(!f)throw Error('Missing ground tile '+n);return f},maxNear:4,onChange:st=>status.textContent=st.resident+' observed pavement tile(s) loaded'});
 await groundStream.update(camera.position.z+origin.z);
}
el('atlas').onchange=async e=>{try{await loadAtlas(e.target.files)}catch(err){status.textContent='Pavement failed: '+err.message;console.error(err)}};
views.onchange=()=>pose(pilot.views.find(v=>v.name===views.value));
el('reset').onclick=()=>pose(selected);
el('start').onclick=()=>{clampToPath(camera.position);renderer.domElement.requestPointerLock?.()};
const keys=new Set();window.addEventListener('keydown',e=>{if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)){keys.add(e.code);e.preventDefault()}});window.addEventListener('keyup',e=>keys.delete(e.code));window.addEventListener('blur',()=>keys.clear());
document.addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;const eu=new THREE.Euler().setFromQuaternion(camera.quaternion,'YXZ');eu.y-=e.movementX*.002;eu.x=THREE.MathUtils.clamp(eu.x-e.movementY*.002,-1.4,1.4);eu.z=0;camera.quaternion.setFromEuler(eu)});
function eyeY(x,z){
 const g=groundRoute.ground;const gx=x+origin.x,gz=z+origin.z;let [a,b,c]=g.planeYXZ;let y=a*gx+b*gz+c;
 for(const band of g.planeBands??[]){const [a,b,c]=band.planeYXZ;const [l,h]=band.blendZ;y=THREE.MathUtils.lerp(y,a*gx+b*gz+c,THREE.MathUtils.smoothstep(gz,l,h))}
 return y+1.7-origin.y;
}
function clampToPath(p){
 let best=null,dist=Infinity;
 for(let i=1;i<path.length;i++){const a=path[i-1],b=path[i],d=b.clone().sub(a);d.y=0;const delta=p.clone().sub(a);delta.y=0;const t=THREE.MathUtils.clamp(delta.dot(d)/Math.max(1e-8,d.lengthSq()),0,1);const c=a.clone().lerp(b,t);const dd=(p.x-c.x)**2+(p.z-c.z)**2;if(dd<dist){dist=dd;best=c}}
 if(best){if(dist>1.5**2){const k=1.5/Math.sqrt(dist);p.x=best.x+(p.x-best.x)*k;p.z=best.z+(p.z-best.z)*k}p.y=eyeY(p.x,p.z)}
}
let last=performance.now();
function tick(){const now=performance.now(),dt=Math.min(.05,(now-last)/1000);last=now;
 if((model||stream)&&keys.size){let dir=new THREE.Vector3(0,0,-1).applyQuaternion(camera.quaternion);dir.y=0;dir.normalize();const right=new THREE.Vector3(-dir.z,0,dir.x);
 const v=new THREE.Vector3();if(keys.has('KeyW')||keys.has('ArrowUp'))v.add(dir);if(keys.has('KeyS')||keys.has('ArrowDown'))v.sub(dir);if(keys.has('KeyD')||keys.has('ArrowRight'))v.add(right);if(keys.has('KeyA')||keys.has('ArrowLeft'))v.sub(right);if(v.lengthSq()){camera.position.add(v.normalize().multiplyScalar(2*dt));clampToPath(camera.position)}}
 if(stream)stream.update(camera.position.z+origin.z).catch(e=>{status.textContent='Tile load failed: '+e.message;console.error(e)});
 if(groundStream)groundStream.update(camera.position.z+origin.z).catch(e=>{status.textContent='Ground load failed: '+e.message;console.error(e)});
 renderer.render(scene,camera);
}
renderer.setAnimationLoop(tick);
// Deterministic diagnostic API for actual independent camera comparisons.
window.bundQuality={pose:(name,offset)=>pose(pilot.views.find(v=>v.name===name),offset),
 setDiagnostic:()=>{renderer.setAnimationLoop(null);square=true;resize();renderer.domElement.style.width='512px';renderer.domElement.style.height='512px';el('panel').classList.add('hidden');el('credits').style.display='none'},
 atlasReady:()=>!!groundStream&&groundStream.stats().resident>0, atlasVisible:(v)=>groundStream?.setVisible(v), groundStats:()=>groundStream?.stats(), ready:()=>!!model||!!stream&&stream.stats().points>0, position:()=>camera.position.toArray(), count:()=>stream?.stats().points??model?.extSplats?.numSplats??model?.packedSplats?.numSplats??0,
 tileStats:()=>stream?.stats(), eyeY, setPosition:(p)=>{camera.position.set(...p);camera.updateMatrixWorld(true);return Promise.all([stream?.update(camera.position.z+origin.z),groundStream?.update(camera.position.z+origin.z)])},
 sorted:()=>!spark.sorting&&!spark.sortDirty, render:()=>renderer.render(scene,camera), tick, snapshot:()=>renderer.domElement.toDataURL("image/png")};
