import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { Water } from 'three/addons/objects/Water.js';
import { walk } from './navigation.js';
import { shoreline, map, center } from './geography.js';
import { buildCity } from './city.js';
import {pbrMaterial} from './materials.js';
import {buildStreet} from './streetscape.js';
import {createTraffic} from './traffic.js';
import {referenceViews,applyReference} from './referenceViews.js';
import {createPhotoProjection} from './photoProjection.js';
import './style.css';

const params=new URLSearchParams(location.search);
const referenceName=params.get('reference');
const reference=referenceViews[referenceName];
const capture=params.has('capture')||!!reference;
const low=params.get('quality')!=='high'&&(capture||params.get('quality')==='low');
const overcast=params.get('weather')!=='clear';
const scene=new THREE.Scene();
scene.fog=new THREE.FogExp2(reference?0xb9b9bd:0xb9c9cd,reference?.00042:.00042);
const camera=new THREE.PerspectiveCamera(67,innerWidth/innerHeight,.08,3500);
camera.rotation.order='YXZ'; camera.position.set(shoreline(0)[0]-9,1.68,0);camera.rotation.y=-Math.PI/2;
const renderer=new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(low?1:Math.min(devicePixelRatio,1.6));renderer.setSize(innerWidth,innerHeight);
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=.88;
renderer.shadowMap.enabled=!low;renderer.shadowMap.type=THREE.PCFShadowMap;
document.querySelector('#view').append(renderer.domElement);
const sun=new THREE.Vector3(.66,.67,-.25).normalize();
const sky=new Sky();sky.scale.setScalar(2900);scene.add(sky);
if(overcast){
 const [hdr,backdrop]=await Promise.all([new HDRLoader().loadAsync(import.meta.env.BASE_URL+'sky/overcast.hdr'),new THREE.TextureLoader().loadAsync(import.meta.env.BASE_URL+'sky/overcast.webp')]);
 hdr.mapping=THREE.EquirectangularReflectionMapping;backdrop.mapping=THREE.EquirectangularReflectionMapping;backdrop.colorSpace=THREE.SRGBColorSpace;
 scene.environment=hdr;scene.environmentIntensity=1.35;scene.background=backdrop;scene.backgroundIntensity=.92;sky.visible=false;
} else if(reference){sky.visible=false;scene.background=new THREE.Color(0xb9bac0);}
sky.material.uniforms.rayleigh.value=2;sky.material.uniforms.mieCoefficient.value=.014;sky.material.uniforms.mieDirectionalG.value=.8;sky.material.uniforms.sunPosition.value.copy(sun);
scene.add(new THREE.HemisphereLight(0xd7e8f5,0x8e7f6b,overcast?.85:1.55));
const light=new THREE.DirectionalLight(0xffe7c9,2.7);light.position.copy(sun).multiplyScalar(130);if(overcast||reference){light.intensity=overcast?.9:1.3;light.color.setHex(0xe2e4ed);}light.castShadow=true;light.shadow.mapSize.set(2048,2048);Object.assign(light.shadow.camera,{left:-75,right:75,top:75,bottom:-75,near:1,far:260});light.shadow.bias=-.0003;scene.add(light,light.target);
const mat=(color,roughness=.84,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
const stone=mat(0xb9aa91),sand=mat(0xc8bba7),trim=mat(0xd7c6a9),dark=mat(0x33444e,.45,.2),roof=mat(0x657d73,.55,.15),glass=mat(0x7f9fae,.28,.6),metal=mat(0x46575d,.47,.65),asphalt=mat(0x696f70),ground=mat(0x8a897c);
const cube=new THREE.BoxGeometry(1,1,1);
function box(x,y,z,w,h,d,m,shadow=false){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=shadow;o.receiveShadow=true;scene.add(o);return o;}
let seed=817;function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;}
function pavement(){const c=document.createElement('canvas');c.width=c.height=512;const g=c.getContext('2d');for(let y=0;y<8;y++)for(let x=0;x<8;x++){let v=150+rand()*22;g.fillStyle=`rgb(${v},${v-4},${v-10})`;g.fillRect(x*64,y*64,63,63);}for(let i=0;i<25000;i++){const v=rand()>.5?255:10;g.fillStyle=`rgba(${v},${v},${v},.08)`;g.fillRect(rand()*512,rand()*512,2,2);}const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.repeat.set(3,58);t.colorSpace=THREE.SRGBColorSpace;return t;}
const [paving,road,landmarkStone]=await Promise.all([pbrMaterial('granite_tile_04',{color:0xbfc8d3,normalStrength:.6}),pbrMaterial('asphalt_01',{normalStrength:.55}),pbrMaterial('sandstone_blocks_04',{color:0xd4d0c4,normalStrength:.48})]);
// Terrain is generated from the sampled Huangpu river boundary; river water
// lies behind the west and east ground meshes rather than crossing the pavement.
function strip(rows,lo,hi,y,m){
 const v=[],uv=[],ix=[];rows.forEach((r,i)=>{
  const [z,w,e]=r,a=lo(z,w,e),b=hi(z,w,e),k=i*2;
  v.push(a,y,z,b,y,z);uv.push(a/3,z/3,b/3,z/3);
  if(i)ix.push(k-2,k,k-1,k-1,k,k+1);
 });const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(v,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();let o=new THREE.Mesh(g,m);o.receiveShadow=true;scene.add(o);return o;
}
paving.map.repeat.set(1,1);paving.map.anisotropy=8;
strip(map.shoreline,()=>-1200,(z,w)=>w-36,-.08,ground);
strip(map.shoreline,(z,w)=>w-36,(z,w)=>w-19,-.04,road);
strip(map.shoreline,(z,w)=>w-19,(z,w)=>w,0,paving);
strip(map.shoreline,(z,w,e)=>e,()=>2200,-.12,ground);
function instances(items,material){const mesh=new THREE.InstancedMesh(cube,material,items.length);const o=new THREE.Object3D();items.forEach(([x,y,z,w,h,d,angle=0],i)=>{o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.y=angle;o.updateMatrix();mesh.setMatrixAt(i,o.matrix)});mesh.receiveShadow=true;scene.add(mesh);return mesh;}
const rails=[],walls=[];
for(let z=-450;z<450;z+=3){
 const [a]=shoreline(z),[b]=shoreline(z+3),x=(a+b)/2-.65,angle=Math.atan2(b-a,3),d=Math.hypot(b-a,3);
 rails.push([a-.65,.55,z,.16,1.1,.19,angle],[x,1.08,z+1.5,.14,.10,d+.05,angle],[x,.42,z+1.5,.105,.08,d+.05,angle]);
 for(let j=1;j<6;j++){let p=z+j*.5;rails.push([shoreline(p)[0]-.65,.75,p,.045,.65,.045,angle]);}
 walls.push([x+.52,-.5,z+1.5,.65,1.2,d+.10,angle]);
}
instances(rails,metal);instances(walls,stone);
const priorCityNodes=new Set(scene.children);buildCity(scene,landmarkStone);const cityNodes=scene.children.filter(o=>!priorCityNodes.has(o));await buildStreet(scene);const traffic=createTraffic(scene);
let photoEnabled=params.has('photo'),photoProjection=null;
const photoButton=document.querySelector('#photo');
async function loadPhotos(){if(!photoProjection)photoProjection=await createPhotoProjection(cityNodes);return photoProjection;}
if(photoEnabled){await loadPhotos();photoButton.textContent='Photo detail: on';}
photoButton.onclick=async()=>{if(!photoEnabled){photoButton.disabled=true;photoButton.textContent='Loading photos…';try{await loadPhotos();photoEnabled=true;}catch(e){console.error(e);}finally{photoButton.disabled=false;}}else photoEnabled=false;photoButton.textContent=photoEnabled?'Photo detail: on':'Photo detail: off';};
const n=128,arr=new Uint8Array(n*n*4);for(let j=0;j<n;j++)for(let i=0;i<n;i++){let a=(j*n+i)*4;arr[a]=128+20*Math.sin(i*.31+j*.12);arr[a+1]=128+18*Math.cos(j*.43-i*.18);arr[a+2]=245;arr[a+3]=255;}const normals=new THREE.DataTexture(arr,n,n);normals.wrapS=normals.wrapT=THREE.RepeatWrapping;normals.needsUpdate=true;
const river=new Water(new THREE.PlaneGeometry(3000,1500),{textureWidth:low?128:512,textureHeight:low?128:512,waterNormals:normals,sunDirection:sun,sunColor:0xffeee0,waterColor:0x495550,distortionScale:2.4,fog:true});river.rotation.x=-Math.PI/2;river.position.set(400,-.95,0);scene.add(river);
// Shallow, turbid river: cap mirror contribution and retain diffuse sediment color at grazing angles.
river.material.fragmentShader=river.material.fragmentShader.replace('vec3 scatter = theta * waterColor;','vec3 scatter = waterColor * (0.72 + 0.28 * theta);').replace('reflectionSample + specularLight * shadowMask, reflectance','reflectionSample * vec3(0.73, 0.79, 0.77) + specularLight * shadowMask, reflectance * 0.62');
river.material.uniforms.size.value=12;river.material.needsUpdate=true;
const keys=new Set();const canvas=renderer.domElement;
addEventListener('keydown',e=>{if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','ShiftLeft'].includes(e.code)){e.preventDefault();keys.add(e.code)}});
addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
document.querySelector('#start').onclick=()=>canvas.requestPointerLock();
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';keys.clear()});
document.addEventListener('mousemove',e=>{if(document.pointerLockElement===canvas){camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-1.15,1.15)}});
document.querySelector('#east').onclick=()=>{camera.rotation.y=-Math.PI/2;camera.rotation.x=.19;};
document.querySelector('#west').onclick=()=>{const b=map.west.find(b=>b.id==='178407318'),[x,z]=center(b);camera.rotation.y=Math.atan2(camera.position.x-x,camera.position.z-z);camera.rotation.x=.23;};
camera.rotation.x=.19;
if(reference){applyReference(camera,reference);document.body.classList.add('reference');}
let prev=performance.now(),frames=0,elapsed=0,simulationTime=0;const status=document.querySelector('#status');
function frame(now){const realDt=(now-prev)/1000;let dt=Math.min(realDt,.05);prev=now;const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown')),s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));const p=walk(camera.position,camera.rotation.y,f,s,dt,keys.has('ShiftLeft'));if(!reference){camera.position.x=p.x;camera.position.z=p.z;}river.material.uniforms.time.value+=dt;simulationTime+=dt;traffic.update(simulationTime);photoProjection?.update(camera,photoEnabled,referenceName);renderer.render(scene,camera);frames++;elapsed+=realDt;if(elapsed>.6||capture){status.textContent=capture?"Walkable 400 m · capture mode · mapped massing":`Walkable 400 m · ${Math.round(frames/elapsed)} FPS (local) · mapped massing`;frames=0;elapsed=0;}if(!capture)requestAnimationFrame(frame);}
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)});
window.__bund={camera,renderer,step:()=>frame(prev+50),photoEnabled:()=>photoEnabled};requestAnimationFrame(frame);
