import * as THREE from 'three';
import {buildVideoWalkGeometry,videoWalkData as originalData} from './videoWalkGeometry.js';
const params=new URLSearchParams(location.search),capture=params.has('capture');
const extended=params.get('extendedDense')==='1';
const data=extended?(await import('../data/reconstruction/extended-walk-dense.json')).default:originalData;
const scene=new THREE.Scene();scene.background=new THREE.Color(0x9faeb8);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,.07,160);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(innerWidth,innerHeight);renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));document.querySelector('#view').append(renderer.domElement);
const {meshes,counts,triangles}=await buildVideoWalkGeometry(scene,false,false,data);
const rawGeometry=await buildVideoWalkGeometry(scene,true,false,data);
let selected=0,raw=params.get('videoRaw')==='1',combined=params.get('videoCombined')==='1',anchor=new THREE.Vector3();
function applyView(i){selected=i;const v=data.views[i];anchor.fromArray(v.camera);camera.position.copy(anchor);camera.up.fromArray(v.up);camera.lookAt(anchor.clone().add(new THREE.Vector3(...v.forward)));camera.fov=v.verticalFov;camera.updateProjectionMatrix();updateVisibility();}
function updateVisibility(){meshes.forEach((m,i)=>m.visible=!raw&&(combined||i===selected));rawGeometry.meshes.forEach((m,i)=>m.visible=raw&&(combined||i===selected));}
applyView(0);
const button=(id,label,fn)=>{const b=document.querySelector(id);b.textContent=label;b.onclick=fn};
document.querySelector('#local-blend-study').hidden=true;document.querySelector('#wet-paving').hidden=true;document.querySelector('header h1').textContent=extended?'Historic Bund · extended video geometry':'Customs House · video geometry';
document.querySelector('header p').textContent='March 2026 · calibrated multi-view stereo · incomplete captured surfaces';
document.querySelector('#guide p').textContent='WASD or arrows · mouse look · 5 m local inspection radius';
button('#start','Inspect photographed 3D geometry',()=>renderer.domElement.requestPointerLock());
if(extended){
 button('#east','First source capture',()=>applyView(0));button('#west','Last source capture',()=>applyView(data.views.length-1));button('#north','Next capture',()=>applyView((selected+1)%data.views.length));button('#south','Previous capture',()=>applyView((selected+data.views.length-1)%data.views.length));
}else{button('#east','View 1 · Customs House frontage',()=>applyView(0));button('#west','View 2 · along sidewalk',()=>applyView(1));button('#north','View 3 · nearer HSBC',()=>applyView(2));document.querySelector('#south').hidden=true;}
button('#photo',combined?'Combined captured surfaces':'One source surface',()=>{combined=!combined;updateVisibility();document.querySelector('#photo').textContent=combined?'Combined captured surfaces':'One source surface';});
button('#daylight',raw?'Raw stereo samples':'Regularized measured planes',()=>{raw=!raw;updateVisibility();document.querySelector('#daylight').textContent=raw?'Raw stereo samples':'Regularized measured planes';});
button('#weather','Return to mapped waterfront',()=>{location.search=''});
if(extended){document.querySelector('#video-context').hidden=true;}else button('#video-context','Show in mapped street',()=>{location.search='?customsClose=1&videoWalkOverlay=1'});
for(const id of ['#captured-facade','#dense-capture','#plaza','#panorama-study','#skyline-capture','#skyline-stereo','#skyline-july','#customs-close','#video-walk','#lion-study','#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck','#neural-row','#neural-relief'])document.querySelector(id).hidden=true;
document.querySelector('#attribution').textContent='LOVE SHANGHAI · March 2026 video · CC BY 4.0';document.querySelector('#attribution').href='https://www.youtube.com/watch?v=zBaL5GRhd0U';
document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-1.3,1.3);});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear();});
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
let prev=performance.now(),first=true;
function frame(now){const dt=Math.min(.05,Math.max(0,(now-prev)/1000));prev=now;
 const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown')),s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));
 const step=1.2*dt/Math.max(1,Math.hypot(f,s)),yaw=camera.rotation.y;
 camera.position.x+=(-Math.sin(yaw)*f+Math.cos(yaw)*s)*step;camera.position.z+=(-Math.cos(yaw)*f-Math.sin(yaw)*s)*step;
 const offset=camera.position.clone().sub(anchor);if(offset.length()>5)camera.position.copy(anchor.clone().add(offset.setLength(5)));
 renderer.render(scene,camera);
 document.querySelector('#status').textContent='Video stereo study · '+(raw?'raw depth · ':'regularized planes · ')+(combined?'combined partial surfaces':'source '+(selected+1)+' of '+data.views.length)+' · '+camera.position.distanceTo(anchor).toFixed(2)+' m from capture';
 if(!capture)requestAnimationFrame(frame);
}
window.__bundVideo={camera,renderer,select:applyView,combined:(b)=>{combined=b;updateVisibility()},raw:(b)=>{raw=b;updateVisibility()},step:()=>frame(prev+50),stats:{views:data.views.length,triangles,perView:counts,rawTriangles:rawGeometry.triangles,planeAdded:data.views.map(v=>v.planeAddedFraction),support:data.stats.map(x=>x.support_fraction),registration:data.registration}};
frame(prev+1);
