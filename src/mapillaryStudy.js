import * as THREE from 'three';
import {buildMapillarySurfaces,mapillaryCapture} from './mapillarySurface.js';
const p=new URLSearchParams(location.search),capture=p.has('capture'),scene=new THREE.Scene();scene.background=new THREE.Color(0x283442);
const camera=new THREE.PerspectiveCamera(55,innerWidth/innerHeight,.1,2000);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(innerWidth,innerHeight);renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));document.querySelector('#view').append(renderer.domElement);
const {meshes,counts,show}=await buildMapillarySurfaces(scene);
const anchors=mapillaryCapture.views.map(v=>new THREE.Vector3(...v.pose.cameraLocalM));let selected=1,combined=true,nearest=true;
const center=new THREE.Vector3(-78,30,66);
function select(i){selected=i;camera.position.copy(anchors[i]);camera.lookAt(center);show(i,combined);}
function step(){if(nearest&&!combined){selected=anchors.reduce((b,c,i)=>c.distanceTo(camera.position)<anchors[b].distanceTo(camera.position)?i:b,0);show(selected,false)}renderer.render(scene,camera);document.querySelector('#status').textContent='2026 spherical stereo · '+(combined?'all measured patches':'nearest source '+(selected+1))+' · '+counts.reduce((a,b)=>a+b,0).toLocaleString()+' triangles · incomplete static surfaces';}
select(1);
const controls=Object.fromEntries([...document.querySelectorAll('button')].map(b=>[b.id,b]));for(const b of Object.values(controls))b.hidden=true;
function button(id,label,cb){const b=controls[id];b.hidden=false;b.textContent=label;b.onclick=cb;}
button('start','Explore measured surfaces',()=>renderer.domElement.requestPointerLock());button('north','Capture 1',()=>{select(0);step()});button('west','Capture 2',()=>{select(1);step()});button('south','Capture 3',()=>{select(2);step()});
button('photo','Show nearest capture only',()=>{combined=!combined;controls.photo.textContent=combined?'Show nearest capture only':'Combine measured surfaces';show(selected,combined);step()});button('weather','Return to mapped waterfront',()=>location.search='?realism=1&elevation=connected&plaza=1');
document.querySelector('header h1').textContent='The Bund · 2026 spherical stereo';document.querySelector('header p').textContent='Three calibrated panoramic views · raw, incomplete architecture';
document.querySelector('#guide p').textContent='WASD / arrows · explore a bounded 12 m capture corridor · mouse look · Esc to release';
const att=document.querySelector('#attribution');att.textContent='andreymaznyak / Mapillary (2026), CC BY-SA 4.0';att.href='https://www.mapillary.com/app/?pKey=1619003929977744';
document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotation.y-=.002*e.movementX;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-.002*e.movementY,-1.3,1.3);});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear()});
addEventListener('resize',()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix()});
let last=performance.now();
function frame(now){const dt=Math.min(.05,(now-last)/1000);last=now;const f=+(keys.has('KeyW')||keys.has('ArrowUp'))-+(keys.has('KeyS')||keys.has('ArrowDown')),s=+(keys.has('KeyD')||keys.has('ArrowRight'))-+(keys.has('KeyA')||keys.has('ArrowLeft')),speed=1.8*dt/Math.max(1,Math.hypot(f,s)),yaw=camera.rotation.y,a=anchors[0],b=anchors[2];
 camera.position.x=THREE.MathUtils.clamp(camera.position.x+speed*(-Math.sin(yaw)*f+Math.cos(yaw)*s),Math.min(a.x,b.x)-3,Math.max(a.x,b.x)+3);camera.position.z=THREE.MathUtils.clamp(camera.position.z+speed*(-Math.cos(yaw)*f-Math.sin(yaw)*s),Math.min(a.z,b.z)-2,Math.max(a.z,b.z)+2);
 step();if(!capture)requestAnimationFrame(frame);
}
window.__bundMapillary={camera,renderer,select,step,counts,showAll:v=>{combined=v;show(selected,v);step()},anchors};frame(last+1);
