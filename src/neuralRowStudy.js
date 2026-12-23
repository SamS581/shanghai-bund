import * as THREE from 'three';
import {assetUrl} from './assets.js';
import data from '../data/reconstruction/neural-central-row.json' with {type:'json'};
// Four dense depth-map surfaces estimated jointly from overlapping real
// photographs, approximatively aligned to three mapped building frontages.
// This is an experimental local study, not the final geographic walkway.
const params=new URLSearchParams(location.search),capture=params.has('capture');
const scene=new THREE.Scene();scene.background=new THREE.Color(0xb6c5ce);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,.07,1200);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(innerWidth,innerHeight);renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));document.querySelector('#view').append(renderer.domElement);
const loader=new THREE.TextureLoader(),meshes=[],counts=[];
for(const v of data.views){
 const tex=await loader.loadAsync(assetUrl('neural/'+v.texture));tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
 const a=Uint8Array.from(atob(v.positionsCM),c=>c.charCodeAt(0)),buf=new DataView(a.buffer),pos=[],uv=[],valid=[],indices=[];
 for(let y=0;y<v.height;y++)for(let x=0;x<v.width;x++){
  const i=y*v.width+x,d=[0,1,2].map(k=>buf.getInt16(i*6+k*2,true));const ok=d[0]!==-32768;
  valid.push(ok);pos.push(...d.map((val,k)=>ok?data.datum[k]+val*.01:0));
  uv.push((v.sample0[0]+x*v.stride)/v.sourceSize[0],1-(v.sample0[1]+y*v.stride)/v.sourceSize[1]);
 }
 const edge=(a,b)=>Math.hypot(pos[a*3]-pos[b*3],pos[a*3+1]-pos[b*3+1],pos[a*3+2]-pos[b*3+2]);
 function tri(a,b,c){if(valid[a]&&valid[b]&&valid[c]&&Math.max(edge(a,b),edge(b,c),edge(c,a))<2.3)indices.push(a,b,c);}
 for(let y=0;y<v.height-1;y++)for(let x=0;x<v.width-1;x++){const a=y*v.width+x,b=a+1,c=a+v.width,d=c+1;tri(a,c,b);tri(b,c,d);}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(indices);g.computeBoundingSphere();
 const mesh=new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:tex,toneMapped:false,side:THREE.DoubleSide}));scene.add(mesh);meshes.push(mesh);counts.push(indices.length/3);
}
let selected=0,combined=params.get('neuralCombined')==='1',anchor=new THREE.Vector3();
function applyView(i){selected=i;const v=data.views[i];anchor.fromArray(v.camera);camera.position.copy(anchor);camera.lookAt(anchor.clone().add(new THREE.Vector3(...v.forward)));camera.fov=v.verticalFov;camera.updateProjectionMatrix();updateVisibility();}
function updateVisibility(){meshes.forEach((m,i)=>m.visible=combined||i===selected);}
applyView(0);
const button=(id,label,fn)=>{const b=document.querySelector(id);b.textContent=label;b.onclick=fn};
document.querySelector('#local-blend-study').hidden=true;document.querySelector('#wet-paving').hidden=true;document.querySelector('header h1').textContent='Historic Bund · neural capture';
document.querySelector('header p').textContent='Five overlapping 2025 photographs · four estimated 3D surfaces';
document.querySelector('#guide p').textContent='WASD or arrows · mouse look · 8 m local inspection radius';
button('#start','Explore reconstructed row',()=>renderer.domElement.requestPointerLock());
button('#east','Oblique street view',()=>applyView(0));button('#west','Bank of Taiwan',()=>applyView(1));button('#north','AIA Building',()=>applyView(2));button('#south','Chartered Bank',()=>applyView(3));
button('#photo',combined?'Fused surfaces (alignment gaps)':'Selected camera surface',()=>{combined=!combined;updateVisibility();document.querySelector('#photo').textContent=combined?'Fused surfaces (alignment gaps)':'Selected camera surface';});
button('#weather','Return to mapped route',()=>{location.search=''});
for(const id of ['#daylight','#captured-facade','#dense-capture','#plaza','#panorama-study','#skyline-capture','#skyline-stereo','#skyline-july','#customs-close','#video-walk','#video-context','#lion-study','#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck','#neural-row','#neural-relief'])document.querySelector(id).hidden=true;
document.querySelector('#attribution').textContent='2025 photos: Suicasmo · CC0 / DA3 Small · Apache-2.0';
document.querySelector('#attribution').href='https://huggingface.co/depth-anything/DA3-SMALL';
document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();
addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-1.3,1.3);});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear();});
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
let prev=performance.now();
function frame(now){const dt=Math.min(.05,Math.max(0,(now-prev)/1000));prev=now;
 const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown')),s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));
 const step=1.2*dt/Math.max(1,Math.hypot(f,s)),yaw=camera.rotation.y;
 camera.position.x+=(-Math.sin(yaw)*f+Math.cos(yaw)*s)*step;camera.position.z+=(-Math.cos(yaw)*f-Math.sin(yaw)*s)*step;
 const offset=camera.position.clone().sub(anchor);if(offset.length()>8)camera.position.copy(anchor.clone().add(offset.setLength(8)));
 renderer.render(scene,camera);
 document.querySelector('#status').textContent='Neural geometry study · '+(combined?'fused views':'one of four views')+' · '+camera.position.distanceTo(anchor).toFixed(2)+' m from capture';
 if(!capture)requestAnimationFrame(frame);
}
window.__bundNeural={camera,renderer,select:applyView,combined:(b)=>{combined=b;updateVisibility()},step:()=>frame(prev+50),stats:{views:data.views.length,triangles:counts.reduce((a,b)=>a+b,0),perView:counts,fitRMSE:data.stats.fit_rmse_m,heldoutPalace:data.stats.heldout_palace_median_m}};
frame(prev+1);
