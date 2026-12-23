// A single-view, depth-estimated capture experiment. It is intentionally separate
// from the geographic route: no claim of accurate multi-view geometry.
import * as THREE from 'three';
import {assetUrl} from './assets.js';
const params=new URLSearchParams(location.search),capture=params.has('capture');
const scene=new THREE.Scene();scene.background=new THREE.Color(0x302c3c);
const camera=new THREE.PerspectiveCamera(67,innerWidth/innerHeight,.08,2600);
camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setSize(innerWidth,innerHeight);
document.querySelector('#view').append(renderer.domElement);
const [tex,depthTex]=await Promise.all(['bund-2018.webp','depth.webp'].map(f=>new THREE.TextureLoader().loadAsync(assetUrl('panorama/'+f))));
tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
const canvas=document.createElement('canvas');canvas.width=depthTex.image.width;canvas.height=depthTex.image.height;
const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(depthTex.image,0,0);const {data}=ctx.getImageData(0,0,canvas.width,canvas.height);
const W=512,H=256,positions=[],uv=[],indices=[],depths=[];
const distance=(u,v)=>{
 const x=Math.min(canvas.width-1,Math.max(0,Math.floor((u%1)*canvas.width)));
 const y=Math.min(canvas.height-1,Math.max(0,Math.floor(v*canvas.height)));
 const i=(y*canvas.width+x)*4,q=data[i]*256+data[i+1];
 return .35*Math.pow(2000/.35,q/65535);
};
const spherical=(u,v,d)=>{const phi=(.5-v)*Math.PI,t=u*Math.PI*2;return [Math.cos(phi)*Math.cos(t)*d,Math.sin(phi)*d,Math.cos(phi)*Math.sin(t)*d]};
for(let j=0;j<=H;j++)for(let i=0;i<=W;i++){
 const u=i/W,v=j/H,d=distance(u,v);depths.push(d);
 positions.push(...spherical(u,v,d));uv.push(u,1-v);
}
for(let j=0;j<H;j++)for(let i=0;i<W;i++){
 const a=j*(W+1)+i,b=a+1,c=a+W+1,d=c+1;
 indices.push(a,c,b,b,c,d);
}
const geo=new THREE.BufferGeometry();
geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(indices);
const surface=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({map:tex,side:THREE.DoubleSide,toneMapped:false}));scene.add(surface);
const initial=()=>{camera.position.set(0,0,0);const a=.62*2*Math.PI;camera.rotation.set(.035,Math.atan2(-Math.cos(a),-Math.sin(a)),0,'YXZ')};initial();
const keys=new Set(),status=document.querySelector('#status');
const heading=u=>{const a=u*2*Math.PI;camera.rotation.y=Math.atan2(-Math.cos(a),-Math.sin(a));camera.rotation.x=.035};
document.querySelector('header h1').textContent='The Bund · capture study';
document.querySelector('header p').textContent='2018 photographic panorama · estimated depth';
document.querySelector('#guide p').textContent='WASD or arrows: ≤ 1.5 m from anchor · mouse look · Esc to release';
const button=(id,label,fn)=>{const b=document.querySelector(id);b.textContent=label;b.onclick=fn};
button('#start','Explore local capture',()=>renderer.domElement.requestPointerLock());
button('#east','Pudong view',()=>heading(.62));button('#west','Historic Bund view',()=>heading(.035));
button('#north','Reset capture position',initial);document.querySelector('#south').hidden=true;
document.querySelector('#photo').hidden=true;document.querySelector('#daylight').hidden=true;
button('#weather','Return to mapped route',()=>{location.search='?weather=night'});
document.querySelector('#captured-facade').hidden=true;
document.querySelector('#panorama-study').hidden=true;document.querySelector('#skyline-capture').hidden=true;document.querySelector('#skyline-stereo').hidden=true;document.querySelector('#skyline-july').hidden=true;document.querySelector('#customs-close').hidden=true;document.querySelector('#video-walk').hidden=true;document.querySelector('#video-context').hidden=true;document.querySelector('#lion-study').hidden=true;document.querySelector('#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck').hidden=true;document.querySelector('#neural-row').hidden=true;document.querySelector('#neural-relief').hidden=true;document.querySelector('#plaza').hidden=true;document.querySelector('#dense-capture').hidden=true;
document.querySelector('#attribution').textContent='Photo: Greg Zaal / Poly Haven, CC0';
document.querySelector('#attribution').href='https://polyhaven.com/a/shanghai_bund';
document.querySelector('#height-credit').hidden=true;
document.querySelector('#facade-credit').hidden=true;
addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));
addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;
 camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-Math.PI/2+.02,Math.PI/2-.02)});
document.addEventListener('pointerlockchange',()=>document.body.classList.toggle('playing',document.pointerLockElement===renderer.domElement));
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)});
let prev=performance.now();
function frame(now){const dt=Math.min(.05,Math.max(0,(now-prev)/1000));prev=now;
 const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown'));
 const s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));
 const speed=.7*dt/Math.max(1,Math.hypot(f,s)),yaw=camera.rotation.y;
 camera.position.x+=(-Math.sin(yaw)*f+Math.cos(yaw)*s)*speed;
 camera.position.z+=(-Math.cos(yaw)*f-Math.sin(yaw)*s)*speed;
 if(camera.position.length()>1.5)camera.position.setLength(1.5);
 renderer.render(scene,camera);status.textContent='Single-view depth study · '+camera.position.length().toFixed(2)+' m from capture · not the 490 m route';
 if(!capture)requestAnimationFrame(frame);
}
window.__bundlePanorama={camera,renderer,step:()=>frame(prev+50),stats:{vertices:positions.length/3,triangles:indices.length/3,minDepth:depths.reduce((a,b)=>Math.min(a,b),Infinity),maxDepth:depths.reduce((a,b)=>Math.max(a,b),0),localRadius:1.5}};
frame(prev+1);
