import * as THREE from 'three';
import split from '../data/reconstruction/mapillary-gaussian-training-split.json' with {type:'json'};
import meta from '../data/reconstruction/mapillary-gaussian-browser.json' with {type:'json'};
import ground from '../data/reconstruction/mapillary-pilot-ground.json' with {type:'json'};
import {assetUrl} from './assets.js';
const params=new URLSearchParams(location.search),capture=params.has('capture'),renderer=new THREE.WebGLRenderer({antialias:false});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.25));renderer.setSize(innerWidth,innerHeight);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);document.querySelector('#view').append(renderer.domElement);
const camera=new THREE.PerspectiveCamera(split.fovVerticalDeg,innerWidth/innerHeight,.25,2000);camera.rotation.order='YXZ';
const viewport=renderer.getDrawingBufferSize(new THREE.Vector2()),trainingSize=(meta.trainingResolution||split.resolution)*meta.trainingResolutionScale;
const scene=new THREE.Scene(),sources=[];
const vert=`
 attribute vec3 center;attribute vec3 axis0;attribute vec3 axis1;attribute vec3 axis2;attribute vec3 dc;attribute vec3 shR;attribute vec3 shG;attribute vec3 shB;attribute float opacity;
 uniform vec2 viewport;uniform float kernelScale;uniform float kernelRadius;
 varying vec2 q0;varying vec3 tint;varying float alpha0;
 vec2 projectedAxis(vec3 a,vec3 v,float z,vec2 f){return f*(a.xy/z+v.xy*a.z/(z*z));}
 void main(){
  vec3 v=(viewMatrix*vec4(center,1.)).xyz;float z=-v.z;
  if(z<=.25){gl_Position=vec4(2.,2.,2.,1.);q0=vec2(5.);alpha0=0.;tint=vec3(0.);return;}
  vec2 f=vec2(projectionMatrix[0][0]*viewport.x*.5,projectionMatrix[1][1]*viewport.y*.5);
  vec2 a=projectedAxis(mat3(viewMatrix)*axis0,v,z,f);
  vec2 b=projectedAxis(mat3(viewMatrix)*axis1,v,z,f);
  vec2 c=projectedAxis(mat3(viewMatrix)*axis2,v,z,f);
  float xx=a.x*a.x+b.x*b.x+c.x*c.x,xy=a.x*a.y+b.x*b.y+c.x*c.y,yy=a.y*a.y+b.y*b.y+c.y*c.y;
  float eig=.5*(xx+yy+sqrt((xx-yy)*(xx-yy)+4.*xy*xy+1e-8));
  float shrink=min(1.,pow(kernelRadius*.62*kernelScale,2.)/max(1e-6,eig));
  xx=xx*shrink+.20*kernelScale*kernelScale;xy*=shrink;yy=yy*shrink+.20*kernelScale*kernelScale;
  float l0=sqrt(max(xx,1e-8)),l10=xy/l0,l1=sqrt(max(yy-l10*l10,1e-8));
  q0=position.xy*3.16227766;vec2 offset=vec2(l0*q0.x,l10*q0.x+l1*q0.y);
  vec4 clip=projectionMatrix*vec4(v,1.);clip.xy+=offset*2./viewport*clip.w;gl_Position=clip;
  vec3 dir=normalize(cameraPosition-center);vec3 logits=dc+vec3(dot(shR,dir),dot(shG,dir),dot(shB,dir));
  tint=1./(1.+exp(-clamp(logits,vec3(-12.),vec3(12.))));alpha0=opacity;
 }`;
const frag=`varying vec2 q0;varying vec3 tint;varying float alpha0;void main(){float mahal=dot(q0,q0);if(mahal>10.)discard;float a=min(.985,alpha0*exp(-.5*mahal));if(a<.0008)discard;gl_FragColor=vec4(tint,a);}`;
const material=new THREE.ShaderMaterial({uniforms:{viewport:{value:viewport},kernelScale:{value:viewport.y/trainingSize},kernelRadius:{value:meta.kernel}},vertexShader:vert,fragmentShader:frag,transparent:true,depthTest:false,depthWrite:false,side:THREE.DoubleSide,blending:THREE.NormalBlending,toneMapped:false});
const fields=[['center',3,0],['axis0',3,3],['axis1',3,6],['axis2',3,9],['dc',3,12],['shR',3,15],['shG',3,18],['shB',3,21],['opacity',1,24]];
async function loadModel(name){
 const spec=meta.models.find(v=>v.model===name);const chunks=await Promise.all(spec.parts.map(async p=>(await fetch(assetUrl('mapillaryGaussian/'+p))).arrayBuffer()));const buf=await new Response(new Blob(chunks).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 const n=new DataView(buf).getUint32(0,true),data=new Float32Array(buf,4);if(data.length!==n*25||n<100)throw Error('Invalid fitted Gaussian model');
 const g=new THREE.InstancedBufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,1,-1,0,1,1,0,-1,1,0],3));g.setIndex([0,1,2,0,2,3]);g.instanceCount=n;
 const attrs=fields.map(([name,num,offset])=>{const arr=new Float32Array(n*num);let attr=new THREE.InstancedBufferAttribute(arr,num);attr.setUsage(THREE.DynamicDrawUsage);g.setAttribute(name,attr);return {attr,num,offset}});
 const obj=new THREE.Mesh(g,material);obj.frustumCulled=false;scene.add(obj);obj.visible=false;
 const order=Array.from({length:n},(_,i)=>i),depth=new Float32Array(n),oldDir=new THREE.Vector3(),oldPos=new THREE.Vector3(1e9,1e9,1e9);
 function sort(force=false){
  const d=camera.getWorldDirection(new THREE.Vector3());if(!force&&oldDir.dot(d)>.9997&&oldPos.distanceTo(camera.position)<.05)return;
  oldDir.copy(d);oldPos.copy(camera.position);
  for(let i=0;i<n;i++)depth[i]=data[25*i]*d.x+data[25*i+1]*d.y+data[25*i+2]*d.z;
  order.sort((i,j)=>depth[j]-depth[i]);
  for(const {attr,num,offset} of attrs){const dst=attr.array;for(let i=0;i<n;i++){const k=25*order[i]+offset,ofs=i*num;for(let j=0;j<num;j++)dst[ofs+j]=data[k+j]}attr.needsUpdate=true}
 }
 return {name,n,obj,sort};
}
sources.push(await loadModel('initial'),await loadModel('optimized'));
let current=1,eyeHeight=false;const anchors=split.train.map(q=>new THREE.Vector3(...q.C)),held=split.heldoutCameras,[pa,pb,pc]=ground.planeYXZ;
const gy=(x,z)=>pa*x+pb*z+pc;
function centerX(z){for(let i=0;i<anchors.length-1;i++){const a=anchors[i],b=anchors[i+1];if(z<=a.z&&z>=b.z)return THREE.MathUtils.lerp(a.x,b.x,(z-a.z)/(b.z-a.z))}return z>anchors[0].z?anchors[0].x:anchors.at(-1).x}
function direction(x,y,z){camera.up.set(0,1,0);camera.lookAt(camera.position.clone().add(new THREE.Vector3(x,y,z)))}
function place(x,y,z){camera.position.set(x,y,z)}
function select(i){const q=held[i];place(q.C[0],eyeHeight?gy(q.C[0],q.C[2])+1.68:q.C[1],q.C[2]);direction(...q.directionWorld)}
function render(){camera.updateMatrixWorld(true);sources.forEach((s,i)=>s.obj.visible=i===current);sources[current].sort();renderer.render(scene,camera);document.querySelector('#status').textContent=(current===1?'Optimized':'Prior trained')+' · '+sources[current].n.toLocaleString()+' Gaussians · western sector only · gray = no reconstruction'};
select(1);
const buttons=Object.fromEntries([...document.querySelectorAll('button')].map(b=>[b.id,b]));Object.values(buttons).forEach(b=>b.hidden=true);
function button(id,label,fn){const b=buttons[id];b.hidden=false;b.textContent=label;b.onclick=()=>{fn();render()}}
button('start','Inspect trained Gaussian sector',()=>renderer.domElement.requestPointerLock());button('west','Look toward historic Bund',()=>direction(...split.directionWorld));button('north','Held-out north position',()=>select(2));button('south','Held-out south position',()=>select(0));button('east','Middle held-out position',()=>select(1));
button('photo','Show prior trained model',()=>{current=1-current;buttons.photo.textContent=current?'Show prior trained model':'Show refined Gaussians'});
button('plaza','Walk eye-height stress test',()=>{eyeHeight=!eyeHeight;select(1);buttons.plaza.textContent=eyeHeight?'Return to capture height':'Walk eye-height stress test'});
button('connected-elevation','Return to 2026 coherent pilot',()=>location.search='?mapillaryPilot=1'+(capture?'&capture=1':''));
document.querySelector('#studies').hidden=true;document.querySelector('header h1').textContent='The Bund · optimized Gaussian sector';document.querySelector('header p').textContent='Anisotropic, view-dependent Gaussian optimization · western crop only';document.querySelector('#guide p').textContent='WASD / arrows · mouse look · 35 m bounded capture strip · gray regions are unobserved';const att=document.querySelector('#attribution');att.textContent='andreymaznyak / Mapillary · CC BY-SA 4.0';att.href='https://www.mapillary.com/app/?pKey=1465867939032468';document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotateOnWorldAxis(new THREE.Vector3(0,1,0),-e.movementX*.002);const old=camera.quaternion.clone();camera.rotateX(-e.movementY*.002);if(Math.abs(camera.getWorldDirection(new THREE.Vector3()).y)>.98)camera.quaternion.copy(old)});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear()});
addEventListener('resize',()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.getDrawingBufferSize(viewport);material.uniforms.kernelScale.value=viewport.y/trainingSize;render()});
let last=performance.now();function frame(now){const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;const f=+(keys.has('KeyW')||keys.has('ArrowUp'))-+(keys.has('KeyS')||keys.has('ArrowDown')),s=+(keys.has('KeyD')||keys.has('ArrowRight'))-+(keys.has('KeyA')||keys.has('ArrowLeft'));const d=camera.getWorldDirection(new THREE.Vector3());d.y=0;d.normalize();if(f||s){const q=camera.position.clone().addScaledVector(d,dt*f*1.55).addScaledVector(new THREE.Vector3(-d.z,0,d.x),dt*s*1.55);q.z=THREE.MathUtils.clamp(q.z,anchors.at(-1).z,anchors[0].z);q.x=THREE.MathUtils.clamp(q.x,centerX(q.z)-2.,centerX(q.z)+2.);if(eyeHeight)q.y=gy(q.x,q.z)+1.68;camera.position.copy(q)}render();if(!capture)requestAnimationFrame(frame)}
window.__bundGaussian={camera,renderer,heldout:held,trainIds:split.train.map(p=>p.id),select,place,direction,render,model:v=>{current=v==='initial'?0:1},pointCounts:sources.map(s=>s.n),eye:v=>{eyeHeight=v}};
frame(last+1);
