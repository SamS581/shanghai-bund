import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {shoreline,promenade} from './geography.js';
import {buildCaptain8,buildShanghaiFerry} from './riverVessels.js';
const material=(color,roughness=.6,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
// Sculpted generic sedan profiles, without claiming an exact vehicle model.
function sedanShell(sections){
 const positions=[],indices=[],N=12;
 for(const [z,w,bottom,top] of sections)for(let i=0;i<N;i++){
  const a=i/N*Math.PI*2,x=Math.cos(a)*w,y=(bottom+top)/2+Math.sin(a)*(top-bottom)/2;
  positions.push(x,y,z);
 }
 for(let j=0;j<sections.length-1;j++)for(let i=0;i<N;i++){
  const a=j*N+i,b=j*N+(i+1)%N,c=a+N,d=b+N;indices.push(a,b,c,b,d,c);
 }
 for(let i=1;i<N-1;i++){indices.push(0,i+1,i);const a=(sections.length-1)*N;indices.push(a,a+i,a+i+1);}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));g.setIndex(indices);g.computeVertexNormals();return g;
}
const cars=16,parts=[
 {geometry:sedanShell([[-2.22,.67,.48,.73],[-2.08,.87,.38,.91],[-1.57,.92,.39,.96],[-.9,.93,.41,.98],[.55,.93,.41,1.03],[1.2,.91,.40,.95],[1.9,.87,.37,.82],[2.16,.72,.48,.73],[2.23,.48,.54,.68]]),y:0,z:0,mat:material(0xffffff,.26,.48),body:true},
 {geometry:sedanShell([[-1.22,.70,.88,.98],[-.78,.76,.93,1.33],[-.45,.72,.94,1.51],[.28,.71,.94,1.52],[.78,.73,.92,1.38],[1.15,.77,.90,1.00]]),y:0,z:0,mat:material(0x43515b,.14,.48)},
 {geometry:sedanShell([[-.48,.65,1.45,1.53],[.12,.65,1.46,1.55],[.48,.61,1.43,1.51]]),y:0,z:0,mat:material(0xffffff,.25,.40),body:true},
 ...[-1,1].flatMap(side=>[-1.31,1.32].flatMap(z=>[
  {geometry:new THREE.CylinderGeometry(.39,.39,.08,24),x:side*.88,y:.36,z,rot:Math.PI/2,mat:material(0x1d2126,.85)},
  {geometry:new THREE.CylinderGeometry(.34,.34,.22,24),x:side*.91,y:.34,z,rot:Math.PI/2,mat:material(0x242628,.96)},
  {geometry:new THREE.CylinderGeometry(.205,.205,.027,24),x:side*1.03,y:.34,z,rot:Math.PI/2,mat:material(0xabb0b2,.32,.68)},
  {geometry:new THREE.CylinderGeometry(.09,.09,.03,16),x:side*1.045,y:.34,z,rot:Math.PI/2,mat:material(0x55616a,.46,.38)}
 ])),
 ...[-1,1].map(x=>({geometry:new RoundedBoxGeometry(.37,.105,.06,2,.028),x:x*.58,y:.69,z:2.12,mat:material(0xe1ebec,.19),headlight:true})),
 ...[-1,1].map(x=>({geometry:new RoundedBoxGeometry(.34,.105,.06,2,.028),x:x*.62,y:.74,z:-2.12,mat:material(0xb52421,.28),tail:true})),
 ...[-1,1].map(x=>({geometry:new RoundedBoxGeometry(.22,.15,.29,2,.045),x:x*.96,y:1.03,z:.74,mat:material(0xffffff,.32,.34),body:true})),
 {geometry:new RoundedBoxGeometry(.80,.19,.05,2,.035),y:.55,z:2.18,mat:material(0x29313a,.65)},
 ...[-1,1].map(z=>({geometry:new RoundedBoxGeometry(.42,.12,.025,1,.01),y:.57,z:z*2.19,mat:material(0x365a8b,.58)}))
];
// Reuse each component geometry/material across animated cars; one draw call per component.
export async function createTraffic(scene,night=false,realVessels=true){
 if(night){for(const p of parts){if(p.headlight||p.tail){p.mat.emissive.copy(p.mat.color);p.mat.emissiveIntensity=1.8}}}
 const palettes=[0xe5e6e7,0x25313c,0x8e969b,0x9a3030,0x182628,0xb3a88f];
 const meshes=parts.map(p=>{const m=new THREE.InstancedMesh(p.geometry,p.mat,cars);m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);m.frustumCulled=false;m.castShadow=true;
 if(p.body)for(let i=0;i<cars;i++)m.setColorAt(i,new THREE.Color(palettes[i%palettes.length]));scene.add(m);return m});
 const o=new THREE.Object3D(),local=new THREE.Object3D(),r=new THREE.Matrix4(),world=new THREE.Matrix4();
 const boats=[];if(realVessels){boats.push(await buildCaptain8(scene,night),buildShanghaiFerry(scene,night));}else for(let i=0;i<2;i++){
  const g=new THREE.Group();scene.add(g);boats.push(g);
  const white=material(0xe6e0d4),blue=material(0x355b72,.65,.1),glass=material(0x526975,.24,.22),deck=material(0xa9a29a);
  if(night){glass.emissive.setHex(0xf1d69c);glass.emissiveIntensity=1.0;white.emissive.setHex(0x75634c);white.emissiveIntensity=.08;}
  function add(geo,x,y,z,m){const e=new THREE.Mesh(geo,m);e.position.set(x,y,z);g.add(e);return e}
  add(new RoundedBoxGeometry(8,2.2,29,3,1.05),0,.35,0,blue);
  add(new RoundedBoxGeometry(7.5,.5,26,2,.22),0,1.65,0,white);
  add(new RoundedBoxGeometry(6.4,2.4,17,2,.2),0,2.8,-1,white);
  add(new RoundedBoxGeometry(6.7,.34,18.4,2,.16),0,4.14,-1,deck);
  add(new RoundedBoxGeometry(4.9,1.45,9,2,.2),0,5.0,-2,white);
  for(let k=-6;k<=6;k++){for(const side of [-1,1])add(new THREE.BoxGeometry(.11,1.05,.75),side*3.23,3.1,k*1.12,glass)}
  for(let k=-3;k<=3;k++)add(new THREE.BoxGeometry(3.9,.67,.12),0,5.05,-6.45+k*1.3,glass);
  add(new THREE.CylinderGeometry(.06,.09,3.1,8),0,7,-2,blue);
 }
 function update(t){
  for(let i=0;i<cars;i++){
   const dir=i%2===0?1:-1,z=((i*53+dir*t*(6.4+i%3)+1200)%900+900)%900-450;
   const p=promenade(z),q=promenade(z+1),key=dir>0?'roadEastCenter':'roadWestCenter';const lane=p[key]+(i%3-1)*1.0,yaw=Math.atan2(q[key]-p[key],1)+(dir<0?Math.PI:0);
   o.position.set(lane,.0,z);o.rotation.y=yaw;o.updateMatrix();
   parts.forEach((p,j)=>{local.position.set(p.x||0,p.y,p.z||0);local.rotation.set(0,0,p.rot||0);local.updateMatrix();world.multiplyMatrices(o.matrix,local.matrix);meshes[j].setMatrixAt(i,world);});
  }
  meshes.forEach(m=>m.instanceMatrix.needsUpdate=true);
  boats.forEach((g,i)=>{const dir=i?1:-1,z=(((realVessels?390+i*335:i*380)+dir*t*3.5+900)%900+900)%900-450;const [w,e]=shoreline(z);g.position.set(w+(e-w)*(i?.63:.38),-.95,z);g.rotation.y=dir<0?Math.PI:0;});
 }
 update(0);return {update,stats:()=>({realVessels,boats:boats.map((g,i)=>({name:g.name,world:g.position.toArray(),length:realVessels?(i?30:66):29}))})};
}
