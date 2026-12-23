import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {shoreline,promenade} from './geography.js';
const material=(color,roughness=.6,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
const cars=16,parts=[
 {geometry:new RoundedBoxGeometry(1.82,.67,4.42,2,.17),y:.73,z:0,mat:material(0xffffff,.34,.4),body:true},
 {geometry:new RoundedBoxGeometry(1.54,.57,2.12,2,.22),y:1.25,z:-.05,mat:material(0x536776,.24,.47)},
 {geometry:new RoundedBoxGeometry(1.47,.1,1.3,2,.05),y:1.54,z:-.12,mat:material(0xffffff,.38,.28),body:true},
 ...[-1,1].flatMap(side=>[-1.3,1.3].map(z=>({geometry:new THREE.CylinderGeometry(.34,.34,.22,12),x:side*.83,y:.34,z,rot:Math.PI/2,mat:material(0x232728)}))),
 ...[-1,1].map(x=>({geometry:new RoundedBoxGeometry(.31,.14,.1,1,.035),x:x*.64,y:.79,z:2.19,mat:material(0xe1ebec,.24)})),
 ...[-1,1].map(x=>({geometry:new RoundedBoxGeometry(.31,.14,.1,1,.035),x:x*.64,y:.77,z:-2.19,mat:material(0xa22421,.36)}))
];
// Reuse each component geometry/material across animated cars; one draw call per component.
export function createTraffic(scene,night=false){
 if(night){for(const p of parts){if(p.z===2.19||p.z===-2.19){p.mat.emissive.copy(p.mat.color);p.mat.emissiveIntensity=1.8}}}
 const palettes=[0xe5e6e7,0x25313c,0x8e969b,0x9a3030,0x182628,0xb3a88f];
 const meshes=parts.map(p=>{const m=new THREE.InstancedMesh(p.geometry,p.mat,cars);m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);m.frustumCulled=false;m.castShadow=true;
 if(p.body)for(let i=0;i<cars;i++)m.setColorAt(i,new THREE.Color(palettes[i%palettes.length]));scene.add(m);return m});
 const o=new THREE.Object3D(),local=new THREE.Object3D(),r=new THREE.Matrix4(),world=new THREE.Matrix4();
 const boats=[];for(let i=0;i<2;i++){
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
  boats.forEach((g,i)=>{const dir=i?1:-1,z=((i*380+dir*t*3.5+900)%900+900)%900-450;const [w,e]=shoreline(z);g.position.set(w+(e-w)*(i?.63:.38),-.95,z);g.rotation.y=dir<0?Math.PI:0;});
 }
 update(0);return {update};
}
