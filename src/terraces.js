import * as THREE from 'three';
import data from '../data/terrace-study.json' with {type:'json'};
// Estimated low platforms confined to the already excluded mapped inner rings.
export function buildTerraces(scene,paving,northDeck=false,heightAt=null){
 const riser=new THREE.MeshStandardMaterial({color:0x535656,roughness:.88});
 const top=paving.clone();top.color.setHex(0xdcd8d0);top.normalScale.set(.35,.35);
 const planters=[],trees=[],hedges=[];
 for(const t of data.terraces){
  // Avoid placing legacy islands through the cross-section’s ramp.
  if(heightAt&&t.steps.some(s=>s.ring.some(([x,z])=>heightAt(x,z)>.01)))continue;
  if(northDeck&&t.id==='160033736')continue;
  for(const step of t.steps){
   const shape=new THREE.Shape(step.ring.map(([x,z])=>new THREE.Vector2(x,-z)));
   const geo=new THREE.ExtrudeGeometry(shape,{depth:step.height,bevelEnabled:false});
   const uv=geo.attributes.uv;
   for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)/2,uv.getY(i)/2);
   const mesh=new THREE.Mesh(geo,[top,riser]);mesh.rotation.x=-Math.PI/2;mesh.castShadow=true;mesh.receiveShadow=true;scene.add(mesh);
  }
  const height=t.steps.at(-1)?.height||0;
  for(const [x,z,w] of t.hedges){planters.push({x,z,w,height});hedges.push({x,z,w,height});}
  for(const [x,z] of t.trees)trees.push({x,z,height});
 }
 const active=data.terraces.filter(t=>(!northDeck||t.id!=='160033736')&&(!heightAt||!t.steps.some(s=>s.ring.some(([x,z])=>heightAt(x,z)>.01))));return {trees,hedges,planters,count:active.length,steps:active.reduce((a,t)=>a+t.steps.length,0)};
}
export function addRailContactShadows(scene,points){
 const c=document.createElement('canvas');c.width=c.height=64;const ctx=c.getContext('2d');
 const grad=ctx.createRadialGradient(32,32,1,32,32,32);grad.addColorStop(0,'rgba(0,0,0,.30)');grad.addColorStop(.55,'rgba(0,0,0,.13)');grad.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=grad;ctx.fillRect(0,0,64,64);
 const tex=new THREE.CanvasTexture(c),material=new THREE.MeshBasicMaterial({map:tex,transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1});
 const geo=new THREE.PlaneGeometry(1,1),mesh=new THREE.InstancedMesh(geo,material,points.length),o=new THREE.Object3D();
 points.forEach(([x,z],i)=>{o.position.set(x-.28,.013,z);o.rotation.x=-Math.PI/2;o.scale.set(.85,1.1,1);o.updateMatrix();mesh.setMatrixAt(i,o.matrix);});
 mesh.computeBoundingSphere();scene.add(mesh);
}
